from __future__ import annotations

import linecache
import sys
import types
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightops
import torch
from lightops.dispatch.hot_reload import (
    KernelReloadRecord,
    list_hot_kernels as _lo_list_hot_kernels,
    reload_kernel_fn as _lo_reload_kernel_fn,
    reload_kernel_from_cu as _lo_reload_kernel_from_cu,
    reload_kernel_from_file as _lo_reload_kernel_from_file,
    restore_all_kernels as _lo_restore_all_kernels,
    restore_kernel as _lo_restore_kernel,
    restore_kernel_registry as _lo_restore_kernel_registry,
    snapshot_kernel_registry as _lo_snapshot_kernel_registry,
)

from lightcompiler.codegen import CompiledModelArtifact
from lightcompiler.compile import compile_model_spec
from lightcompiler.frontend import ModelSpec, build_draft_model_spec, build_model_spec
from lightinfer.config import EngineConfig
from lightinfer.memory import (
    DSAKVStateManager,
    KDAStateManager,
    StandardKVStateManager,
    get_state_manager,
)
from lightinfer.runtime.context import BatchMeta, ExecContext
from lightinfer.runtime.cuda_graph import CudaGraphRunner
from lightinfer.runtime.speculator import SpecStepResult, Speculator, get_speculator
from lightinfer.weights.loader import WeightStore, load_dummy_weights, load_safetensors_weights


@dataclass
class ForwardSlot:
    """One loaded forward implementation resident alongside shared weights and states."""

    name: str
    generation: int
    forward_prefill: Callable[..., Any]
    forward_decode: Callable[..., Any]
    forward_verify: Callable[..., Any]
    source: str
    artifact: CompiledModelArtifact | None = None
    source_path: Path | None = None


@dataclass(frozen=True)
class ReloadResult:
    """Result of an atomic (and TP-synchronized) forward hot-reload."""

    ok: bool
    slot: str
    generation: int
    recaptured_buckets: tuple[int, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class KernelReloadResult:
    """Result of an atomic (and TP-synchronized) online LightOps kernel hot-reload."""

    ok: bool
    records: tuple[KernelReloadRecord, ...] = ()
    recaptured_buckets: tuple[int, ...] = ()
    error: str | None = None


def _load_forward_module_from_file(path: Path, unique_name: str) -> tuple[types.ModuleType, str]:
    file_path = path.resolve()
    source = file_path.read_text(encoding="utf-8")
    linecache.checkcache(str(file_path))
    code_obj = compile(source, str(file_path), "exec")
    mod = types.ModuleType(unique_name)
    mod.__file__ = str(file_path)
    mod.__package__ = ""
    # Execute without polluting sys.modules permanently and bypass .pyc mtime caches
    sys.modules[unique_name] = mod
    try:
        exec(code_obj, mod.__dict__)
    finally:
        sys.modules.pop(unique_name, None)
    for fn_name in ("forward_prefill", "forward_decode", "forward_verify"):
        if not callable(getattr(mod, fn_name, None)):
            raise AttributeError(f"Hot-reloaded forward file '{path}' must define callable '{fn_name}'")
    return mod, source


class ModelRunner:
    """Compiles a declarative ModelSpec via lightcompiler, executes generated forward_*,
    and supports weight-resident hot-reload & multi-slot A/B execution."""

    def __init__(
        self,
        cfg: EngineConfig,
        *,
        device: torch.device | str = "cpu",
        spec: ModelSpec | None = None,
        workspace_bytes: int = 32 * 1024 * 1024,
        tp_group: Any = None,
        tp_rank: int = 0,
        tp_size: int | None = None,
        emit_probes: bool = False,
        unroll_layers: bool = False,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.tp_rank = tp_rank
        self.tp_size = tp_size if tp_size is not None else cfg.parallel.tp_size
        self.spec = spec or build_model_spec(cfg)
        self.artifact: CompiledModelArtifact = compile_model_spec(
            self.spec,
            cfg,
            emit_probes=emit_probes,
            unroll_layers=unroll_layers,
        )
        if cfg.dump_generated_dir:
            self.artifact.dump(cfg.dump_generated_dir)

        self._hot_gen = 1
        self._compiled_mod = self.artifact.compile_module(
            module_name=f"lightinfer._hot.{self.spec.model_type}_default_v{self._hot_gen}"
        )
        default_slot = ForwardSlot(
            name="default",
            generation=self._hot_gen,
            forward_prefill=getattr(self._compiled_mod, "forward_prefill"),
            forward_decode=getattr(self._compiled_mod, "forward_decode"),
            forward_verify=getattr(self._compiled_mod, "forward_verify"),
            source=self.artifact.forward_source,
            artifact=self.artifact,
        )
        self.slots: dict[str, ForwardSlot] = {"default": default_slot}
        self.active_slot: str = "default"
        self.forward_prefill = default_slot.forward_prefill
        self.forward_decode = default_slot.forward_decode
        self.forward_verify = default_slot.forward_verify

        self.cuda_graph = CudaGraphRunner(cfg.cuda_graph)
        self.speculator: Speculator | None = (
            get_speculator(cfg.spec.algorithm)(cfg.spec) if cfg.spec.enabled else None
        )
        self.draft_spec: ModelSpec | None = (
            build_draft_model_spec(cfg, self.spec)
            if (cfg.spec.enabled and self.spec.draft_model_type)
            else None
        )
        self.draft_artifact: CompiledModelArtifact | None = None
        self.draft_forward_prefill: Callable[..., Any] | None = None
        self.draft_forward_decode: Callable[..., Any] | None = None
        if self.draft_spec is not None:
            self.draft_artifact = compile_model_spec(
                self.draft_spec,
                cfg,
                emit_probes=emit_probes,
                unroll_layers=unroll_layers,
            )
            if cfg.dump_generated_dir:
                self.draft_artifact.dump(cfg.dump_generated_dir)
            draft_mod = self.draft_artifact.compile_module(
                module_name=f"lightinfer._hot.{self.draft_spec.model_type}_default_v{self._hot_gen}"
            )
            self.draft_forward_prefill = getattr(draft_mod, "forward_prefill", None)
            self.draft_forward_decode = getattr(draft_mod, "forward_decode", None)

        rope_dim = self._infer_rope_dim()
        self.ctx = ExecContext.create(
            self.device,
            workspace_bytes=workspace_bytes,
            tp_group=tp_group,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            rope_dim=rope_dim,
        )
        self.weights: WeightStore | None = None
        self.states: dict[str, Any] = {}
        self.draft_states: dict[str, Any] = {}
        self._req_seq_len: dict[str, int] = {}
        self._req_prompt_ids: dict[str, torch.Tensor] = {}
        self._req_prefill_hidden: dict[str, torch.Tensor] = {}
        self._decode_graph_buffers: dict[int, dict[str, Any]] = {}
        self._draft_graph_buffers: dict[int, dict[str, Any]] = {}
        self._verify_graph_buffers: dict[int, dict[str, Any]] = {}
        self._capture_max_pages: int = 64

    @property
    def has_draft_model(self) -> bool:
        return (
            self.draft_spec is not None
            and self.draft_forward_decode is not None
            and bool(self.draft_states)
        )

    @property
    def spec_decode_active(self) -> bool:
        return self.speculator is not None and self.cfg.spec.enabled and self.has_draft_model

    def _infer_rope_dim(self) -> int:
        # Derive RoPE dim strictly from declarative StateSpec.meta (zero IR node inspection)
        for st in self.spec.states:
            if "rope_dim" in st.meta:
                return int(st.meta["rope_dim"])
            if "head_dim" in st.meta:
                return int(st.meta["head_dim"])
        return int(
            getattr(
                self.cfg.model,
                "index_head_dim",
                max(2, self.spec.hidden_size // max(1, self.cfg.model.num_attention_heads)),
            )
        )

    # ------------------------------------------------------------------
    # Hot-Reload & Multi-Slot Management (Weight-Resident)
    # ------------------------------------------------------------------

    def _tp_all_ok(self, local_ok: bool) -> bool:
        if self.ctx.tp_group is None or self.tp_size <= 1:
            return local_ok
        import torch.distributed as dist

        flag = torch.tensor([1 if local_ok else 0], dtype=torch.int32, device=self.device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.ctx.tp_group)
        return bool(int(flag.item()) == 1)

    def _clear_all_graphs(self) -> None:
        self.cuda_graph.clear()
        self._decode_graph_buffers.clear()
        self._draft_graph_buffers.clear()
        self._verify_graph_buffers.clear()

    def invalidate_and_recapture_graphs(self, *, recapture_graphs: bool = True) -> tuple[int, ...]:
        """Safely clear captured CUDA Graphs (releasing private graph pool) and optionally recapture."""
        prev_buckets = self.cuda_graph.captured_batch_sizes()
        had_spec = bool(
            self.cuda_graph.captured_draft_sizes() or self.cuda_graph.captured_verify_lengths()
        )
        if prev_buckets or had_spec:
            self._clear_all_graphs()
        if recapture_graphs and (prev_buckets or had_spec) and self.weights is not None and self.states:
            recaptured = (
                self.capture_decode_graphs(prev_buckets, max_pages=self._capture_max_pages)
                if prev_buckets
                else []
            )
            if not prev_buckets and had_spec and self.spec_decode_active:
                self.capture_spec_graphs(max_pages=self._capture_max_pages)
            return tuple(recaptured)
        return ()

    def _activate_slot_internal(self, slot: ForwardSlot, *, recapture_graphs: bool) -> tuple[int, ...]:
        prev_buckets = self.cuda_graph.captured_batch_sizes()
        had_spec = bool(
            self.cuda_graph.captured_draft_sizes() or self.cuda_graph.captured_verify_lengths()
        )
        if prev_buckets or had_spec:
            self._clear_all_graphs()

        self.active_slot = slot.name
        self.forward_prefill = slot.forward_prefill
        self.forward_decode = slot.forward_decode
        self.forward_verify = slot.forward_verify
        if slot.artifact is not None:
            self.artifact = slot.artifact

        if recapture_graphs and (prev_buckets or had_spec) and self.weights is not None and self.states:
            recaptured = (
                self.capture_decode_graphs(prev_buckets, max_pages=self._capture_max_pages)
                if prev_buckets
                else []
            )
            if not prev_buckets and had_spec and self.spec_decode_active:
                self.capture_spec_graphs(max_pages=self._capture_max_pages)
            return tuple(recaptured)
        return ()

    def use_slot(self, slot_name: str, *, recapture_graphs: bool = True) -> ForwardSlot:
        """Switch active forward to an already-loaded slot (zero weight reload)."""
        if slot_name not in self.slots:
            raise KeyError(f"Unknown forward slot '{slot_name}' (available: {sorted(self.slots)})")
        slot = self.slots[slot_name]
        self._activate_slot_internal(slot, recapture_graphs=recapture_graphs)
        return slot

    def reload_forward_from_file(
        self,
        path: str | Path,
        *,
        slot: str = "default",
        activate: bool = True,
        recapture_graphs: bool = True,
    ) -> ReloadResult:
        """Atomically hot-reload a hand-edited forward .py file without reloading weights.

        Under TP > 1, uses a two-phase collective check so if any rank fails to load/validate
        the file, all ranks safely roll back to the previous forward.
        """
        file_path = Path(path)
        next_gen = self._hot_gen + 1
        unique_name = f"lightinfer._hot.{self.spec.model_type}_{slot}_v{next_gen}"
        err_msg: str | None = None
        new_slot: ForwardSlot | None = None

        try:
            mod, source = _load_forward_module_from_file(file_path, unique_name)
            new_slot = ForwardSlot(
                name=slot,
                generation=next_gen,
                forward_prefill=getattr(mod, "forward_prefill"),
                forward_decode=getattr(mod, "forward_decode"),
                forward_verify=getattr(mod, "forward_verify"),
                source=source,
                artifact=None,
                source_path=file_path,
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"

        all_ok = self._tp_all_ok(new_slot is not None)
        if not all_ok or new_slot is None:
            return ReloadResult(
                ok=False,
                slot=slot,
                generation=self._hot_gen,
                error=err_msg or "Peer TP rank failed to load forward file; rolled back",
            )

        self._hot_gen = next_gen
        self.slots[slot] = new_slot
        recaptured: tuple[int, ...] = ()
        if activate:
            recaptured = self._activate_slot_internal(new_slot, recapture_graphs=recapture_graphs)
        return ReloadResult(ok=True, slot=slot, generation=next_gen, recaptured_buckets=recaptured)

    def reload_forward_from_compiler(
        self,
        cfg: EngineConfig | None = None,
        *,
        spec: ModelSpec | None = None,
        slot: str = "default",
        activate: bool = True,
        emit_probes: bool = False,
        unroll_layers: bool = False,
        recapture_graphs: bool = True,
    ) -> ReloadResult:
        """Recompile via lightcompiler (e.g. with toggled FusionConfig) and hot-swap in-process."""
        use_cfg = cfg or self.cfg
        use_spec = spec or self.spec
        next_gen = self._hot_gen + 1
        unique_name = f"lightinfer._hot.{use_spec.model_type}_{slot}_v{next_gen}"
        err_msg: str | None = None
        new_slot: ForwardSlot | None = None

        try:
            artifact = compile_model_spec(
                use_spec,
                use_cfg,
                emit_probes=emit_probes,
                unroll_layers=unroll_layers,
            )
            mod = artifact.compile_module(module_name=unique_name)
            new_slot = ForwardSlot(
                name=slot,
                generation=next_gen,
                forward_prefill=getattr(mod, "forward_prefill"),
                forward_decode=getattr(mod, "forward_decode"),
                forward_verify=getattr(mod, "forward_verify"),
                source=artifact.forward_source,
                artifact=artifact,
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"

        all_ok = self._tp_all_ok(new_slot is not None)
        if not all_ok or new_slot is None:
            return ReloadResult(
                ok=False,
                slot=slot,
                generation=self._hot_gen,
                error=err_msg or "Peer TP rank failed compilation; rolled back",
            )

        self._hot_gen = next_gen
        self.slots[slot] = new_slot
        recaptured: tuple[int, ...] = ()
        if activate:
            recaptured = self._activate_slot_internal(new_slot, recapture_graphs=recapture_graphs)
        return ReloadResult(ok=True, slot=slot, generation=next_gen, recaptured_buckets=recaptured)

    # ------------------------------------------------------------------
    # Online LightOps Kernel Hot-Reload (Weight-Resident + Graph Safe)
    # ------------------------------------------------------------------

    def _finish_kernel_reload(
        self,
        snap: Any,
        records: list[KernelReloadRecord] | None,
        err_msg: str | None,
        *,
        recapture_graphs: bool,
    ) -> KernelReloadResult:
        all_ok = self._tp_all_ok(records is not None)
        if not all_ok or records is None:
            _lo_restore_kernel_registry(snap)
            return KernelReloadResult(
                ok=False,
                error=err_msg or "Peer TP rank failed to hot-reload kernel; rolled back",
            )

        prev_buckets = self.cuda_graph.captured_batch_sizes()
        recap_err: str | None = None
        recaptured: tuple[int, ...] = ()
        try:
            recaptured = self.invalidate_and_recapture_graphs(recapture_graphs=recapture_graphs)
        except Exception as exc:
            recap_err = f"{type(exc).__name__}: {exc}"

        recap_ok = self._tp_all_ok(recap_err is None)
        if not recap_ok:
            _lo_restore_kernel_registry(snap)
            self._clear_all_graphs()
            if recapture_graphs and prev_buckets and self.weights is not None and self.states:
                try:
                    self.capture_decode_graphs(prev_buckets, max_pages=self._capture_max_pages)
                except Exception:
                    pass
            return KernelReloadResult(
                ok=False,
                error=(
                    f"CUDA Graph recapture failed after kernel reload (rolled back): {recap_err}"
                    if recap_err
                    else "Peer TP rank failed CUDA Graph recapture after kernel reload; rolled back"
                ),
            )

        return KernelReloadResult(
            ok=True,
            records=tuple(records),
            recaptured_buckets=recaptured,
        )

    def reload_kernel_from_file(
        self,
        path: str | Path,
        *,
        op: str | None = None,
        backend: str | None = None,
        fn_name: str | None = None,
        arches: tuple[str, ...] | None = None,
        dtypes: tuple[str, ...] | None = None,
        phases: tuple[str, ...] | None = None,
        priority: int | None = None,
        graph_safe: bool | None = None,
        force_select: bool = True,
        recapture_graphs: bool = True,
    ) -> KernelReloadResult:
        """Atomically hot-reload a Python/Triton/TileLang LightOps kernel without reloading weights.

        Invalidates and recaptures any active decode CUDA Graphs so the new kernel is recorded
        into the graph. Automatically rolls back across all TP ranks on load or recapture failure.
        """
        snap = _lo_snapshot_kernel_registry()
        records: list[KernelReloadRecord] | None = None
        err_msg: str | None = None
        try:
            records = _lo_reload_kernel_from_file(
                path,
                op=op,
                backend=backend,
                fn_name=fn_name,
                arches=arches,
                dtypes=dtypes,
                phases=phases,
                priority=priority,
                graph_safe=graph_safe,
                force_select=force_select,
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
        return self._finish_kernel_reload(
            snap, records, err_msg, recapture_graphs=recapture_graphs
        )

    def reload_kernel_from_cu(
        self,
        cu_paths: str | Path | Sequence[str | Path],
        *,
        op: str,
        fn_name: str | None = None,
        wrapper: Callable[..., Any] | None = None,
        backend: str = "cuda",
        extra_cuda_cflags: Sequence[str] | None = None,
        extra_cflags: Sequence[str] | None = None,
        extra_include_paths: Sequence[str | Path] | None = None,
        build_dir: str | Path | None = None,
        arches: tuple[str, ...] | None = None,
        dtypes: tuple[str, ...] | None = None,
        phases: tuple[str, ...] | None = None,
        priority: int | None = None,
        graph_safe: bool | None = None,
        force_select: bool = True,
        verbose: bool = False,
        recapture_graphs: bool = True,
    ) -> KernelReloadResult:
        """Incrementally compile & hot-reload a standalone .cu/.cpp LightOps kernel in-process.

        Isolates per-rank build directories under TP > 1, versions the extension name so Linux
        `dlopen` loads every new build cleanly, and invalidates/recaptures CUDA Graphs.
        """
        snap = _lo_snapshot_kernel_registry()
        records: list[KernelReloadRecord] | None = None
        err_msg: str | None = None
        try:
            rec = _lo_reload_kernel_from_cu(
                cu_paths,
                op=op,
                fn_name=fn_name,
                wrapper=wrapper,
                backend=backend,
                extra_cuda_cflags=extra_cuda_cflags,
                extra_cflags=extra_cflags,
                extra_include_paths=extra_include_paths,
                build_dir=build_dir,
                rank=self.tp_rank if self.tp_size > 1 else None,
                arches=arches,
                dtypes=dtypes,
                phases=phases,
                priority=priority,
                graph_safe=graph_safe,
                force_select=force_select,
                verbose=verbose,
            )
            records = [rec]
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
        return self._finish_kernel_reload(
            snap, records, err_msg, recapture_graphs=recapture_graphs
        )

    def reload_kernel_fn(
        self,
        op: str,
        fn: Callable[..., Any],
        *,
        backend: str | None = None,
        arches: tuple[str, ...] | None = None,
        dtypes: tuple[str, ...] | None = None,
        phases: tuple[str, ...] | None = None,
        priority: int | None = None,
        graph_safe: bool | None = None,
        source: str = "<in-memory>",
        force_select: bool = True,
        recapture_graphs: bool = True,
    ) -> KernelReloadResult:
        """Hot-reload a LightOps kernel directly from an in-memory callable (weight-resident)."""
        snap = _lo_snapshot_kernel_registry()
        records: list[KernelReloadRecord] | None = None
        err_msg: str | None = None
        try:
            rec = _lo_reload_kernel_fn(
                op,
                fn,
                backend=backend,
                arches=arches,
                dtypes=dtypes,
                phases=phases,
                priority=priority,
                graph_safe=graph_safe,
                source=source,
                force_select=force_select,
            )
            records = [rec]
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
        return self._finish_kernel_reload(
            snap, records, err_msg, recapture_graphs=recapture_graphs
        )

    def restore_kernel(
        self,
        op: str | None = None,
        *,
        backend: str | None = None,
        recapture_graphs: bool = True,
    ) -> tuple[int, ...]:
        """Restore one (or all, when op=None) hot-reloaded LightOps kernels and recapture graphs."""
        if op is None:
            _lo_restore_all_kernels()
        else:
            _lo_restore_kernel(op, backend=backend)
        return self.invalidate_and_recapture_graphs(recapture_graphs=recapture_graphs)

    def list_hot_kernels(self) -> dict[tuple[str, str], KernelReloadRecord]:
        """List currently active hot-reloaded LightOps kernels."""
        return _lo_list_hot_kernels()

    @torch.inference_mode()
    def snapshot_states(self) -> dict[str, Any]:
        """Deep-clone runtime state buffers & allocation maps for deterministic A/B & node diff."""
        snap: dict[str, Any] = {
            "_req_seq_len": dict(self._req_seq_len),
            "managers": {},
        }
        for name, mgr in self.states.items():
            m_snap: dict[str, Any] = {}
            for attr, val in vars(mgr).items():
                if isinstance(val, torch.Tensor):
                    m_snap[attr] = val.detach().clone()
                elif attr == "_req_handles" and isinstance(val, dict):
                    m_snap[attr] = ("req_handles", {k: list(v) for k, v in val.items()})
                elif attr in ("_free_slots", "_free_pages"):
                    if isinstance(val, list):
                        m_snap[attr] = ("list", list(val))
                    elif type(val).__name__ == "deque":
                        m_snap[attr] = ("deque", list(val))
            snap["managers"][name] = m_snap
        return snap

    @torch.inference_mode()
    def restore_states(self, snapshot: dict[str, Any]) -> None:
        """Restore runtime state buffers & allocation maps from `snapshot_states()`."""
        from collections import deque

        self._req_seq_len = dict(snapshot["_req_seq_len"])
        for name, m_snap in snapshot["managers"].items():
            mgr = self.states[name]
            for attr, val in m_snap.items():
                if isinstance(val, torch.Tensor):
                    getattr(mgr, attr).copy_(val)
                elif isinstance(val, tuple) and len(val) == 2:
                    kind, items = val
                    if kind == "req_handles":
                        setattr(mgr, attr, {k: list(v) for k, v in items.items()})
                    else:
                        setattr(mgr, attr, deque(items) if kind == "deque" else list(items))

    # ------------------------------------------------------------------
    # Weights & Generic State Initialization (Model-Agnostic via StateSpec)
    # ------------------------------------------------------------------

    def load_weights(
        self,
        model_dir: str | Path | None = None,
        *,
        dummy: bool = False,
        max_layers: int | None = None,
    ) -> WeightStore:
        companion = (self.draft_spec,) if self.draft_spec is not None else ()
        if dummy or model_dir is None:
            self.weights = load_dummy_weights(
                self.spec,
                self.cfg,
                companion_specs=companion,
                device=self.device,
                tp_rank=self.tp_rank,
                tp_size=self.tp_size,
                max_layers=max_layers,
            )
        else:
            self.weights = load_safetensors_weights(
                model_dir,
                self.spec,
                self.cfg,
                companion_specs=companion,
                device=self.device,
                tp_rank=self.tp_rank,
                tp_size=self.tp_size,
                max_layers=max_layers,
            )
        return self.weights

    def _instantiate_state_specs(
        self,
        state_specs: list[Any],
        *,
        num_kda_slots: int,
        pages_count: int,
        kv_dtype: torch.dtype,
    ) -> dict[str, Any]:
        m = self.cfg.model
        out: dict[str, Any] = {}
        for st in state_specs:
            meta = st.meta
            if st.manager_kind == "kda_state":
                num_heads = int(meta.get("num_heads", m.num_attention_heads))
                heads_per_rank = max(1, num_heads // max(1, self.tp_size))
                out[st.name] = KDAStateManager(
                    num_kda_layers=len(st.layer_indices),
                    num_slots=num_kda_slots,
                    num_heads_per_rank=heads_per_rank,
                    head_dim=int(meta.get("head_dim", getattr(m, "kda_head_dim", 128))),
                    short_conv_k=int(meta.get("short_conv_k", getattr(m, "short_conv_kernel_size", 4))),
                    layer_indices=st.layer_indices,
                    device=self.device,
                    allocate_tensors=True,
                )
            elif st.manager_kind == "dsa_kv":
                out[st.name] = DSAKVStateManager(
                    num_dsa_layers=len(st.layer_indices),
                    num_pages=pages_count,
                    page_size=self.cfg.memory.page_size,
                    kv_lora_rank=int(meta.get("kv_lora_rank", getattr(m, "kv_lora_rank", 512))),
                    qk_rope_head_dim=int(meta.get("qk_rope_head_dim", getattr(m, "qk_rope_head_dim", 0))),
                    index_head_dim=int(meta.get("index_head_dim", getattr(m, "index_head_dim", 128))),
                    kv_dtype=kv_dtype,
                    indexer_dtype=torch.bfloat16,
                    layer_indices=st.layer_indices,
                    device=self.device,
                    allocate_tensors=True,
                )
            elif st.manager_kind == "kv_cache":
                num_kv_heads = int(meta.get("num_kv_heads", m.num_attention_heads))
                head_dim = int(meta.get("head_dim", self._infer_rope_dim()))
                kv_heads_per_rank = max(1, num_kv_heads // max(1, self.tp_size))
                out[st.name] = StandardKVStateManager(
                    num_layers=len(st.layer_indices),
                    num_pages=pages_count,
                    page_size=self.cfg.memory.page_size,
                    num_kv_heads_per_rank=kv_heads_per_rank,
                    head_dim=head_dim,
                    kv_dtype=kv_dtype,
                    layer_indices=st.layer_indices,
                    device=self.device,
                    allocate_tensors=True,
                )
            else:
                mgr_cls = get_state_manager(st.manager_kind)
                out[st.name] = mgr_cls(
                    layer_indices=st.layer_indices,
                    device=self.device,
                    allocate_tensors=True,
                    **meta,
                )
        return out

    def init_states(
        self,
        *,
        num_kda_slots: int = 32,
        num_dsa_pages: int = 256,
        num_kv_pages: int | None = None,
        kv_dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, Any]:
        """Instantiate exactly the StateManagers declared in `self.spec.states` (and companion draft)."""
        pages_count = num_kv_pages if num_kv_pages is not None else num_dsa_pages
        self.states = self._instantiate_state_specs(
            self.spec.states,
            num_kda_slots=num_kda_slots,
            pages_count=pages_count,
            kv_dtype=kv_dtype,
        )
        if self.draft_spec is not None:
            self.draft_states = self._instantiate_state_specs(
                self.draft_spec.states,
                num_kda_slots=num_kda_slots,
                pages_count=pages_count,
                kv_dtype=kv_dtype,
            )
        else:
            self.draft_states = {}
        return self.states

    def _prepare_states_for_step(self, batch: Any, states_map: dict[str, Any] | None = None) -> None:
        """Let every StateManager refresh its own per-step (fixed-address) state/index views."""
        target = self.states if states_map is None else states_map
        for sm in target.values():
            prep = getattr(sm, "prepare_step", None)
            if callable(prep):
                prep(batch, self.ctx)

    def _ensure_req_allocated(
        self,
        req_id: str,
        total_tokens: int,
        states_map: dict[str, Any] | None = None,
    ) -> tuple[int, list[int]]:
        """Delegate per-request allocation to each StateManager without hardcoding state names."""
        target = self.states if states_map is None else states_map
        if states_map is None and req_id not in self._req_seq_len:
            self._req_seq_len[req_id] = 0
        slot_handle = 0
        paged_handles: list[int] = []
        for sm in target.values():
            ensure_fn = getattr(sm, "ensure_req", None)
            if not callable(ensure_fn):
                continue
            handles = ensure_fn(req_id, total_tokens)
            if getattr(sm, "is_paged", False):
                if not paged_handles and handles:
                    paged_handles = handles
            elif handles and slot_handle == 0:
                slot_handle = int(handles[0])
        return slot_handle, paged_handles

    def release_req(self, req_id: str) -> None:
        for sm in (*self.states.values(), *self.draft_states.values()):
            rel_fn = getattr(sm, "release_req", None)
            if callable(rel_fn):
                rel_fn(req_id)
        if self.speculator is not None and hasattr(self.speculator, "release_req"):
            self.speculator.release_req(req_id)
        self._req_seq_len.pop(req_id, None)
        self._req_prompt_ids.pop(req_id, None)
        self._req_prefill_hidden.pop(req_id, None)

    def active_request_handles(self) -> dict[str, dict[str, list[int]]]:
        """Return currently allocated per-request handles across all StateManagers (empty when all released)."""
        active: dict[str, dict[str, list[int]]] = {}
        for name, sm in (*self.states.items(), *self.draft_states.items()):
            req_map = getattr(sm, "_req_handles", None)
            if isinstance(req_map, dict) and req_map:
                active[name] = {k: list(v) for k, v in req_map.items()}
        return active

    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor, req_id: str = "req0") -> torch.Tensor:
        assert self.weights is not None, "Call load_weights() first"
        ids = input_ids.to(self.device, dtype=torch.long).reshape(-1)
        t_len = ids.shape[0]
        page_size = self.cfg.memory.page_size

        kda_slot, pages = self._ensure_req_allocated(req_id, t_len)
        positions = torch.arange(t_len, dtype=torch.int32, device=self.device)
        if pages:
            slots = [pages[p // page_size] * page_size + (p % page_size) for p in range(t_len)]
            block_table = torch.tensor([pages], dtype=torch.int32, device=self.device)
        else:
            slots = [0] * t_len
            block_table = torch.zeros((1, 1), dtype=torch.int32, device=self.device)
        slot_mapping = torch.tensor(slots, dtype=torch.int32, device=self.device)
        seq_lens = torch.tensor([t_len], dtype=torch.int32, device=self.device)
        kda_idx = torch.tensor([kda_slot], dtype=torch.int32, device=self.device)
        cu_seqlens = torch.tensor([0, t_len], dtype=torch.int32, device=self.device)

        self.ctx.workspace.reset()
        self.ctx.capture_hidden_states = self.spec_decode_active
        self.ctx.last_hidden_states = None
        self.ctx.batch_meta = BatchMeta(
            positions=positions,
            slot_mapping=slot_mapping,
            block_table=block_table,
            seq_lens=seq_lens,
            kda_cache_indices=kda_idx,
            cu_seqlens=cu_seqlens,
            is_prefill=True,
        )
        self._prepare_states_for_step({"req_id": req_id, "phase": "prefill", "num_tokens": t_len})
        try:
            logits = self.forward_prefill(ids, self.weights, self.states, self.ctx)
        finally:
            self.ctx.capture_hidden_states = False
        self._req_seq_len[req_id] = t_len
        if self.spec_decode_active and self.ctx.last_hidden_states is not None:
            self._req_prompt_ids[req_id] = ids.detach()
            self._req_prefill_hidden[req_id] = self.ctx.last_hidden_states.detach()
        return logits

    @torch.inference_mode()
    def capture_decode_graphs(
        self,
        batch_sizes: tuple[int, ...] = (1,),
        *,
        max_pages: int = 64,
    ) -> list[int]:
        """Capture static CUDA Graphs for decode batch sizes (CUDA-only, zero host sync)."""
        assert self.weights is not None, "Call load_weights() first"
        if self.device.type != "cuda" or not self.cfg.cuda_graph.enable_decode_graph:
            return []

        self._capture_max_pages = max_pages
        captured: list[int] = []
        kda_dummy_slot = 0
        paged_dummy = 0
        for sm in self.states.values():
            dummy_fn = getattr(sm, "capture_dummy_handle", None)
            if not callable(dummy_fn):
                continue
            if getattr(sm, "is_paged", False):
                paged_dummy = int(dummy_fn())
            else:
                kda_dummy_slot = int(dummy_fn())
        page_size = self.cfg.memory.page_size
        vocab_size = self.spec.vocab_size

        for bs in batch_sizes:
            static_ids = torch.zeros((bs,), dtype=torch.long, device=self.device)
            static_pos = torch.zeros((bs,), dtype=torch.int32, device=self.device)
            static_slot = torch.full((bs,), paged_dummy * page_size, dtype=torch.int32, device=self.device)
            static_bt = torch.full((bs, max_pages), paged_dummy, dtype=torch.int32, device=self.device)
            static_seq = torch.ones((bs,), dtype=torch.int32, device=self.device)
            static_kda = torch.full((bs,), kda_dummy_slot, dtype=torch.int32, device=self.device)
            static_logits = torch.empty((bs, vocab_size), dtype=torch.bfloat16, device=self.device)

            static_meta = BatchMeta(
                positions=static_pos,
                slot_mapping=static_slot,
                block_table=static_bt,
                seq_lens=static_seq,
                kda_cache_indices=static_kda,
                is_prefill=False,
            )

            self.ctx.batch_meta = static_meta
            self._prepare_states_for_step({"phase": "decode", "batch_size": bs, "capturing": True})

            def _capture_fn(
                _ids=static_ids,
                _meta=static_meta,
                _out=static_logits,
            ) -> None:
                self.ctx.workspace.reset()
                self.ctx.batch_meta = _meta
                logits = self.forward_decode(_ids, self.weights, self.states, self.ctx)
                _out.copy_(logits)

            self.cuda_graph.capture_decode(bs, _capture_fn)
            self._decode_graph_buffers[bs] = {
                "token_ids": static_ids,
                "positions": static_pos,
                "slot_mapping": static_slot,
                "block_table": static_bt,
                "seq_lens": static_seq,
                "kda_cache_indices": static_kda,
                "logits": static_logits,
                "max_pages": max_pages,
                "cached_req_id": None,
                "cached_num_pages": 0,
            }
            captured.append(bs)
        if self.spec_decode_active:
            self.capture_spec_graphs(max_pages=max_pages)
        return captured

    @torch.inference_mode()
    def capture_spec_graphs(
        self,
        *,
        verify_lengths: tuple[int, ...] | None = None,
        max_pages: int = 64,
    ) -> dict[str, list[int]]:
        """Capture static CUDA Graphs for companion draft decode (bs=1) and target verify (s_len)."""
        assert self.weights is not None, "Call load_weights() first"
        if (
            self.device.type != "cuda"
            or not self.cfg.cuda_graph.enable_decode_graph
            or not self.spec_decode_active
            or self.speculator is None
        ):
            return {"draft": [], "verify": []}

        self._capture_max_pages = max(self._capture_max_pages, max_pages)
        page_size = self.cfg.memory.page_size
        act_dtype = torch.bfloat16
        if "model.language_model.embed_tokens.weight" in self.weights:
            emb_dt = self.weights["model.language_model.embed_tokens.weight"].dtype
            if emb_dt in (torch.bfloat16, torch.float16, torch.float32):
                act_dtype = emb_dt

        captured_draft: list[int] = []
        captured_verify: list[int] = []

        # 1. Companion draft decode graph (bs = 1)
        if self.draft_spec is not None and self.draft_forward_decode is not None:
            draft_kda_dummy = 0
            draft_paged_dummy = 0
            for sm in self.draft_states.values():
                dummy_fn = getattr(sm, "capture_dummy_handle", None)
                if not callable(dummy_fn):
                    continue
                if getattr(sm, "is_paged", False):
                    draft_paged_dummy = int(dummy_fn())
                else:
                    draft_kda_dummy = int(dummy_fn())

            d_ids = torch.zeros((1,), dtype=torch.long, device=self.device)
            d_h = torch.zeros((1, self.draft_spec.hidden_size), dtype=act_dtype, device=self.device)
            d_pos = torch.zeros((1,), dtype=torch.int32, device=self.device)
            d_slot = torch.full((1,), draft_paged_dummy * page_size, dtype=torch.int32, device=self.device)
            d_bt = torch.full((1, max_pages), draft_paged_dummy, dtype=torch.int32, device=self.device)
            d_seq = torch.ones((1,), dtype=torch.int32, device=self.device)
            d_kda = torch.full((1,), draft_kda_dummy, dtype=torch.int32, device=self.device)
            d_cu = torch.tensor([0, 1], dtype=torch.int32, device=self.device)
            d_logits = torch.empty((1, self.draft_spec.vocab_size), dtype=act_dtype, device=self.device)
            d_out_h = torch.empty((1, self.draft_spec.hidden_size), dtype=act_dtype, device=self.device)

            d_meta = BatchMeta(
                positions=d_pos,
                slot_mapping=d_slot,
                block_table=d_bt,
                seq_lens=d_seq,
                kda_cache_indices=d_kda,
                cu_seqlens=d_cu,
                is_prefill=False,
            )
            self.ctx.batch_meta = d_meta
            self._prepare_states_for_step(
                {"phase": "decode", "batch_size": 1, "capturing": True},
                states_map=self.draft_states,
            )

            def _draft_capture_fn(
                _ids=d_ids,
                _h=d_h,
                _meta=d_meta,
                _out_l=d_logits,
                _out_h=d_out_h,
            ) -> None:
                self.ctx.workspace.reset()
                self.ctx.batch_meta = _meta
                logits, out_h = self.draft_forward_decode(
                    _ids, _h, self.weights, self.draft_states, self.ctx
                )
                _out_l.copy_(logits)
                _out_h.copy_(out_h)

            self.cuda_graph.capture_draft(1, _draft_capture_fn)
            self._draft_graph_buffers[1] = {
                "token_ids": d_ids,
                "hidden_state": d_h,
                "positions": d_pos,
                "slot_mapping": d_slot,
                "block_table": d_bt,
                "seq_lens": d_seq,
                "kda_cache_indices": d_kda,
                "logits": d_logits,
                "out_hidden": d_out_h,
                "max_pages": max_pages,
                "cached_req_id": None,
                "cached_num_pages": 0,
            }
            captured_draft.append(1)

        # 2. Target speculative verify graph(s) (s_len = K + 1)
        v_lens = (
            verify_lengths
            if verify_lengths is not None
            else (int(self.speculator.num_verify_tokens),)
        )
        kda_dummy_slot = 0
        paged_dummy = 0
        for sm in self.states.values():
            dummy_fn = getattr(sm, "capture_dummy_handle", None)
            if not callable(dummy_fn):
                continue
            if getattr(sm, "is_paged", False):
                paged_dummy = int(dummy_fn())
            else:
                kda_dummy_slot = int(dummy_fn())

        # Pre-allocate fixed-address KDA rollback buffers at max(v_lens) before capturing any verify graph
        max_v_len = max((int(v) for v in v_lens), default=0)
        if max_v_len > 0:
            for sm in self.states.values():
                ensure_spec = getattr(sm, "ensure_spec_buffers", None)
                if callable(ensure_spec):
                    ensure_spec(1, max_v_len)

        zero_acc = torch.zeros((1,), dtype=torch.int32, device=self.device)
        for s_len in v_lens:
            s_len = int(s_len)
            if s_len <= 0:
                continue
            step_offsets = torch.arange(s_len, dtype=torch.int32, device=self.device)
            v_ids = torch.zeros((s_len,), dtype=torch.long, device=self.device)
            v_pos = step_offsets.clone()
            v_slot = (paged_dummy * page_size + step_offsets).to(torch.int32)
            v_bt = torch.full((s_len, max_pages), paged_dummy, dtype=torch.int32, device=self.device)
            v_seq = (step_offsets + 1).to(torch.int32)
            v_kda = torch.full((1,), kda_dummy_slot, dtype=torch.int32, device=self.device)
            v_logits = torch.empty((s_len, self.spec.vocab_size), dtype=act_dtype, device=self.device)
            v_hidden = torch.empty((s_len, self.spec.hidden_size), dtype=act_dtype, device=self.device)

            v_meta = BatchMeta(
                positions=v_pos,
                slot_mapping=v_slot,
                block_table=v_bt,
                seq_lens=v_seq,
                kda_cache_indices=v_kda,
                accept_lens=None,
                is_prefill=False,
            )

            # Activate fixed-address rollback views on dummy slot so bind() captures them directly
            snap_batch = {"slots": [kda_dummy_slot], "num_verify_tokens": s_len}
            for sm in self.states.values():
                snap_fn = getattr(sm, "snapshot_for_spec", None)
                if callable(snap_fn):
                    snap_fn(snap_batch)

            self.ctx.batch_meta = v_meta
            self._prepare_states_for_step({"phase": "verify", "num_tokens": s_len, "capturing": True})

            def _verify_capture_fn(
                _ids=v_ids,
                _meta=v_meta,
                _out_l=v_logits,
                _out_h=v_hidden,
            ) -> None:
                self.ctx.workspace.reset()
                self.ctx.capture_hidden_states = True
                self.ctx.last_hidden_states = None
                self.ctx.batch_meta = _meta
                logits = self.forward_verify(_ids, self.weights, self.states, self.ctx)
                _out_l.copy_(logits)
                if self.ctx.last_hidden_states is not None:
                    _out_h.copy_(self.ctx.last_hidden_states)

            try:
                self.cuda_graph.capture_verify(s_len, _verify_capture_fn)
            finally:
                self.ctx.capture_hidden_states = False
                self.ctx.last_hidden_states = None
                for sm in self.states.values():
                    commit_fn = getattr(sm, "commit_spec", None)
                    if callable(commit_fn):
                        commit_fn({}, zero_acc)

            self._verify_graph_buffers[s_len] = {
                "verify_ids": v_ids,
                "step_offsets": step_offsets,
                "positions": v_pos,
                "slot_mapping": v_slot,
                "block_table": v_bt,
                "seq_lens": v_seq,
                "kda_cache_indices": v_kda,
                "logits": v_logits,
                "hidden_states": v_hidden,
                "max_pages": max_pages,
                "cached_req_id": None,
                "cached_num_pages": 0,
            }
            captured_verify.append(s_len)

        return {"draft": captured_draft, "verify": captured_verify}

    @torch.inference_mode()
    def decode_step(self, token_id: torch.Tensor, req_id: str = "req0") -> torch.Tensor:
        assert self.weights is not None, "Call load_weights() first"
        ids = (
            token_id.reshape(1)
            if (token_id.device == self.device and token_id.dtype == torch.long)
            else token_id.to(self.device, dtype=torch.long).reshape(1)
        )
        pos = self._req_seq_len[req_id]
        new_len = pos + 1
        page_size = self.cfg.memory.page_size

        kda_slot, pages = self._ensure_req_allocated(req_id, new_len)
        phys_slot = pages[pos // page_size] * page_size + (pos % page_size) if pages else 0

        if self.cuda_graph.has_decode_graph(1) and len(pages) <= self._decode_graph_buffers[1]["max_pages"]:
            buf = self._decode_graph_buffers[1]
            buf["token_ids"].copy_(ids)
            buf["positions"].fill_(pos)
            buf["slot_mapping"].fill_(phys_slot)
            n_pages = len(pages)
            if n_pages > 0 and (
                buf["cached_req_id"] != req_id or buf["cached_num_pages"] != n_pages
            ):
                if buf["cached_req_id"] == req_id and n_pages == buf["cached_num_pages"] + 1:
                    buf["block_table"][0, n_pages - 1].fill_(pages[-1])
                else:
                    buf["block_table"][0, :n_pages].copy_(
                        torch.tensor(pages, dtype=torch.int32, device=self.device)
                    )
                buf["cached_req_id"] = req_id
                buf["cached_num_pages"] = n_pages
            buf["seq_lens"].fill_(new_len)
            buf["kda_cache_indices"].fill_(kda_slot)
            self._prepare_states_for_step({"req_id": req_id, "phase": "decode", "pos": pos, "new_len": new_len})
            self.cuda_graph.replay_decode(1)
            self._req_seq_len[req_id] = new_len
            return buf["logits"]

        bt = (
            torch.tensor([pages], dtype=torch.int32, device=self.device)
            if pages
            else torch.zeros((1, 1), dtype=torch.int32, device=self.device)
        )
        self.ctx.workspace.reset()
        self.ctx.batch_meta = BatchMeta(
            positions=torch.tensor([pos], dtype=torch.int32, device=self.device),
            slot_mapping=torch.tensor([phys_slot], dtype=torch.int32, device=self.device),
            block_table=bt,
            seq_lens=torch.tensor([new_len], dtype=torch.int32, device=self.device),
            kda_cache_indices=torch.tensor([kda_slot], dtype=torch.int32, device=self.device),
            is_prefill=False,
        )
        self._prepare_states_for_step({"req_id": req_id, "phase": "decode", "pos": pos, "new_len": new_len})
        logits = self.forward_decode(ids, self.weights, self.states, self.ctx)
        self._req_seq_len[req_id] = new_len
        return logits

    # ------------------------------------------------------------------
    # Speculative Decoding (Companion Draft Extend/Decode + Target Verify)
    # ------------------------------------------------------------------

    def _replay_draft_one(
        self,
        req_id: str,
        tok_id: torch.Tensor,
        hidden_row: torch.Tensor,
        *,
        pos: int,
        kda_slot: int,
        pages: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        buf = self._draft_graph_buffers[1]
        page_size = self.cfg.memory.page_size
        end_len = pos + 1
        phys_slot = pages[pos // page_size] * page_size + (pos % page_size) if pages else 0

        buf["token_ids"].copy_(tok_id)
        buf["hidden_state"].copy_(hidden_row)
        buf["positions"].fill_(pos)
        buf["slot_mapping"].fill_(phys_slot)
        n_pages = len(pages)
        if n_pages > 0 and (
            buf["cached_req_id"] != req_id or buf["cached_num_pages"] != n_pages
        ):
            if buf["cached_req_id"] == req_id and n_pages == buf["cached_num_pages"] + 1:
                buf["block_table"][0, n_pages - 1].fill_(pages[-1])
            else:
                buf["block_table"][0, :n_pages].copy_(
                    torch.tensor(pages, dtype=torch.int32, device=self.device)
                )
            buf["cached_req_id"] = req_id
            buf["cached_num_pages"] = n_pages
        buf["seq_lens"].fill_(end_len)
        buf["kda_cache_indices"].fill_(kda_slot)
        self._prepare_states_for_step(
            {"req_id": req_id, "phase": "decode", "num_tokens": 1},
            states_map=self.draft_states,
        )
        self.cuda_graph.replay_draft(1)
        return buf["logits"], buf["out_hidden"]

    @torch.inference_mode()
    def draft_extend(
        self,
        req_id: str,
        token_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        start_pos: int,
        last_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run companion draft model over `t_len` accepted/prompt tokens starting at `start_pos`."""
        assert self.weights is not None and self.has_draft_model
        ids = (
            token_ids.reshape(-1)
            if (token_ids.device == self.device and token_ids.dtype == torch.long)
            else token_ids.to(self.device, dtype=torch.long).reshape(-1)
        )
        h = hidden_states if hidden_states.device == self.device else hidden_states.to(self.device)
        t_len = int(ids.shape[0])
        end_len = start_pos + t_len
        page_size = self.cfg.memory.page_size

        kda_slot, pages = self._ensure_req_allocated(req_id, end_len, states_map=self.draft_states)

        # CUDA Graph fast path: 1-token draft decode OR short causal extend (2..8 accepted tokens)
        if (
            self.cuda_graph.has_draft_graph(1)
            and len(pages) <= self._draft_graph_buffers[1]["max_pages"]
            and (t_len == 1 or (last_only and 1 < t_len <= 8))
        ):
            out_l: torch.Tensor | None = None
            out_h: torch.Tensor | None = None
            for i in range(t_len):
                out_l, out_h = self._replay_draft_one(
                    req_id,
                    ids[i : i + 1],
                    h[i : i + 1],
                    pos=start_pos + i,
                    kda_slot=kda_slot,
                    pages=pages,
                )
            assert out_l is not None and out_h is not None
            return out_l, out_h

        positions = torch.arange(start_pos, end_len, dtype=torch.int32, device=self.device)
        if pages:
            slots = [
                pages[p // page_size] * page_size + (p % page_size)
                for p in range(start_pos, end_len)
            ]
            block_table = torch.tensor([pages], dtype=torch.int32, device=self.device)
        else:
            slots = [0] * t_len
            block_table = torch.zeros((1, 1), dtype=torch.int32, device=self.device)

        self.ctx.workspace.reset()
        self.ctx.batch_meta = BatchMeta(
            positions=positions,
            slot_mapping=torch.tensor(slots, dtype=torch.int32, device=self.device),
            block_table=block_table,
            seq_lens=torch.tensor([end_len], dtype=torch.int32, device=self.device),
            kda_cache_indices=torch.tensor([kda_slot], dtype=torch.int32, device=self.device),
            cu_seqlens=torch.tensor([0, t_len], dtype=torch.int32, device=self.device),
            is_prefill=(t_len > 1),
        )
        phase = "decode" if (t_len == 1 and self.draft_forward_decode is not None) else "prefill"
        self._prepare_states_for_step(
            {"req_id": req_id, "phase": phase, "num_tokens": t_len},
            states_map=self.draft_states,
        )
        fn = self.draft_forward_decode if phase == "decode" else self.draft_forward_prefill
        assert fn is not None, f"Companion draft model does not compile phase '{phase}'"
        return fn(ids, h, self.weights, self.draft_states, self.ctx)

    @torch.inference_mode()
    def draft_decode_step(
        self,
        req_id: str,
        token_id: torch.Tensor,
        hidden_state: torch.Tensor,
        *,
        pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one autoregressive decode step of the companion draft model at `pos`."""
        return self.draft_extend(req_id, token_id.reshape(1), hidden_state.reshape(1, -1), start_pos=pos)

    @torch.inference_mode()
    def verify_step(self, verify_ids: torch.Tensor, *, req_id: str = "req0") -> torch.Tensor:
        """Run target `forward_verify` on `S = K + 1` candidate tokens, snapshotting states for rollback."""
        assert self.weights is not None, "Call load_weights() first"
        ids = (
            verify_ids.reshape(-1)
            if (verify_ids.device == self.device and verify_ids.dtype == torch.long)
            else verify_ids.to(self.device, dtype=torch.long).reshape(-1)
        )
        s_len = int(ids.shape[0])
        base_pos = self._req_seq_len[req_id]
        end_len = base_pos + s_len
        page_size = self.cfg.memory.page_size

        kda_slot, pages = self._ensure_req_allocated(req_id, end_len)
        snap_batch = {"req_id": req_id, "req_ids": [req_id], "num_verify_tokens": s_len}
        for sm in self.states.values():
            snap_fn = getattr(sm, "snapshot_for_spec", None)
            if callable(snap_fn):
                snap_fn(snap_batch)

        # CUDA Graph fast path for static verify length S = K + 1
        if (
            self.cuda_graph.has_verify_graph(s_len)
            and len(pages) <= self._verify_graph_buffers[s_len]["max_pages"]
        ):
            buf = self._verify_graph_buffers[s_len]
            buf["verify_ids"].copy_(ids)
            buf["positions"].copy_(buf["step_offsets"]).add_(base_pos)
            buf["seq_lens"].copy_(buf["step_offsets"]).add_(base_pos + 1)
            if pages:
                first_page_idx = base_pos // page_size
                last_page_idx = (end_len - 1) // page_size
                if first_page_idx == last_page_idx:
                    base_slot = pages[first_page_idx] * page_size + (base_pos % page_size)
                    buf["slot_mapping"].copy_(buf["step_offsets"]).add_(base_slot)
                else:
                    slots = [
                        pages[p // page_size] * page_size + (p % page_size)
                        for p in range(base_pos, end_len)
                    ]
                    buf["slot_mapping"].copy_(
                        torch.tensor(slots, dtype=torch.int32, device=self.device)
                    )
                n_pages = len(pages)
                if buf["cached_req_id"] != req_id or buf["cached_num_pages"] != n_pages:
                    if buf["cached_req_id"] == req_id and n_pages == buf["cached_num_pages"] + 1:
                        buf["block_table"][:, n_pages - 1].fill_(pages[-1])
                    else:
                        pages_t = torch.tensor(pages, dtype=torch.int32, device=self.device)
                        buf["block_table"][:, :n_pages].copy_(pages_t.unsqueeze(0))
                    buf["cached_req_id"] = req_id
                    buf["cached_num_pages"] = n_pages
            else:
                buf["slot_mapping"].zero_()
            buf["kda_cache_indices"].fill_(kda_slot)
            self._prepare_states_for_step({"req_id": req_id, "phase": "verify", "num_tokens": s_len})
            self.cuda_graph.replay_verify(s_len)
            self.ctx.last_hidden_states = buf["hidden_states"]
            return buf["logits"]

        positions = torch.arange(base_pos, end_len, dtype=torch.int32, device=self.device)
        if pages:
            slots = [
                pages[p // page_size] * page_size + (p % page_size)
                for p in range(base_pos, end_len)
            ]
            block_table = torch.tensor([pages], dtype=torch.int32, device=self.device)
        else:
            slots = [0] * s_len
            block_table = torch.zeros((1, 1), dtype=torch.int32, device=self.device)

        self.ctx.workspace.reset()
        self.ctx.capture_hidden_states = True
        self.ctx.last_hidden_states = None
        self.ctx.batch_meta = BatchMeta(
            positions=positions,
            slot_mapping=torch.tensor(slots, dtype=torch.int32, device=self.device),
            block_table=block_table,
            seq_lens=torch.tensor([end_len], dtype=torch.int32, device=self.device),
            kda_cache_indices=torch.tensor([kda_slot], dtype=torch.int32, device=self.device),
            accept_lens=None,
            is_prefill=False,
        )
        self._prepare_states_for_step({"req_id": req_id, "phase": "verify", "num_tokens": s_len})
        try:
            logits = self.forward_verify(ids, self.weights, self.states, self.ctx)
        finally:
            self.ctx.capture_hidden_states = False
        return logits

    @torch.inference_mode()
    def prime_spec_after_prefill(
        self,
        req_id: str,
        first_token: int,
        *,
        temperature: float = 0.0,
    ) -> None:
        """Populate companion draft KV cache right after target prefill samples `first_token`."""
        if not self.spec_decode_active or self.speculator is None:
            return
        prompt_ids = self._req_prompt_ids.pop(req_id, None)
        prefill_h = self._req_prefill_hidden.pop(req_id, None)
        if prompt_ids is None or prefill_h is None:
            return
        on_prefill = getattr(self.speculator, "on_prefill", None)
        if callable(on_prefill):
            on_prefill(
                req_id=req_id,
                prompt_ids=prompt_ids,
                first_token=first_token,
                target_hidden=prefill_h,
                runner=self,
                temperature=temperature,
            )

    @torch.inference_mode()
    def spec_decode_step(
        self,
        last_token: int,
        *,
        req_id: str = "req0",
        temperature: float = 0.0,
        num_draft_steps: int | None = None,
    ) -> SpecStepResult:
        """Execute one full propose (K draft steps) -> target verify (K+1) -> accept/rollback -> draft extend."""
        assert self.spec_decode_active and self.speculator is not None
        batch = {
            "req_id": req_id,
            "last_token": int(last_token),
            "temperature": float(temperature),
            "runner": self,
        }
        if num_draft_steps is not None:
            batch["num_draft_steps"] = int(num_draft_steps)
        draft = self.speculator.propose(batch, self, self.ctx)
        target_logits = self.speculator.verify(batch, draft, self, self.ctx)
        return self.speculator.accept_and_commit(
            batch, draft, target_logits, list(self.states.values()), self.ctx
        )

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: list[int] | torch.Tensor,
        *,
        max_new_tokens: int = 16,
        temperature: float = 0.0,
        req_id: str = "req0",
    ) -> list[int]:
        if isinstance(prompt_ids, list):
            p_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=self.device)
        else:
            p_tensor = prompt_ids.to(self.device, dtype=torch.long)

        logits = self.prefill(p_tensor, req_id=req_id)
        next_tok = lightops.ops.sample_tokens(logits[-1:], temperature=temperature)
        generated = [int(next_tok.item())]

        if self.spec_decode_active and max_new_tokens > 1 and self.speculator is not None:
            self.prime_spec_after_prefill(req_id, generated[0], temperature=temperature)
            while len(generated) < max_new_tokens:
                remaining = max_new_tokens - len(generated)
                if remaining == 1:
                    tok_t = torch.tensor([generated[-1]], dtype=torch.long, device=self.device)
                    logits = self.decode_step(tok_t, req_id=req_id)
                    nxt = lightops.ops.sample_tokens(logits[-1:], temperature=temperature)
                    generated.append(int(nxt.item()))
                    break
                default_k = getattr(self.speculator, "num_draft_steps", 1)
                v_len = int(getattr(self.speculator, "num_verify_tokens", default_k + 1))
                k_steps = (
                    default_k
                    if self.cuda_graph.has_verify_graph(v_len)
                    else min(default_k, remaining - 1)
                )
                res = self.spec_decode_step(
                    generated[-1],
                    req_id=req_id,
                    temperature=temperature,
                    num_draft_steps=k_steps,
                )
                generated.extend(res.accepted_tokens[:remaining])
        else:
            for _ in range(max_new_tokens - 1):
                logits = self.decode_step(next_tok, req_id=req_id)
                next_tok = lightops.ops.sample_tokens(logits[-1:], temperature=temperature)
                generated.append(int(next_tok.item()))

        self.release_req(req_id)
        return generated
