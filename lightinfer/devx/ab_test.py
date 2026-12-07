"""One-click A/B verification & profiling on a weight-resident ModelRunner.

Shares the exact same GPU/CPU WeightStore and initial state snapshot between baseline
and candidate forwards (from a hand-edited `.py` file or an alternate EngineConfig/FusionConfig).
Correctness probes never contaminate timing measurements.
"""

from __future__ import annotations

import ast
import difflib
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from lightops.dispatch.hot_reload import (
    KernelRegistrySnapshot,
    restore_kernel_registry,
    snapshot_kernel_registry,
)

from lightinfer.config import EngineConfig
from lightinfer.runtime.model_runner import ModelRunner


@dataclass(frozen=True)
class StepComparison:
    step_name: str
    max_abs_diff: float
    mean_abs_diff: float
    cosine_sim: float
    baseline_top1: int
    candidate_top1: int
    top1_match: bool
    passed: bool


@dataclass(frozen=True)
class ABReport:
    baseline_slot: str
    candidate_slot: str
    steps: tuple[StepComparison, ...]
    all_passed: bool
    baseline_ops: dict[str, int]
    candidate_ops: dict[str, int]
    op_delta: dict[str, int]
    source_diff: str
    baseline_ms: float | None = None
    candidate_ms: float | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    def format_summary(self) -> str:
        lines = [
            f"=== Light A/B Report ({self.baseline_slot} vs {self.candidate_slot}) ===",
            f"Overall Correctness: {'PASS' if self.all_passed else 'FAIL'}",
        ]
        for s in self.steps:
            status = "OK" if s.passed else "DIFF"
            lines.append(
                f"  [{status}] {s.step_name}: max_abs={s.max_abs_diff:.3e}, "
                f"cos={s.cosine_sim:.6f}, top1={s.baseline_top1} vs {s.candidate_top1}"
            )
        if self.op_delta:
            delta_str = ", ".join(f"{k}:{v:+d}" for k, v in sorted(self.op_delta.items()))
            lines.append(f"LightOps Call Delta: {delta_str}")
        else:
            lines.append("LightOps Call Delta: identical operator counts")
        if self.baseline_ms is not None and self.candidate_ms is not None:
            diff_pct = (
                ((self.candidate_ms - self.baseline_ms) / self.baseline_ms * 100.0)
                if self.baseline_ms > 0
                else 0.0
            )
            lines.append(
                f"Timing (probes disabled): baseline={self.baseline_ms:.3f} ms, "
                f"candidate={self.candidate_ms:.3f} ms ({diff_pct:+.1f}%)"
            )
        for note in self.notes:
            lines.append(f"Note: {note}")
        return "\n".join(lines)


def _extract_lightops_calls(source: str, phase: str = "decode") -> Counter[str]:
    counts: Counter[str] = Counter()
    tree = ast.parse(source)
    target_fn = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == f"forward_{phase}":
            target_fn = node
            break
    if target_fn is None:
        return counts
    for node in ast.walk(target_fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            # Match lightops.ops.<name>
            val = node.func.value
            if (
                isinstance(val, ast.Attribute)
                and val.attr == "ops"
                and isinstance(val.value, ast.Name)
                and val.value.id == "lightops"
            ):
                counts[node.func.attr] += 1
    return counts


def _compare_logits(
    step_name: str, base: torch.Tensor, cand: torch.Tensor, *, atol: float, rtol: float
) -> StepComparison:
    bf = base[-1].detach().float().cpu()
    cf = cand[-1].detach().float().cpu()
    diff = (bf - cf).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    denom = float(bf.norm().item() * cf.norm().item())
    cos = float(F.cosine_similarity(bf.unsqueeze(0), cf.unsqueeze(0)).item()) if denom > 0 else 1.0
    b_top = int(bf.argmax().item())
    c_top = int(cf.argmax().item())
    passed = bool(torch.allclose(cf, bf, atol=atol, rtol=rtol))
    return StepComparison(
        step_name=step_name,
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        cosine_sim=cos,
        baseline_top1=b_top,
        candidate_top1=c_top,
        top1_match=(b_top == c_top),
        passed=passed,
    )


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def run_ab_compare(
    runner: ModelRunner,
    prompt_ids: list[int] | torch.Tensor,
    *,
    candidate_file: str | Path | None = None,
    candidate_cfg: EngineConfig | None = None,
    candidate_kernel_file: str | Path | None = None,
    candidate_kernel_cu: str | Path | Sequence[str | Path] | None = None,
    candidate_kernel_fn: Callable[..., Any] | None = None,
    candidate_kernel_op: str | None = None,
    candidate_kernel_backend: str | None = None,
    candidate_kernel_fn_name: str | None = None,
    candidate_kernel_kwargs: dict[str, Any] | None = None,
    baseline_slot: str = "default",
    candidate_slot: str = "candidate",
    decode_steps: int = 2,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    measure_timing: bool = False,
    warmup: int = 1,
    measure_iters: int = 3,
    phase_for_op_diff: str = "decode",
) -> ABReport:
    """Run deterministic A/B correctness (and optional separate timing) on a single weight-resident runner.

    Supports comparing:
    - Hand-edited forward file (`candidate_file`)
    - Alternate compiler/fusion config (`candidate_cfg`)
    - Online hot-reloaded LightOps kernel (`candidate_kernel_file` / `candidate_kernel_cu` / `candidate_kernel_fn`)
    - Or any combination of the above on identical weights and initial state snapshot.
    """
    if runner.weights is None:
        raise RuntimeError("ModelRunner must have weights loaded before running A/B compare")

    kernel_sources_given = sum(
        x is not None for x in (candidate_kernel_file, candidate_kernel_cu, candidate_kernel_fn)
    )
    if kernel_sources_given > 1:
        raise ValueError(
            "Provide at most one of candidate_kernel_file, candidate_kernel_cu, or candidate_kernel_fn"
        )
    has_kernel_cand = kernel_sources_given == 1
    has_forward_cand = (
        candidate_file is not None
        or candidate_cfg is not None
        or candidate_slot in runner.slots
    )
    if not has_forward_cand and not has_kernel_cand:
        raise ValueError(
            "Provide candidate_file, candidate_cfg, candidate_kernel_*, or an already-loaded candidate_slot"
        )

    prev_active = runner.active_slot
    init_snap = runner.snapshot_states()
    init_kernel_snap = snapshot_kernel_registry()
    notes: list[str] = []

    # 1. Load candidate forward into its own slot if requested; otherwise reuse baseline forward
    if candidate_file is not None:
        res = runner.reload_forward_from_file(
            candidate_file, slot=candidate_slot, activate=False, recapture_graphs=False
        )
        if not res.ok:
            raise RuntimeError(f"Failed to load candidate file '{candidate_file}': {res.error}")
        effective_cand_slot = candidate_slot
    elif candidate_cfg is not None:
        res = runner.reload_forward_from_compiler(
            candidate_cfg, slot=candidate_slot, activate=False, recapture_graphs=False
        )
        if not res.ok:
            raise RuntimeError(f"Failed to compile candidate config: {res.error}")
        effective_cand_slot = candidate_slot
    elif candidate_slot in runner.slots:
        effective_cand_slot = candidate_slot
    else:
        effective_cand_slot = baseline_slot

    base_slot_obj = runner.slots[baseline_slot]
    cand_slot_obj = runner.slots[effective_cand_slot]

    # 2. Compute operator call delta & unified source diff
    base_ops = _extract_lightops_calls(base_slot_obj.source, phase=phase_for_op_diff)
    cand_ops = _extract_lightops_calls(cand_slot_obj.source, phase=phase_for_op_diff)
    all_op_names = sorted(set(base_ops) | set(cand_ops))
    op_delta = {k: cand_ops[k] - base_ops[k] for k in all_op_names if cand_ops[k] != base_ops[k]}
    source_diff = "".join(
        difflib.unified_diff(
            base_slot_obj.source.splitlines(keepends=True),
            cand_slot_obj.source.splitlines(keepends=True),
            fromfile=f"{baseline_slot}.py",
            tofile=f"{effective_cand_slot}.py",
            n=2,
        )
    )

    p_tensor = (
        torch.tensor(prompt_ids, dtype=torch.long, device=runner.device)
        if isinstance(prompt_ids, list)
        else prompt_ids.to(runner.device, dtype=torch.long)
    )

    cand_kernel_snap: KernelRegistrySnapshot = init_kernel_snap
    report_cand_label = effective_cand_slot

    try:
        # 3. Run baseline (prefill + forced greedy decode tokens) under pristine kernel registry
        restore_kernel_registry(init_kernel_snap)
        runner.restore_states(init_snap)
        runner.use_slot(baseline_slot, recapture_graphs=False)
        base_logits: list[tuple[str, torch.Tensor]] = []
        forced_tokens: list[int] = []

        lg = runner.prefill(p_tensor, req_id="__ab__")
        base_logits.append(("prefill", lg.detach().clone()))
        tok = int(lg[-1].argmax().item())
        for step in range(decode_steps):
            forced_tokens.append(tok)
            lg = runner.decode_step(torch.tensor([tok], device=runner.device), req_id="__ab__")
            base_logits.append((f"decode_{step}", lg.detach().clone()))
            tok = int(lg[-1].argmax().item())

        # 4. Hot-reload candidate kernel (if provided) and capture candidate kernel snapshot
        if has_kernel_cand:
            extra_kw = dict(candidate_kernel_kwargs or {})
            if candidate_kernel_file is not None:
                k_res = runner.reload_kernel_from_file(
                    candidate_kernel_file,
                    op=candidate_kernel_op,
                    backend=candidate_kernel_backend,
                    fn_name=candidate_kernel_fn_name,
                    recapture_graphs=False,
                    **extra_kw,
                )
            elif candidate_kernel_cu is not None:
                if candidate_kernel_op is None:
                    raise ValueError("candidate_kernel_op is required when using candidate_kernel_cu")
                k_res = runner.reload_kernel_from_cu(
                    candidate_kernel_cu,
                    op=candidate_kernel_op,
                    backend=candidate_kernel_backend or "cuda",
                    fn_name=candidate_kernel_fn_name,
                    recapture_graphs=False,
                    **extra_kw,
                )
            else:
                if candidate_kernel_op is None or candidate_kernel_fn is None:
                    raise ValueError("candidate_kernel_op is required when using candidate_kernel_fn")
                k_res = runner.reload_kernel_fn(
                    candidate_kernel_op,
                    candidate_kernel_fn,
                    backend=candidate_kernel_backend,
                    recapture_graphs=False,
                    **extra_kw,
                )
            if not k_res.ok:
                raise RuntimeError(f"Failed to hot-reload candidate kernel: {k_res.error}")
            cand_kernel_snap = snapshot_kernel_registry()
            swapped_desc = ", ".join(f"{r.op}[{r.backend}]" for r in k_res.records)
            notes.append(f"Hot-reloaded kernel(s): {swapped_desc}")
            report_cand_label = (
                f"{effective_cand_slot}+kernel({swapped_desc})"
                if effective_cand_slot == baseline_slot
                else f"{effective_cand_slot}+{swapped_desc}"
            )

        # 5. Run candidate from exact same initial state & exact same forced tokens
        runner.restore_states(init_snap)
        runner.use_slot(effective_cand_slot, recapture_graphs=False)
        cand_logits: list[tuple[str, torch.Tensor]] = []

        lg = runner.prefill(p_tensor, req_id="__ab__")
        cand_logits.append(("prefill", lg.detach().clone()))
        for step, forced_tok in enumerate(forced_tokens):
            lg = runner.decode_step(torch.tensor([forced_tok], device=runner.device), req_id="__ab__")
            cand_logits.append((f"decode_{step}", lg.detach().clone()))

        comparisons = tuple(
            _compare_logits(name, b_t, c_t, atol=atol, rtol=rtol)
            for (name, b_t), (_, c_t) in zip(base_logits, cand_logits, strict=True)
        )

        # 6. Optional separate timing (zero probes active)
        base_ms: float | None = None
        cand_ms: float | None = None
        if measure_timing and measure_iters > 0:
            prev_cap = runner.ctx.capture_probe_tensors
            runner.ctx.capture_probe_tensors = False

            def _bench(slot_name: str, k_snap: KernelRegistrySnapshot) -> float:
                restore_kernel_registry(k_snap)
                runner.use_slot(slot_name, recapture_graphs=False)
                for _ in range(warmup):
                    runner.restore_states(init_snap)
                    runner.prefill(p_tensor, req_id="__ab__")
                    for ft in forced_tokens:
                        runner.decode_step(torch.tensor([ft], device=runner.device), req_id="__ab__")
                _sync_device(runner.device)
                t0 = time.perf_counter()
                for _ in range(measure_iters):
                    runner.restore_states(init_snap)
                    runner.prefill(p_tensor, req_id="__ab__")
                    for ft in forced_tokens:
                        runner.decode_step(torch.tensor([ft], device=runner.device), req_id="__ab__")
                _sync_device(runner.device)
                return (time.perf_counter() - t0) * 1000.0 / measure_iters

            base_ms = _bench(baseline_slot, init_kernel_snap)
            cand_ms = _bench(effective_cand_slot, cand_kernel_snap)
            runner.ctx.capture_probe_tensors = prev_cap
    finally:
        restore_kernel_registry(init_kernel_snap)
        runner.restore_states(init_snap)
        runner.use_slot(prev_active, recapture_graphs=False)

    return ABReport(
        baseline_slot=baseline_slot,
        candidate_slot=report_cand_label,
        steps=comparisons,
        all_passed=all(c.passed for c in comparisons),
        baseline_ops=dict(base_ops),
        candidate_ops=dict(cand_ops),
        op_delta=op_delta,
        source_diff=source_diff,
        baseline_ms=base_ms,
        candidate_ms=cand_ms,
        notes=tuple(notes),
    )
