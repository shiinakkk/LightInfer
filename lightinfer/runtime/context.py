from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import torch
from lightops import Workspace


@dataclass
class BatchMeta:
    """Per-step GPU metadata consumed by compiled forward_{prefill,decode,verify}."""

    positions: torch.Tensor
    slot_mapping: torch.Tensor
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    kda_cache_indices: torch.Tensor
    cu_seqlens: torch.Tensor | None = None
    accept_lens: torch.Tensor | None = None
    is_prefill: bool = True
    seq_id: int = 0
    return_all_logits: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecContext:
    """Managed GPU execution context passed to compiled forward_* and plugins.

    Provides named CUDA streams (compute/comm/dma), static Workspace, per-step BatchMeta,
    RoPE cos/sin cache, TP group handle, and optional golden-diff probe recording.
    """

    device: torch.device
    workspace: Workspace
    compute_stream: Any = None
    aux_stream: Any = None
    comm_stream: Any = None
    dma_stream: Any = None
    enable_dual_stream_moe: bool = True
    tp_group: Any = None
    tp_rank: int = 0
    tp_size: int = 1
    symm_buf: torch.Tensor | None = None
    symm_group_name: str | None = None
    symm_hdl: Any = None
    batch_meta: BatchMeta | None = None
    rope_cos: torch.Tensor | None = None
    rope_sin: torch.Tensor | None = None
    capture_hidden_states: bool = False
    last_hidden_states: torch.Tensor | None = None
    graph_breaks: list[str] = field(default_factory=list)
    probes: dict[str, tuple[float, float]] = field(default_factory=dict)
    capture_probe_tensors: bool = False
    probe_tensors: dict[str, torch.Tensor] = field(default_factory=dict)
    probe_order: list[str] = field(default_factory=list)
    probe_hook: Any = None

    @classmethod
    def create(
        cls,
        device: torch.device | str,
        workspace_bytes: int,
        *,
        tp_group: Any = None,
        tp_rank: int = 0,
        tp_size: int = 1,
        max_rope_len: int = 32768,
        rope_dim: int = 128,
        rope_theta: float = 10000.0,
    ) -> ExecContext:
        dev = torch.device(device)
        ws = Workspace.allocate(workspace_bytes, device=dev)
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=dev) / rope_dim)
        )
        t = torch.arange(max_rope_len, dtype=torch.float32, device=dev)
        freqs = torch.outer(t, inv_freq)
        rope_cos = torch.cos(freqs).contiguous()
        rope_sin = torch.sin(freqs).contiguous()

        dual_stream = os.environ.get("LIGHTINFER_DUAL_STREAM_MOE", "1").strip() not in ("0", "false", "False")
        if dev.type == "cuda" and torch.cuda.is_available():
            return cls(
                device=dev,
                workspace=ws,
                compute_stream=torch.cuda.current_stream(dev),
                aux_stream=torch.cuda.Stream(device=dev),
                comm_stream=torch.cuda.Stream(device=dev),
                dma_stream=torch.cuda.Stream(device=dev),
                enable_dual_stream_moe=dual_stream,
                tp_group=tp_group,
                tp_rank=tp_rank,
                tp_size=tp_size,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
            )
        return cls(
            device=dev,
            workspace=ws,
            enable_dual_stream_moe=dual_stream,
            tp_group=tp_group,
            tp_rank=tp_rank,
            tp_size=tp_size,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )

    def graph_break(self, reason: str) -> None:
        self.graph_breaks.append(reason)

    def clear_probes(self) -> None:
        self.probes.clear()
        self.probe_tensors.clear()
        self.probe_order.clear()

    def record_probe(self, name: str, tensor: torch.Tensor) -> None:
        if self.probe_hook is not None:
            patched = self.probe_hook(name, tensor)
            if patched is not None:
                tensor = patched
        t = tensor.detach().float()
        self.probes[name] = (float(t.mean().item()), float(t.std().item()))
        if self.capture_probe_tensors:
            self.probe_tensors[name] = tensor.detach().clone().cpu()
            self.probe_order.append(name)
