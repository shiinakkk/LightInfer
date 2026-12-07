"""Generic, model-agnostic runtime helpers called by compiled forwards.

Zero model-specific logic lives here: only buffer views, tensor layout helpers,
CUDA-Graph-safe stream fork/join, and state slot lookups shared across all models.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from lightinfer.runtime.context import ExecContext


def symmetric_output_view(
    ctx: ExecContext | None, rows: int, cols: int, dtype: torch.dtype
) -> torch.Tensor | None:
    """Use the TP buffer as a kernel's output so all-reduce can skip a copy."""
    buf = getattr(ctx, "symm_buf", None)
    if buf is not None and buf.dtype == dtype and rows * cols <= buf.numel():
        return buf.view(-1)[: rows * cols].view(rows, cols)
    return None


def split_last(tensor: torch.Tensor, splits: tuple[int, ...] | list[int]) -> tuple[torch.Tensor, ...]:
    """Split a horizontally fused GEMM output along the last dim into contiguous views."""
    return tuple(t.contiguous() for t in tensor.split(splits, dim=-1))


def concat_last(*tensors: torch.Tensor) -> torch.Tensor:
    """Concatenate sibling GEMM outputs along the last dim (used when horizontal fusion is disabled)."""
    return torch.cat(tensors, dim=-1).contiguous()


def state_slot(state_mgr: Any, *, layer: int) -> int:
    """Look up the dense buffer index for a logical layer inside any StateManager."""
    return int(state_mgr.layer_to_slot[layer])


def enter_aux_stream(
    ctx: ExecContext | None,
    tensors: tuple[torch.Tensor, ...],
    phase: str,
) -> tuple[Any, Any] | None:
    """CUDA-Graph-safe fork onto ctx.aux_stream (straight-line friendly for loop folding)."""
    if (
        phase == "prefill"
        or ctx is None
        or not getattr(ctx, "enable_dual_stream_moe", True)
        or not tensors
        or not tensors[0].is_cuda
    ):
        return None
    aux = getattr(ctx, "aux_stream", None)
    if aux is None:
        return None
    main = torch.cuda.current_stream(tensors[0].device)
    aux.wait_stream(main)
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.is_cuda:
            t.record_stream(aux)
    torch.cuda.set_stream(aux)
    return main, aux


def exit_aux_stream(token: tuple[Any, Any] | None) -> None:
    """Restore main CUDA stream after launching an auxiliary branch."""
    if token is not None:
        main, _ = token
        torch.cuda.set_stream(main)


def join_aux_stream(token: tuple[Any, Any] | None, tensor: torch.Tensor) -> None:
    """Synchronize main CUDA stream with ctx.aux_stream before consuming `tensor`."""
    if token is not None:
        main, aux = token
        main.wait_stream(aux)
        if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
            tensor.record_stream(main)


def dsa_block_table_and_seqlens(
    ctx: ExecContext, t_len: int, phase: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build causal per-token block_table/seq_lens for prefill or reuse batch meta for decode."""
    meta = ctx.batch_meta
    assert meta is not None
    if phase == "prefill":
        bt = meta.block_table[:1].expand(t_len, -1).contiguous()
        sl = (meta.positions + 1).to(torch.int32).contiguous()
        return bt, sl
    return meta.block_table, meta.seq_lens


def inv_sqrt(dim: int) -> float:
    return 1.0 / math.sqrt(float(dim))


def moe_masked_m_max(num_tokens: int) -> int:
    return max(16, ((num_tokens + 15) // 16) * 16)


def moe_expected_m(num_tokens: int, topk: int, num_experts: int) -> int:
    if num_tokens == 1:
        return 1
    return max(1, (num_tokens * topk + num_experts - 1) // num_experts)


def select_moe_scale(
    raw_scale: torch.Tensor,
    packed_scale: torch.Tensor | None,
    *,
    num_tokens: int,
    topk: int,
    num_experts: int,
) -> torch.Tensor:
    """Select raw FP32 scales for very small expected_m or UE8M0 packed scales when available."""
    if packed_scale is None or moe_expected_m(num_tokens, topk, num_experts) <= 2:
        return raw_scale
    return packed_scale
