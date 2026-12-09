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


def bind_state(
    state_mgr: Any,
    op: str,
    ctx: ExecContext | None,
    *,
    layer: int | None = None,
    phase: str = "decode",
    **kwargs: Any,
) -> Any:
    """Delegate state/index binding to `state_mgr.bind(...)` (supports arbitrary non-layered/custom states).

    Falls back cleanly for legacy mock/dict state objects that do not implement `.bind()`.
    """
    bind_fn = getattr(state_mgr, "bind", None)
    if callable(bind_fn):
        return bind_fn(op, ctx, layer=layer, phase=phase, **kwargs)

    # Legacy fallback for plain mock objects without `.bind()`
    if not hasattr(state_mgr, "layer_to_slot"):
        return state_mgr
    meta = getattr(ctx, "batch_meta", None)
    slot = int(state_mgr.layer_to_slot[layer]) if layer is not None else 0
    if op == "causal_conv1d_prefill":
        field = str(kwargs.get("field") or "conv_q_buffer")
        return getattr(state_mgr, field)[slot], meta.kda_cache_indices, meta.cu_seqlens
    if op == "causal_conv1d_update":
        field = str(kwargs.get("field") or "conv_q_buffer")
        if phase == "verify":
            return getattr(state_mgr, field)[slot], meta.kda_cache_indices, None
        return getattr(state_mgr, field)[slot], meta.kda_cache_indices
    if op == "kda_chunk_prefill":
        return state_mgr.ssm_buffer[slot], int(meta.kda_cache_indices[0].item())
    if op == "kda_recurrent_decode":
        return state_mgr.ssm_buffer[slot], meta.kda_cache_indices
    if op == "kda_replayssm_verify":
        return state_mgr.ssm_buffer[slot], meta.kda_cache_indices, meta.accept_lens, None
    if op == "indexer_rope_write_paged_kv":
        return state_mgr.indexer_buffer[slot], meta.slot_mapping, state_mgr.kv_buffer[slot]
    if op == "dsa_indexer_topk":
        t_len = int(kwargs.get("t_len") or meta.positions.shape[0])
        bt, sl = dsa_block_table_and_seqlens(ctx, t_len, phase)
        return state_mgr.indexer_buffer[slot], bt, sl
    if op in ("dsa_sparse_mla_prefill", "dsa_sparse_mla_decode"):
        return state_mgr.kv_buffer[slot]
    if op == "gqa_attention":
        return (
            state_mgr.k_buffer[slot],
            state_mgr.v_buffer[slot],
            meta.slot_mapping,
            meta.block_table,
            meta.seq_lens,
        )
    return state_mgr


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
    """Build causal per-token block_table/seq_lens for prefill/verify or reuse batch meta for decode."""
    meta = ctx.batch_meta
    assert meta is not None
    if phase in ("prefill", "verify"):
        if meta.block_table.shape[0] == t_len:
            bt = meta.block_table
        elif meta.block_table.shape[0] == 1:
            bt = meta.block_table[:1].expand(t_len, -1).contiguous()
        else:
            s_len = max(1, t_len // meta.block_table.shape[0])
            bt = meta.block_table.repeat_interleave(s_len, dim=0).contiguous()
        sl = (meta.positions + 1).to(torch.int32).contiguous()
        return bt, sl
    return meta.block_table, meta.seq_lens


def inv_sqrt(dim: int) -> float:
    return 1.0 / math.sqrt(float(dim))


def prefill_lm_head_input(x: torch.Tensor, ctx: ExecContext | None) -> torch.Tensor:
    """Slice to the last token before final_norm + lm_head in prefill unless full logits are requested."""
    meta = getattr(ctx, "batch_meta", None)
    if meta is not None and getattr(meta, "return_all_logits", False):
        return x
    return x[-1:]


def prepare_final_norm_input(
    x: torch.Tensor,
    ctx: ExecContext | None,
    *,
    is_prefill: bool = False,
    has_mhc: bool = False,
) -> torch.Tensor:
    """Collapse mHC streams and slice prefill input before final_norm unless full hidden states are needed."""
    if ctx is not None and getattr(ctx, "capture_hidden_states", False):
        return x.sum(dim=1) if (has_mhc and x.ndim == 3) else x
    out = prefill_lm_head_input(x, ctx) if is_prefill else x
    if has_mhc and out.ndim == 3:
        out = out.sum(dim=1)
    return out


def finalize_hidden_for_lm_head(
    normed_h: torch.Tensor,
    ctx: ExecContext | None,
    *,
    is_prefill: bool = False,
) -> torch.Tensor:
    """Record post-final_norm hidden states for MTP when requested, then slice prefill input for lm_head."""
    if ctx is not None and getattr(ctx, "capture_hidden_states", False):
        ctx.last_hidden_states = normed_h
        return prefill_lm_head_input(normed_h, ctx) if is_prefill else normed_h
    return normed_h


def causal_conv1d_verify(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    cache_indices: torch.Tensor,
    step_conv_state: torch.Tensor | None = None,
    *,
    apply_silu: bool = True,
    phase: str = "verify",
) -> torch.Tensor:
    """Race-free S-step causal conv1d update for speculative verify, snapshotting per-step conv states."""
    import lightops

    if x.is_cuda and x.dtype == torch.bfloat16:
        try:
            import lightops._lightops_C  # noqa: F401

            fn = getattr(torch.ops._lightops_C, "causal_conv1d_verify", None)
            if fn is not None:
                out = torch.empty_like(x)
                w = weight.squeeze(1).contiguous() if weight.ndim == 3 else weight.contiguous()
                fn(
                    x.contiguous(),
                    conv_state,
                    w,
                    None,
                    cache_indices.to(torch.int32).contiguous(),
                    step_conv_state,
                    out,
                    bool(apply_silu),
                )
                return out
        except Exception:
            pass

    b_sz = int(cache_indices.shape[0])
    s_len = int(x.shape[0]) // max(1, b_sz)
    if s_len == 1 and step_conv_state is None:
        return lightops.ops.causal_conv1d_update(
            x, conv_state, weight, cache_indices, apply_silu=apply_silu, phase=phase
        )
    x_3d = x.view(b_sz, s_len, -1)
    out_3d = torch.empty_like(x_3d)
    idx_long = cache_indices.long()
    for t in range(s_len):
        out_3d[:, t] = lightops.ops.causal_conv1d_update(
            x_3d[:, t].contiguous(),
            conv_state,
            weight,
            cache_indices,
            apply_silu=apply_silu,
            phase=phase,
        )
        if step_conv_state is not None:
            step_conv_state[:, t].copy_(torch.index_select(conv_state, 0, idx_long))
    return out_3d.view_as(x)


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
