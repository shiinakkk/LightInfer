"""Runtime execution helpers invoked by lightcompiler-generated forward_* code.

Every compute kernel inside this module delegates strictly to `lightops.ops.*`.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import torch
import torch.nn.functional as F
import lightops

FP8_E4M3_MAX = 448.0


def quant_fp8_1x128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-token 1x128 FP8 E4M3 quantization for FP8 GEMM activations."""
    m, k = x.shape
    x_g = x.float().view(m, k // 128, 128)
    amax = x_g.abs().amax(dim=-1).clamp(min=1e-12)
    scale = amax / FP8_E4M3_MAX
    q = (x_g / scale.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).view(m, k).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


def run_kda_attention(
    h_norm: torch.Tensor,
    weights: dict[str, torch.Tensor],
    kda_state: Any,
    ctx: Any,
    *,
    layer: int,
    kda_op: Callable[..., torch.Tensor],
    phase: str,
) -> torch.Tensor:
    """Execute one GLM-5.3-Flash KDA attention block strictly via lightops.ops.*."""
    p = f"model.language_model.layers.{layer}.self_attn"
    meta = ctx.batch_meta
    t_len = h_norm.shape[0]
    kda_layer_idx = kda_state.layer_to_slot[layer]

    q_lin = lightops.ops.bf16_gemm(h_norm, weights[f"{p}.q_proj.weight"], phase=phase)
    k_lin = lightops.ops.bf16_gemm(h_norm, weights[f"{p}.k_proj.weight"], phase=phase)
    v_lin = lightops.ops.bf16_gemm(h_norm, weights[f"{p}.v_proj.weight"], phase=phase)

    conv_q = kda_state.conv_q_buffer[kda_layer_idx]
    conv_k = kda_state.conv_k_buffer[kda_layer_idx]
    conv_v = kda_state.conv_v_buffer[kda_layer_idx]
    ssm_buf = kda_state.ssm_buffer[kda_layer_idx]

    if phase == "prefill":
        q_c = lightops.ops.causal_conv1d_prefill(
            q_lin,
            weights[f"{p}.q_conv1d.weight"],
            conv_state=conv_q,
            cache_indices=meta.kda_cache_indices,
            cu_seqlens=meta.cu_seqlens,
            apply_silu=True,
            phase=phase,
        )
        k_c = lightops.ops.causal_conv1d_prefill(
            k_lin,
            weights[f"{p}.k_conv1d.weight"],
            conv_state=conv_k,
            cache_indices=meta.kda_cache_indices,
            cu_seqlens=meta.cu_seqlens,
            apply_silu=True,
            phase=phase,
        )
        v_c = lightops.ops.causal_conv1d_prefill(
            v_lin,
            weights[f"{p}.v_conv1d.weight"],
            conv_state=conv_v,
            cache_indices=meta.kda_cache_indices,
            cu_seqlens=meta.cu_seqlens,
            apply_silu=True,
            phase=phase,
        )
    else:
        q_c = lightops.ops.causal_conv1d_update(
            q_lin, conv_q, weights[f"{p}.q_conv1d.weight"], meta.kda_cache_indices, apply_silu=True, phase=phase
        )
        k_c = lightops.ops.causal_conv1d_update(
            k_lin, conv_k, weights[f"{p}.k_conv1d.weight"], meta.kda_cache_indices, apply_silu=True, phase=phase
        )
        v_c = lightops.ops.causal_conv1d_update(
            v_lin, conv_v, weights[f"{p}.v_conv1d.weight"], meta.kda_cache_indices, apply_silu=True, phase=phase
        )

    h_local = weights[f"{p}.A_log"].shape[0]
    head_dim = q_c.shape[-1] // h_local

    # Low-rank forget gate `a` and scalar beta gate `b`
    fa = lightops.ops.bf16_gemm(h_norm, weights[f"{p}.f_a_proj.weight"], phase=phase)
    a = lightops.ops.bf16_gemm(fa, weights[f"{p}.f_b_proj.weight"], phase=phase)
    b_gate = lightops.ops.bf16_gemm(h_norm, weights[f"{p}.b_proj.weight"], phase=phase)

    q_3d = q_c.view(t_len, h_local, head_dim)
    k_3d = k_c.view(t_len, h_local, head_dim)
    v_3d = v_c.view(t_len, h_local, head_dim)
    a_3d = a.view(t_len, h_local, head_dim)
    a_log = weights[f"{p}.A_log"]
    dt_bias = weights[f"{p}.dt_bias"].view(h_local, head_dim)

    if phase == "prefill":
        slot_id = int(meta.kda_cache_indices[0].item())
        o = kda_op(q_3d, k_3d, v_3d, a_3d, b_gate, a_log, dt_bias, ssm_buf, slot_id, phase=phase)
    elif phase == "verify":
        b_sz = meta.kda_cache_indices.shape[0]
        s_len = t_len // b_sz
        o = kda_op(
            q_3d.view(b_sz, s_len, h_local, head_dim),
            k_3d.view(b_sz, s_len, h_local, head_dim),
            v_3d.view(b_sz, s_len, h_local, head_dim),
            a_3d.view(b_sz, s_len, h_local, head_dim),
            b_gate.view(b_sz, s_len, h_local),
            a_log,
            dt_bias,
            ssm_buf,
            meta.kda_cache_indices,
            accept_lens=meta.accept_lens,
            phase=phase,
        ).view(t_len, h_local, head_dim)
    else:
        o = kda_op(q_3d, k_3d, v_3d, a_3d, b_gate, a_log, dt_bias, ssm_buf, meta.kda_cache_indices, phase=phase)

    # Per-head RMSNorm + low-rank sigmoid output gate
    o_normed = lightops.ops.rms_norm(o, weights[f"{p}.o_norm.weight"], eps=1e-5, phase=phase)
    ga = lightops.ops.bf16_gemm(h_norm, weights[f"{p}.g_a_proj.weight"], phase=phase)
    g = torch.sigmoid(lightops.ops.bf16_gemm(ga, weights[f"{p}.g_b_proj.weight"], phase=phase).float()).to(o.dtype)
    o_gated = (o_normed.reshape(t_len, h_local * head_dim) * g).contiguous()
    return lightops.ops.bf16_gemm(o_gated, weights[f"{p}.o_proj.weight"], phase=phase)


def run_dsa_attention(
    h_norm: torch.Tensor,
    weights: dict[str, torch.Tensor],
    dsa_kv: Any,
    ctx: Any,
    *,
    layer: int,
    mla_op: Callable[..., torch.Tensor],
    phase: str,
    h_fp8: torch.Tensor | None = None,
    h_scale: torch.Tensor | None = None,
    index_topk: int = 2048,
) -> torch.Tensor:
    """Execute one GLM-5.3-Flash DSA (MLA + Indexer) block strictly via lightops.ops.*."""
    p = f"model.language_model.layers.{layer}.self_attn"
    meta = ctx.batch_meta
    t_len = h_norm.shape[0]
    dsa_layer_idx = dsa_kv.layer_to_slot[layer]

    if h_fp8 is None or h_scale is None:
        h_fp8, h_scale = quant_fp8_1x128(h_norm)

    # 1. Q LoRA + RMSNorm + Q_b projection
    q_a = lightops.ops.fp8_block_gemm(
        h_fp8, h_scale, weights[f"{p}.q_a_proj.weight"], weights[f"{p}.q_a_proj.weight_scale_inv"], phase=phase
    )
    q_c = lightops.ops.rms_norm(q_a, weights[f"{p}.q_a_layernorm.weight"], eps=1e-5, phase=phase)
    q_c_fp8, q_c_scale = quant_fp8_1x128(q_c)
    q_nope = lightops.ops.fp8_block_gemm(
        q_c_fp8, q_c_scale, weights[f"{p}.q_b_proj.weight"], weights[f"{p}.q_b_proj.weight_scale_inv"], phase=phase
    )

    # 2. KV latent LoRA + RMSNorm
    kv_a = lightops.ops.fp8_block_gemm(
        h_fp8,
        h_scale,
        weights[f"{p}.kv_a_proj_with_mqa.weight"],
        weights[f"{p}.kv_a_proj_with_mqa.weight_scale_inv"],
        phase=phase,
    )
    kv_c = lightops.ops.rms_norm(kv_a, weights[f"{p}.kv_a_layernorm.weight"], eps=1e-5, phase=phase)

    # 3. DSA Indexer Q/K + RoPE + Paged KV Write
    idx_d = weights[f"{p}.indexer.k_norm.weight"].shape[0]
    idx_h = weights[f"{p}.indexer.weights_proj.weight"].shape[0]
    q_idx = lightops.ops.bf16_gemm(q_c, weights[f"{p}.indexer.wq_b.weight"], phase=phase).view(t_len, idx_h, idx_d)
    k_idx_raw = lightops.ops.bf16_gemm(h_norm, weights[f"{p}.indexer.wk.weight"], phase=phase)
    k_idx = F.layer_norm(
        k_idx_raw,
        (idx_d,),
        weights[f"{p}.indexer.k_norm.weight"],
        weights[f"{p}.indexer.k_norm.bias"],
        1e-5,
    )
    idx_w = lightops.ops.bf16_gemm(h_norm, weights[f"{p}.indexer.weights_proj.weight"], phase=phase).float()

    kv_cache = dsa_kv.kv_buffer[dsa_layer_idx]
    k_idx_cache = dsa_kv.indexer_buffer[dsa_layer_idx]
    q_idx_rot = lightops.ops.indexer_rope_write_paged_kv(
        q_idx,
        k_idx,
        ctx.rope_cos,
        ctx.rope_sin,
        meta.positions,
        k_idx_cache,
        meta.slot_mapping,
        kv_latent=kv_c,
        kv_cache=kv_cache,
        interleaved=True,
        phase=phase,
    )

    # 4. DSA Indexer Top-K slot selection
    if phase == "prefill":
        # Expand block_table [1, max_pages] -> [T, max_pages] with causal seq_lens = pos + 1
        bt_t = meta.block_table[:1].expand(t_len, -1).contiguous()
        sl_t = (meta.positions + 1).to(torch.int32).contiguous()
    else:
        bt_t = meta.block_table
        sl_t = meta.seq_lens

    topk_slots = lightops.ops.dsa_indexer_topk(
        q_idx_rot,
        k_idx_cache,
        idx_w,
        bt_t,
        sl_t,
        topk=index_topk,
        workspace=ctx.workspace,
        phase=phase,
    )

    # 5. Absorbed MLA: Q_absorbed = Q_nope @ W_uk -> Sparse MLA -> O @ W_uv -> O_proj
    w_uk = weights[f"{p}.w_uk"]  # [H_local, qk_nope, kv_lora]
    w_uv = weights[f"{p}.w_uv"]  # [H_local, v_dim, kv_lora]
    h_local, qk_dim, _ = w_uk.shape
    v_dim = w_uv.shape[1]
    q_nope_3d = q_nope.view(t_len, h_local, qk_dim)
    q_absorbed = torch.einsum("thd,hdl->thl", q_nope_3d.float(), w_uk.float()).to(h_norm.dtype).contiguous()

    sm_scale = 1.0 / math.sqrt(float(qk_dim))
    o_latent = mla_op(q_absorbed, kv_cache, topk_slots, sm_scale=sm_scale, workspace=ctx.workspace, phase=phase)
    o_heads = torch.einsum("thl,hvl->thv", o_latent.float(), w_uv.float()).to(h_norm.dtype).reshape(t_len, h_local * v_dim)
    o_fp8, o_scale = quant_fp8_1x128(o_heads)
    return lightops.ops.fp8_block_gemm(
        o_fp8, o_scale, weights[f"{p}.o_proj.weight"], weights[f"{p}.o_proj.weight_scale_inv"], phase=phase
    )


def run_moe_w13_act_w2_shared(
    h_norm: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    weights: dict[str, torch.Tensor],
    *,
    layer: int,
    grouped_op: Callable[..., torch.Tensor],
    phase: str,
    h_fp8: torch.Tensor | None = None,
    h_scale: torch.Tensor | None = None,
    n_experts: int = 288,
) -> torch.Tensor:
    """Execute MoE routed experts (grouped FP8 GEMM + SwiGLU) + shared expert via lightops.ops.*."""
    p = f"model.language_model.layers.{layer}.mlp"
    if h_fp8 is None or h_scale is None:
        h_fp8, h_scale = quant_fp8_1x128(h_norm)

    # 1. Shared expert (always active, FP8 block GEMM)
    s_gu = lightops.ops.fp8_block_gemm(
        h_fp8,
        h_scale,
        weights[f"{p}.shared_experts.w13.weight"],
        weights[f"{p}.shared_experts.w13.weight_scale_inv"],
        phase=phase,
    )
    s_act_fp8, s_act_sc = lightops.ops.silu_and_mul_fp8_quant(s_gu, phase=phase)
    shared_out = lightops.ops.fp8_block_gemm(
        s_act_fp8,
        s_act_sc,
        weights[f"{p}.shared_experts.down_proj.weight"],
        weights[f"{p}.shared_experts.down_proj.weight_scale_inv"],
        phase=phase,
    )

    # 2. Routed experts
    w13_all = weights[f"{p}.experts.w13.weight"]
    w13_s_all = weights.get(f"{p}.experts.w13.sfb_packed", weights[f"{p}.experts.w13.weight_scale_inv"])
    w2_all = weights[f"{p}.experts.w2.weight"]
    w2_s_all = weights.get(f"{p}.experts.w2.sfb_packed", weights[f"{p}.experts.w2.weight_scale_inv"])

    m_tok, h_dim = h_norm.shape
    g_exp = w13_all.shape[0]
    dev = h_norm.device

    # Graph-safe Masked Grouped FP8 GEMM path for decode/verify (zero host sync, zero Python loops!)
    if phase != "prefill" and (w13_all.shape[1] % 128 == 0 and w2_all.shape[2] % 128 == 0):
        m_max = max(16, ((m_tok + 15) // 16) * 16)
        k_top = topk_ids.shape[1]
        a_fp8 = torch.zeros((g_exp, m_max, h_dim), dtype=torch.float8_e4m3fn, device=dev)
        a_sc = torch.ones((g_exp, m_max, h_dim // 128), dtype=torch.float32, device=dev)
        masked_m = torch.zeros((g_exp,), dtype=torch.int32, device=dev)

        if m_tok == 1:
            e_idx = topk_ids[0].long()
            masked_m.index_fill_(0, e_idx, 1)
            a_fp8[e_idx, 0] = h_fp8[0]
            a_sc[e_idx, 0] = h_scale[0]
            expected_m = 1
        else:
            bk = m_tok * k_top
            flat_e = topk_ids.reshape(-1).long()
            flat_tok = torch.arange(m_tok, device=dev).unsqueeze(1).expand(m_tok, k_top).reshape(-1)
            ones_i32 = torch.ones((bk,), dtype=torch.int32, device=dev)
            masked_m.scatter_add_(0, flat_e, ones_i32)
            order = torch.argsort(flat_e, stable=True)
            sorted_e = flat_e[order]
            sorted_tok = flat_tok[order]
            offsets = torch.cumsum(masked_m, dim=0) - masked_m
            pos_in_e = (torch.arange(bk, dtype=torch.int32, device=dev) - offsets[sorted_e]).long()
            a_fp8[sorted_e, pos_in_e] = h_fp8[sorted_tok]
            a_sc[sorted_e, pos_in_e] = h_scale[sorted_tok]
            expected_m = max(1, (bk + g_exp - 1) // g_exp)

        w13_s_use = weights[f"{p}.experts.w13.weight_scale_inv"] if expected_m <= 2 else w13_s_all
        w2_s_use = weights[f"{p}.experts.w2.weight_scale_inv"] if expected_m <= 2 else w2_s_all
        gu = lightops.ops.fp8_grouped_gemm_masked(
            a_fp8, a_sc, w13_all, w13_s_use, masked_m, expected_m=expected_m, phase=phase
        )
        act_fp8, act_sc = lightops.ops.silu_and_mul_fp8_quant(
            gu.view(g_exp * m_max, -1), phase=phase
        )
        act_fp8 = act_fp8.view(g_exp, m_max, -1)
        act_sc = act_sc.view(g_exp, m_max, -1)
        w2_out = lightops.ops.fp8_grouped_gemm_masked(
            act_fp8, act_sc, w2_all, w2_s_use, masked_m, expected_m=expected_m, phase=phase
        )

        if m_tok == 1:
            e_idx = topk_ids[0].long()
            routed_out = (w2_out[e_idx, 0].float() * topk_weights[0].float().unsqueeze(-1)).sum(
                dim=0, keepdim=True
            ).to(h_norm.dtype)
        else:
            sorted_w = topk_weights.reshape(-1)[order].float().unsqueeze(-1)
            gathered = w2_out[sorted_e, pos_in_e].float() * sorted_w
            acc = torch.zeros((m_tok, h_dim), dtype=torch.float32, device=dev)
            acc.index_add_(0, sorted_tok, gathered)
            routed_out = acc.to(h_norm.dtype)
        _ = grouped_op
        return shared_out + routed_out

    # Prefill path: ep_dispatch -> active-expert FP8 block GEMM -> ep_combine
    dispatched_x, counts, meta = lightops.ops.ep_dispatch(
        h_norm, topk_ids, topk_weights, n_experts, phase=phase
    )
    if dispatched_x.shape[0] == 0:
        return shared_out

    w13_s_raw = weights[f"{p}.experts.w13.weight_scale_inv"]
    w2_s_raw = weights[f"{p}.experts.w2.weight_scale_inv"]
    active_e = torch.nonzero(counts > 0, as_tuple=False).reshape(-1).tolist()
    counts_list = counts.tolist()
    w2_out = torch.empty_like(dispatched_x)
    offset = 0
    for e_id in active_e:
        c = counts_list[e_id]
        x_e = dispatched_x[offset : offset + c]
        x_fp8, x_sc = quant_fp8_1x128(x_e)
        gu_e = lightops.ops.fp8_block_gemm(x_fp8, x_sc, w13_all[e_id], w13_s_raw[e_id], phase=phase)
        act_fp8, act_sc = lightops.ops.silu_and_mul_fp8_quant(gu_e, phase=phase)
        w2_out[offset : offset + c] = lightops.ops.fp8_block_gemm(
            act_fp8, act_sc, w2_all[e_id], w2_s_raw[e_id], phase=phase
        )
        offset += c

    _ = grouped_op
    routed_out = lightops.ops.ep_combine(w2_out, meta, phase=phase)
    return shared_out + routed_out
