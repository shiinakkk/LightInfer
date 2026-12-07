"""Transparent IR composite for DSA (DeepSeek Sparse Attention / Absorbed MLA + Indexer) blocks.

Expands into fine-grained LightOps semantic nodes so FusionPass automatically fuses
`rms_norm + fp8_dynamic_quant -> fused_rms_norm_fp8_quant`, ParallelismPass inserts
`tp_allreduce` on `o_proj (role="attn_row")`, and SymmOutputPass directs `o_proj`
into `ctx.symm_buf`.
"""

from __future__ import annotations

from lightcompiler.ir import MacroGraph, SymbolicTensor


def dsa_block(
    g: MacroGraph,
    h_norm: SymbolicTensor,
    *,
    prefix: str,
    layer: int,
    num_heads: int = 64,
    q_lora_rank: int = 1536,
    kv_lora_rank: int = 512,
    qk_nope_head_dim: int = 256,
    v_head_dim: int = 256,
    index_n_heads: int = 32,
    index_head_dim: int = 128,
    index_topk: int = 2048,
    mla_nope: bool = True,
    weight_quant: str = "fp8_e4m3",
    eps: float = 1e-5,
    state_name: str = "dsa_kv",
    name_prefix: str | None = None,
    detailed: bool = True,
) -> SymbolicTensor:
    """Expand one DSA (MLA + Indexer) attention block into transparent Macro-IR primitives."""
    npfx = name_prefix or f"l{layer}_dsa"
    if not detailed:
        o = g.op(
            "dsa_sparse_mla",
            h_norm,
            name=f"{npfx}_mla",
            out_shape=h_norm.shape,
            out_dtype="bf16",
            state_name=state_name,
            layer=layer,
            index_topk=index_topk,
            kv_lora_rank=kv_lora_rank,
            mla_nope=mla_nope,
            minimal=True,
            result_name="dsa_mla",
        )
        return g.linear(
            o,
            f"{prefix}.o_proj.weight",
            out_dim=g.hidden_size,
            role="attn_row",
            weight_quant=weight_quant,
            name=f"{npfx}_o_proj",
            layer=layer,
            result_name="dsa_output",
        )

    is_fp8 = weight_quant == "fp8_e4m3"

    # 1. Q LoRA + RMSNorm (+ FP8 quant -> auto-fused into fused_rms_norm_fp8_quant) + Q_b
    q_a = g.linear(
        h_norm,
        f"{prefix}.q_a_proj.weight",
        out_dim=q_lora_rank,
        role="replicated",
        weight_quant=weight_quant,
        name=f"{npfx}_q_a_proj",
        layer=layer,
        result_name="q_a",
    )
    q_c = g.rms_norm(
        q_a,
        f"{prefix}.q_a_layernorm.weight",
        eps=eps,
        name=f"{npfx}_q_a_norm",
        layer=layer,
        result_name="q_c",
    )
    if is_fp8:
        q_c_fp8, q_c_sc = g.fp8_dynamic_quant(
            q_c,
            name=f"{npfx}_q_c_quant",
            layer=layer,
            result_name="q_c_fp8",
        )
        q_nope = g.op(
            "linear",
            q_c_fp8,
            q_c_sc,
            name=f"{npfx}_q_b_proj",
            out_shape=("T", num_heads * qk_nope_head_dim),
            out_dtype="bf16",
            weights=(f"{prefix}.q_b_proj.weight",),
            role="attn_col",
            weight_quant=weight_quant,
            pre_quantized=True,
            layer=layer,
            result_name="q_nope",
        )
    else:
        q_nope = g.linear(
            q_c,
            f"{prefix}.q_b_proj.weight",
            out_dim=num_heads * qk_nope_head_dim,
            role="attn_col",
            weight_quant=weight_quant,
            name=f"{npfx}_q_b_proj",
            layer=layer,
            result_name="q_nope",
        )

    # 2. KV latent LoRA + RMSNorm
    kv_a = g.linear(
        h_norm,
        f"{prefix}.kv_a_proj_with_mqa.weight",
        out_dim=kv_lora_rank,
        role="replicated",
        weight_quant=weight_quant,
        name=f"{npfx}_kv_a_proj",
        layer=layer,
        result_name="kv_a",
    )
    kv_c = g.rms_norm(
        kv_a,
        f"{prefix}.kv_a_layernorm.weight",
        eps=eps,
        name=f"{npfx}_kv_a_norm",
        layer=layer,
        result_name="kv_c",
    )

    # 3. DSA Indexer Q/K/weights (all BF16) + LayerNorm + RoPE & Paged KV Write + Top-K
    q_idx = g.linear(
        q_c,
        f"{prefix}.indexer.wq_b.weight",
        out_dim=index_n_heads * index_head_dim,
        role="replicated",
        weight_quant="bf16",
        name=f"{npfx}_idx_wq_b",
        layer=layer,
        result_name="q_idx",
    )
    k_idx_raw = g.linear(
        h_norm,
        f"{prefix}.indexer.wk.weight",
        out_dim=index_head_dim,
        role="replicated",
        weight_quant="bf16",
        name=f"{npfx}_idx_wk",
        layer=layer,
        result_name="k_idx_raw",
    )
    k_idx = g.layer_norm(
        k_idx_raw,
        f"{prefix}.indexer.k_norm.weight",
        f"{prefix}.indexer.k_norm.bias",
        eps=eps,
        name=f"{npfx}_idx_k_norm",
        layer=layer,
        result_name="k_idx",
    )
    idx_w = g.linear(
        h_norm,
        f"{prefix}.indexer.weights_proj.weight",
        out_dim=index_n_heads,
        role="replicated",
        weight_quant="bf16",
        name=f"{npfx}_idx_weights",
        layer=layer,
        result_name="idx_w",
    )

    q_idx_rot = g.op(
        "indexer_rope_write_paged_kv",
        q_idx,
        k_idx,
        kv_c,
        name=f"{npfx}_rope_write_kv",
        out_shape=("T", index_n_heads, index_head_dim),
        out_dtype="bf16",
        state_name=state_name,
        layer=layer,
        index_n_heads=index_n_heads,
        index_head_dim=index_head_dim,
        interleaved=True,
        result_name="q_idx_rot",
    )
    topk_slots = g.op(
        "dsa_indexer_topk",
        q_idx_rot,
        idx_w,
        name=f"{npfx}_indexer_topk",
        out_shape=("T", index_topk),
        out_dtype="int32",
        state_name=state_name,
        layer=layer,
        index_topk=index_topk,
        result_name="topk_slots",
    )

    # 4. Absorbed MLA: Q_nope @ W_uk_t -> Sparse MLA -> O @ W_uv -> O_proj
    q_absorbed = g.op(
        "bf16_head_gemm_nt",
        q_nope,
        name=f"{npfx}_q_absorb",
        out_shape=("T", num_heads, kv_lora_rank),
        out_dtype="bf16",
        weights=(f"{prefix}.kv_b_proj.weight",),
        derived_weight=f"{prefix}.w_uk_t",
        reshape_input_3d=True,
        layer=layer,
        result_name="q_absorbed",
    )
    o_latent = g.op(
        "dsa_sparse_mla",
        q_absorbed,
        topk_slots,
        name=f"{npfx}_sparse_mla",
        out_shape=("T", num_heads, kv_lora_rank),
        out_dtype="bf16",
        state_name=state_name,
        layer=layer,
        qk_dim=qk_nope_head_dim,
        index_topk=index_topk,
        kv_lora_rank=kv_lora_rank,
        mla_nope=mla_nope,
        result_name="o_latent",
    )
    o_heads = g.op(
        "bf16_head_gemm_nt",
        o_latent,
        name=f"{npfx}_o_expand",
        out_shape=("T", num_heads * v_head_dim),
        out_dtype="bf16",
        weights=(f"{prefix}.kv_b_proj.weight",),
        derived_weight=f"{prefix}.w_uv",
        flatten_output=True,
        layer=layer,
        result_name="o_heads",
    )

    # 5. Output projection (role="attn_row" -> auto TP AllReduce + SymmOutput)
    return g.linear(
        o_heads,
        f"{prefix}.o_proj.weight",
        out_dim=g.hidden_size,
        role="attn_row",
        weight_quant=weight_quant,
        name=f"{npfx}_o_proj",
        layer=layer,
        result_name="dsa_output",
    )
