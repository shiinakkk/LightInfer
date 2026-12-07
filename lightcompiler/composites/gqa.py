"""Transparent IR composite for standard Llama-style GQA attention blocks.

Demonstrates N + M onboarding: a new GQA model reuses HorizontalGemmFusionPass
(merging q_proj + k_proj + v_proj into qkv_proj), ParallelismPass (TP AllReduce),
SymmOutputPass (symm_buf direct write), and node-by-node reference diff with
zero model-specific code in the compiler or runtime.
"""

from __future__ import annotations

from lightcompiler.ir import MacroGraph, SymbolicTensor


def gqa_block(
    g: MacroGraph,
    h_norm: SymbolicTensor,
    *,
    prefix: str,
    layer: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    weight_quant: str = "bf16",
    state_name: str = "kv_cache",
    interleaved_rope: bool = False,
    name_prefix: str | None = None,
) -> SymbolicTensor:
    """Expand one Llama-style GQA block into transparent Macro-IR primitives."""
    npfx = name_prefix or f"l{layer}_gqa"
    q_dim = num_q_heads * head_dim
    kv_dim = num_kv_heads * head_dim

    # 1. Three sibling projections sharing `h_norm` (auto-fused into qkv_proj by HorizontalGemmFusionPass)
    q_lin = g.linear(
        h_norm,
        f"{prefix}.q_proj.weight",
        out_dim=q_dim,
        role="attn_col",
        weight_quant=weight_quant,
        name=f"{npfx}_q_proj",
        layer=layer,
        horizontal_group="qkv",
        packed_weight_key=f"{prefix}.qkv_proj.weight",
        packed_splits_meta_key=f"{prefix}.qkv_splits",
        result_name="q_lin",
    )
    k_lin = g.linear(
        h_norm,
        f"{prefix}.k_proj.weight",
        out_dim=kv_dim,
        role="attn_col",
        weight_quant=weight_quant,
        name=f"{npfx}_k_proj",
        layer=layer,
        horizontal_group="qkv",
        packed_weight_key=f"{prefix}.qkv_proj.weight",
        packed_splits_meta_key=f"{prefix}.qkv_splits",
        result_name="k_lin",
    )
    v_lin = g.linear(
        h_norm,
        f"{prefix}.v_proj.weight",
        out_dim=kv_dim,
        role="attn_col",
        weight_quant=weight_quant,
        name=f"{npfx}_v_proj",
        layer=layer,
        horizontal_group="qkv",
        packed_weight_key=f"{prefix}.qkv_proj.weight",
        packed_splits_meta_key=f"{prefix}.qkv_splits",
        result_name="v_lin",
    )

    # 2. RoPE + Paged KV Write + Causal GQA Attention
    attn_core = g.op(
        "gqa_attention",
        q_lin,
        k_lin,
        v_lin,
        name=f"{npfx}_attn",
        out_shape=("T", q_dim),
        out_dtype="bf16",
        state_name=state_name,
        layer=layer,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        interleaved_rope=interleaved_rope,
        result_name="gqa_core",
    )

    # 3. Output projection (role="attn_row" -> auto TP AllReduce + SymmOutput)
    return g.linear(
        attn_core,
        f"{prefix}.o_proj.weight",
        out_dim=g.hidden_size,
        role="attn_row",
        weight_quant=weight_quant,
        name=f"{npfx}_o_proj",
        layer=layer,
        result_name="gqa_output",
    )
