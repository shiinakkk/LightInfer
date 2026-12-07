"""Transparent IR composite for KDA (Kimi Delta Attention) blocks.

Expands into fine-grained LightOps semantic nodes (6 same-input projections,
3 phase-polymorphic causal_conv1d, f_b_proj, phase-polymorphic kda_core,
g_b_proj, rms_norm_gated, o_proj) so compiler passes (HorizontalGemmFusion,
SymmOutput, PhaseLowering, FusionPass) see through every operation.
"""

from __future__ import annotations

from lightcompiler.ir import MacroGraph, SymbolicTensor


def kda_block(
    g: MacroGraph,
    h_norm: SymbolicTensor,
    *,
    prefix: str,
    layer: int,
    num_heads: int = 64,
    head_dim: int = 128,
    short_conv_k: int = 4,
    weight_quant: str = "bf16",
    eps: float = 1e-5,
    state_name: str = "kda_state",
    name_prefix: str | None = None,
    detailed: bool = True,
) -> SymbolicTensor:
    """Expand one KDA attention block into transparent Macro-IR primitives."""
    npfx = name_prefix or f"l{layer}_kda"
    if not detailed:
        # Minimal placeholder layout for lightweight YAML specs that only declare o_proj
        o = g.op(
            "kda_core",
            h_norm,
            name=f"{npfx}_core",
            out_shape=h_norm.shape,
            out_dtype="bf16",
            state_name=state_name,
            layer=layer,
            short_conv_k=short_conv_k,
            head_dim=head_dim,
            minimal=True,
            result_name="kda_core",
        )
        return g.linear(
            o,
            f"{prefix}.o_proj.weight",
            out_dim=g.hidden_size,
            role="attn_row",
            weight_quant=weight_quant,
            name=f"{npfx}_o_proj",
            layer=layer,
            result_name="kda_output",
        )

    kda_dim = num_heads * head_dim

    # 1. Six sibling projections sharing `h_norm` (automatically fused into qkvfgb by HorizontalGemmFusionPass)
    q_lin = g.linear(
        h_norm,
        f"{prefix}.q_proj.weight",
        out_dim=kda_dim,
        role="attn_col",
        weight_quant=weight_quant,
        name=f"{npfx}_q_proj",
        layer=layer,
        horizontal_group="qkvfgb",
        packed_weight_key=f"{prefix}.qkvfgb_proj.weight",
        packed_splits_meta_key=f"{prefix}.qkvfgb_splits",
        result_name="q_lin",
    )
    k_lin = g.linear(
        h_norm,
        f"{prefix}.k_proj.weight",
        out_dim=kda_dim,
        role="attn_col",
        weight_quant=weight_quant,
        name=f"{npfx}_k_proj",
        layer=layer,
        horizontal_group="qkvfgb",
        packed_weight_key=f"{prefix}.qkvfgb_proj.weight",
        packed_splits_meta_key=f"{prefix}.qkvfgb_splits",
        result_name="k_lin",
    )
    v_lin = g.linear(
        h_norm,
        f"{prefix}.v_proj.weight",
        out_dim=kda_dim,
        role="attn_col",
        weight_quant=weight_quant,
        name=f"{npfx}_v_proj",
        layer=layer,
        horizontal_group="qkvfgb",
        packed_weight_key=f"{prefix}.qkvfgb_proj.weight",
        packed_splits_meta_key=f"{prefix}.qkvfgb_splits",
        result_name="v_lin",
    )
    fa = g.linear(
        h_norm,
        f"{prefix}.f_a_proj.weight",
        out_dim=head_dim,
        role="replicated",
        weight_quant=weight_quant,
        name=f"{npfx}_f_a_proj",
        layer=layer,
        horizontal_group="qkvfgb",
        packed_weight_key=f"{prefix}.qkvfgb_proj.weight",
        packed_splits_meta_key=f"{prefix}.qkvfgb_splits",
        result_name="fa",
    )
    ga = g.linear(
        h_norm,
        f"{prefix}.g_a_proj.weight",
        out_dim=head_dim,
        role="replicated",
        weight_quant=weight_quant,
        name=f"{npfx}_g_a_proj",
        layer=layer,
        horizontal_group="qkvfgb",
        packed_weight_key=f"{prefix}.qkvfgb_proj.weight",
        packed_splits_meta_key=f"{prefix}.qkvfgb_splits",
        result_name="ga",
    )
    b_gate = g.linear(
        h_norm,
        f"{prefix}.b_proj.weight",
        out_dim=num_heads,
        role="attn_col",
        weight_quant=weight_quant,
        name=f"{npfx}_b_proj",
        layer=layer,
        horizontal_group="qkvfgb",
        packed_weight_key=f"{prefix}.qkvfgb_proj.weight",
        packed_splits_meta_key=f"{prefix}.qkvfgb_splits",
        result_name="b_gate",
    )

    # 2. Three stateful causal_conv1d ops (phase-polymorphic via LightOps ISA registry)
    q_c = g.op(
        "causal_conv1d",
        q_lin,
        name=f"{npfx}_q_conv1d",
        out_shape=q_lin.shape,
        out_dtype="bf16",
        weights=(f"{prefix}.q_conv1d.weight",),
        state_name=state_name,
        state_field="conv_q_buffer",
        layer=layer,
        apply_silu=True,
        short_conv_k=short_conv_k,
        result_name="q_conv",
    )
    k_c = g.op(
        "causal_conv1d",
        k_lin,
        name=f"{npfx}_k_conv1d",
        out_shape=k_lin.shape,
        out_dtype="bf16",
        weights=(f"{prefix}.k_conv1d.weight",),
        state_name=state_name,
        state_field="conv_k_buffer",
        layer=layer,
        apply_silu=True,
        short_conv_k=short_conv_k,
        result_name="k_conv",
    )
    v_c = g.op(
        "causal_conv1d",
        v_lin,
        name=f"{npfx}_v_conv1d",
        out_shape=v_lin.shape,
        out_dtype="bf16",
        weights=(f"{prefix}.v_conv1d.weight",),
        state_name=state_name,
        state_field="conv_v_buffer",
        layer=layer,
        apply_silu=True,
        short_conv_k=short_conv_k,
        result_name="v_conv",
    )

    # 3. Low-rank forget gate projection
    a = g.linear(
        fa,
        f"{prefix}.f_b_proj.weight",
        out_dim=kda_dim,
        role="attn_col",
        weight_quant=weight_quant,
        name=f"{npfx}_f_b_proj",
        layer=layer,
        result_name="forget_gate",
    )

    # 4. Stateful KDA recurrence / chunkwise / replayssm core (phase-polymorphic)
    o = g.op(
        "kda_core",
        q_c,
        k_c,
        v_c,
        a,
        b_gate,
        name=f"{npfx}_core",
        out_shape=("T", num_heads, head_dim),
        out_dtype="bf16",
        weights=(f"{prefix}.A_log", f"{prefix}.dt_bias"),
        state_name=state_name,
        state_field="ssm_buffer",
        layer=layer,
        head_dim=head_dim,
        short_conv_k=short_conv_k,
        result_name="kda_core",
    )

    # 5. Low-rank output gate + fused rms_norm_gated
    g_raw = g.linear(
        ga,
        f"{prefix}.g_b_proj.weight",
        out_dim=kda_dim,
        role="attn_col",
        weight_quant=weight_quant,
        name=f"{npfx}_g_b_proj",
        layer=layer,
        result_name="out_gate",
    )
    o_gated = g.op(
        "rms_norm_gated",
        o,
        g_raw,
        name=f"{npfx}_o_norm_gated",
        out_shape=("T", kda_dim),
        out_dtype="bf16",
        weights=(f"{prefix}.o_norm.weight",),
        layer=layer,
        eps=eps,
        head_dim=head_dim,
        result_name="kda_gated",
    )

    # 6. Output projection (role="attn_row" triggers TP AllReduce + SymmOutput automatically)
    return g.linear(
        o_gated,
        f"{prefix}.o_proj.weight",
        out_dim=g.hidden_size,
        role="attn_row",
        weight_quant=weight_quant,
        name=f"{npfx}_o_proj",
        layer=layer,
        result_name="kda_output",
    )
