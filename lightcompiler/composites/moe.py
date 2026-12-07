"""Transparent IR composites for Dense SwiGLU and MoE (Shared + Routed) FFN blocks."""

from __future__ import annotations

from lightcompiler.ir import MacroGraph, SymbolicTensor


def dense_swiglu_block(
    g: MacroGraph,
    f_norm: SymbolicTensor,
    *,
    prefix: str,
    layer: int,
    intermediate_size: int,
    swiglu_limit: float | None = None,
    weight_quant: str = "fp8_e4m3",
    name_prefix: str | None = None,
) -> SymbolicTensor:
    """Expand a Dense SwiGLU FFN into transparent sibling gate/up projections + SwiGLU + down_proj.

    HorizontalGemmFusionPass automatically merges `gate_proj` + `up_proj` into `w13`
    (can be disabled independently for A/B).
    """
    npfx = name_prefix or f"l{layer}_dense"
    has_fp8 = weight_quant == "fp8_e4m3"
    gate = g.linear(
        f_norm,
        f"{prefix}.gate_proj.weight",
        out_dim=intermediate_size,
        role="dense_col",
        weight_quant=weight_quant,
        name=f"{npfx}_gate",
        layer=layer,
        horizontal_group="w13",
        packed_weight_key=f"{prefix}.w13.weight",
        fuse_cat_output=True,
        result_name="gate",
    )
    up = g.linear(
        f_norm,
        f"{prefix}.up_proj.weight",
        out_dim=intermediate_size,
        role="dense_col",
        weight_quant=weight_quant,
        name=f"{npfx}_up",
        layer=layer,
        horizontal_group="w13",
        packed_weight_key=f"{prefix}.w13.weight",
        fuse_cat_output=True,
        result_name="up",
    )
    gu = g.op(
        "concat_last",
        gate,
        up,
        name=f"{npfx}_w13",
        out_shape=("T", 2 * intermediate_size),
        out_dtype="bf16",
        layer=layer,
        result_name="gate_up",
    )
    act = g.silu_and_mul(
        gu,
        swiglu_limit=swiglu_limit,
        next_is_fp8=has_fp8,
        name=f"{npfx}_act",
        layer=layer,
        result_name="swiglu",
    )
    if has_fp8:
        act_fp8, act_sc = g.fp8_dynamic_quant(
            act,
            name=f"{npfx}_act_quant",
            layer=layer,
            result_name="swiglu_fp8",
        )
        return g.op(
            "linear",
            act_fp8,
            act_sc,
            name=f"{npfx}_w2",
            out_shape=("T", g.hidden_size),
            out_dtype="bf16",
            weights=(f"{prefix}.down_proj.weight",),
            role="dense_row",
            weight_quant=weight_quant,
            pre_quantized=True,
            layer=layer,
            result_name="down_proj",
        )
    return g.linear(
        act,
        f"{prefix}.down_proj.weight",
        out_dim=g.hidden_size,
        role="dense_row",
        weight_quant=weight_quant,
        name=f"{npfx}_w2",
        layer=layer,
        result_name="down_proj",
    )


def moe_block(
    g: MacroGraph,
    f_norm: SymbolicTensor,
    *,
    prefix: str,
    layer: int,
    n_experts: int,
    topk: int,
    moe_intermediate_size: int,
    n_shared_experts: int = 1,
    swiglu_limit: float | None = None,
    routed_scaling_factor: float = 2.5,
    has_e_score_bias: bool = True,
    expand_expert_weights: bool = True,
    weight_quant: str = "fp8_e4m3",
    name_prefix: str | None = None,
) -> SymbolicTensor:
    """Expand an MoE FFN into transparent Shared Expert + Router + Routed Experts subgraphs.

    - BranchStreamPass sees the data-independent Shared Expert branch vs Router+Routed
      branch and automatically inserts CUDA-Graph-safe `aux_stream` fork/join.
    - ParallelismPass expands `moe_routed_experts` into EP or TP fine-grained LightOps.
    - FusionPass fuses `fp8_grouped_gemm_masked + moe_masked_combine -> moe_fp8_w2_combine`
      and absorbs `residual_add(routed, shared)` into `shared_out=`.
    """
    npfx = name_prefix or f"l{layer}_moe"
    has_fp8 = weight_quant == "fp8_e4m3"

    # 1. Optional Shared Expert branch (independent of Router + Routed Experts!)
    shared_out: SymbolicTensor | None = None
    if n_shared_experts > 0:
        shared_inter = moe_intermediate_size * n_shared_experts
        sp = f"{prefix}.shared_experts"
        s_gate = g.linear(
            f_norm,
            f"{sp}.gate_proj.weight",
            out_dim=shared_inter,
            role="dense_col",
            weight_quant=weight_quant,
            name=f"{npfx}_shared_gate",
            layer=layer,
            branch="shared",
            horizontal_group="shared_w13",
            packed_weight_key=f"{sp}.w13.weight",
            fuse_cat_output=True,
            result_name="shared_gate",
        )
        s_up = g.linear(
            f_norm,
            f"{sp}.up_proj.weight",
            out_dim=shared_inter,
            role="dense_col",
            weight_quant=weight_quant,
            name=f"{npfx}_shared_up",
            layer=layer,
            branch="shared",
            horizontal_group="shared_w13",
            packed_weight_key=f"{sp}.w13.weight",
            fuse_cat_output=True,
            result_name="shared_up",
        )
        s_gu = g.op(
            "concat_last",
            s_gate,
            s_up,
            name=f"{npfx}_shared_w13",
            out_shape=("T", 2 * shared_inter),
            out_dtype="bf16",
            layer=layer,
            branch="shared",
            result_name="shared_gate_up",
        )
        s_act = g.silu_and_mul(
            s_gu,
            swiglu_limit=swiglu_limit,
            next_is_fp8=has_fp8,
            name=f"{npfx}_shared_act",
            layer=layer,
            branch="shared",
            result_name="shared_swiglu",
        )
        if has_fp8:
            s_fp8, s_sc = g.fp8_dynamic_quant(
                s_act,
                name=f"{npfx}_shared_act_quant",
                layer=layer,
                branch="shared",
                result_name="shared_swiglu_fp8",
            )
            shared_out = g.op(
                "linear",
                s_fp8,
                s_sc,
                name=f"{npfx}_shared_down",
                out_shape=("T", g.hidden_size),
                out_dtype="bf16",
                weights=(f"{sp}.down_proj.weight",),
                role="moe_partial_row",
                weight_quant=weight_quant,
                pre_quantized=True,
                layer=layer,
                branch="shared",
                result_name="shared_output",
            )
        else:
            shared_out = g.linear(
                s_act,
                f"{sp}.down_proj.weight",
                out_dim=g.hidden_size,
                role="moe_partial_row",
                weight_quant=weight_quant,
                name=f"{npfx}_shared_down",
                layer=layer,
                branch="shared",
                result_name="shared_output",
            )

    # 2. Router + Top-K Selection (BF16 gate GEMM + moe_topk_route)
    router_logits = g.linear(
        f_norm,
        f"{prefix}.gate.weight",
        out_dim=n_experts,
        role="replicated",
        weight_quant="bf16",
        name=f"{npfx}_router_gemm",
        layer=layer,
        branch="routed",
        result_name="router_logits",
    )
    bias_w = (f"{prefix}.gate.e_score_correction_bias",) if has_e_score_bias else ()
    topk_weights, topk_indices = g.multi_op(
        "moe_topk_route",
        router_logits,
        name=f"{npfx}_route",
        outputs_spec=(
            (f"{npfx}_topk_weights", ("T", topk), "fp32"),
            (f"{npfx}_topk_indices", ("T", topk), "int32"),
        ),
        weights=bias_w,
        layer=layer,
        branch="routed",
        topk=topk,
        n_experts=n_experts,
        routed_scaling_factor=routed_scaling_factor,
        renormalize=True,
        result_names=("topk_weights", "topk_indices"),
    )

    # 3. Routed Experts (expanded into EP or TP LightOps chain by ParallelismPass)
    expert_weights = (
        (f"{prefix}.experts.0.gate_proj.weight",) if expand_expert_weights else ()
    )
    routed_out = g.op(
        "moe_routed_experts",
        f_norm,
        topk_weights,
        topk_indices,
        name=f"{npfx}_routed",
        out_shape=("T", g.hidden_size),
        out_dtype="bf16",
        weights=expert_weights,
        layer=layer,
        branch="routed",
        weight_prefix=prefix,
        n_experts=n_experts,
        topk=topk,
        moe_intermediate_size=moe_intermediate_size,
        swiglu_limit=swiglu_limit,
        weight_quant=weight_quant,
        role="moe_row" if shared_out is None else "moe_partial_row",
        result_name="routed_output" if shared_out is not None else "experts_output",
    )

    # 4. Combine routed + shared partial sums (then single TP AllReduce via role="moe_row")
    if shared_out is not None:
        return g.residual_add(
            routed_out,
            shared_out,
            name=f"{npfx}_combine_shared",
            layer=layer,
            role="moe_row",
            result_name="experts_output",
        )
    return routed_out
