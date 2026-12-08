"""ParallelismPass: Decouples TP / EP / DEP communication & weight sharding from ModelSpec.

ModelSpecs describe only pure mathematical roles (e.g., `role="attn_row"`, `role="moe_row"`).
This pass dynamically derives per-weight sharding, expands `moe_routed_experts` into concrete
phase-appropriate LightOps chains, and inserts TP/EP collectives strictly from `ParallelConfig`
and node roles (zero model-name hardcoding).
"""

from __future__ import annotations

from lightcompiler.config import CompileConfig
from lightcompiler.ir import IRNode, MacroGraph, SymbolicTensor
from lightcompiler.passes.manager import register_rule


def resolve_weight_shard(role: str, cfg: CompileConfig) -> str:
    """Derive concrete sharding policy ('col' | 'row' | 'expert' | 'replicated') from ParallelConfig."""
    tp = cfg.parallel.tp_size
    ep = cfg.parallel.ep_size

    if role in ("attn_col", "dense_col"):
        return "col" if tp > 1 else "replicated"
    if role in ("attn_row", "dense_row", "moe_partial_row"):
        return "row" if tp > 1 else "replicated"
    if role in ("moe_expert_col", "moe_expert_row"):
        if ep > 1:
            return "expert"
        if tp > 1:
            return "col" if role == "moe_expert_col" else "row"
        return "replicated"
    return "replicated"


def _expand_moe_routed(
    out_graph: MacroGraph,
    node: IRNode,
    *,
    cfg: CompileConfig,
    phase: str,
    origin: dict[str, object],
) -> SymbolicTensor:
    """Expand `moe_routed_experts` into explicit EP or TP fine-grained LightOps nodes."""
    tp = cfg.parallel.tp_size
    ep = cfg.parallel.ep_size
    f_norm, topk_weights, topk_indices = node.inputs
    out_t = node.outputs[0]
    layer = int(node.attrs.get("layer", 0))
    n_experts = int(node.attrs.get("n_experts", cfg.model.n_routed_experts))
    moe_inter = int(node.attrs.get("moe_intermediate_size", cfg.model.moe_intermediate_size))
    swiglu_limit = node.attrs.get("swiglu_limit")
    wpfx = str(node.attrs.get("weight_prefix", f"model.language_model.layers.{layer}.mlp"))
    branch = node.attrs.get("branch", "routed")
    pfx = node.name
    base_attrs = {**origin, "layer": layer, "branch": branch}
    w13_key = f"{wpfx}.experts.w13.weight"
    w2_key = f"{wpfx}.experts.w2.weight"

    # Case 1: EP > 1 (5-op EP chain; decode auto-matches mega_fp8_moe_ep in FusionPass)
    if ep > 1:
        grouped_op = "fp8_grouped_gemm_contiguous" if phase == "prefill" else "fp8_grouped_gemm_masked"
        disp_t = SymbolicTensor(f"{pfx}_dispatched", f_norm.shape, "fp8_e4m3")
        out_graph.add_node(
            IRNode(
                name=f"{pfx}_ep_dispatch",
                semantic_op="ep_dispatch",
                inputs=(f_norm, topk_indices, topk_weights),
                outputs=(disp_t,),
                attrs={**base_attrs, "ep_size": ep, "n_experts": n_experts, "result_name": "dispatched"},
                target_lightop="ep_dispatch",
            )
        )
        w13_t = SymbolicTensor(f"{pfx}_w13_out", ("T_e", 2 * moe_inter), "bf16")
        out_graph.add_node(
            IRNode(
                name=f"{pfx}_w13",
                semantic_op="fp8_grouped_gemm",
                inputs=(disp_t,),
                outputs=(w13_t,),
                weights=(w13_key,),
                attrs={**base_attrs, "weight_quant": "fp8_e4m3", "n_experts": n_experts, "result_name": "experts_gate_up"},
                target_lightop=grouped_op,
            )
        )
        act_t = SymbolicTensor(f"{pfx}_act_fp8", ("T_e", moe_inter), "fp8_e4m3")
        out_graph.add_node(
            IRNode(
                name=f"{pfx}_act_quant",
                semantic_op="silu_and_mul_fp8_quant",
                inputs=(w13_t,),
                outputs=(act_t,),
                attrs={**base_attrs, "swiglu_limit": swiglu_limit, "result_name": "experts_swiglu"},
                target_lightop="silu_and_mul_fp8_quant",
            )
        )
        w2_t = SymbolicTensor(f"{pfx}_w2_out", out_t.shape, out_t.dtype)
        out_graph.add_node(
            IRNode(
                name=f"{pfx}_w2",
                semantic_op="fp8_grouped_gemm",
                inputs=(act_t,),
                outputs=(w2_t,),
                weights=(w2_key,),
                attrs={**base_attrs, "weight_quant": "fp8_e4m3", "n_experts": n_experts, "result_name": "routed_w2"},
                target_lightop=grouped_op,
            )
        )
        out_graph.add_node(
            IRNode(
                name=f"{pfx}_ep_combine",
                semantic_op="ep_combine",
                inputs=(w2_t,),
                outputs=(out_t,),
                attrs={**base_attrs, "ep_size": ep, "result_name": node.attrs.get("result_name", "routed_output")},
                target_lightop="ep_combine",
            )
        )
        return out_t

    # Case 2: EP == 1, Prefill -> 128-aligned contiguous FP8 grouped GEMM chain (no host .tolist loops)
    if phase == "prefill":
        a_fp8 = SymbolicTensor(f"{pfx}_c_fp8", ("T_pad", f_norm.shape[-1]), "fp8_e4m3")
        a_sc = SymbolicTensor(f"{pfx}_c_scale", ("T_pad", "K_blk"), "fp32")
        m_idx = SymbolicTensor(f"{pfx}_m_indices", ("T_pad",), "int32")
        s_map = SymbolicTensor(f"{pfx}_scatter_map", ("T", "K"), "int32")
        out_graph.add_node(
            IRNode(
                name=f"{pfx}_permute",
                semantic_op="moe_contiguous_permute_fp8",
                inputs=(f_norm, topk_indices),
                outputs=(a_fp8, a_sc, m_idx, s_map),
                attrs={
                    **base_attrs,
                    "n_experts": n_experts,
                    "result_names": ("moe_a_fp8", "moe_a_scale", "moe_m_indices", "moe_scatter_map"),
                },
                target_lightop="moe_contiguous_permute_fp8",
            )
        )
        w13_t = SymbolicTensor(f"{pfx}_w13_out", ("T_pad", 2 * moe_inter), "bf16")
        out_graph.add_node(
            IRNode(
                name=f"{pfx}_w13",
                semantic_op="fp8_grouped_gemm",
                inputs=(a_fp8, a_sc, m_idx),
                outputs=(w13_t,),
                weights=(w13_key,),
                attrs={**base_attrs, "weight_quant": "fp8_e4m3", "n_experts": n_experts, "result_name": "experts_gate_up"},
                target_lightop="fp8_grouped_gemm_contiguous",
            )
        )
        act_fp8 = SymbolicTensor(f"{pfx}_act_fp8", ("T_pad", moe_inter), "fp8_e4m3")
        act_sc = SymbolicTensor(f"{pfx}_act_scale", ("T_pad", "N_blk"), "fp32")
        out_graph.add_node(
            IRNode(
                name=f"{pfx}_act_quant",
                semantic_op="silu_and_mul_fp8_quant",
                inputs=(w13_t,),
                outputs=(act_fp8, act_sc),
                attrs={
                    **base_attrs,
                    "swiglu_limit": swiglu_limit,
                    "result_names": ("experts_swiglu_fp8", "experts_swiglu_scale"),
                },
                target_lightop="silu_and_mul_fp8_quant",
            )
        )
        w2_t = SymbolicTensor(f"{pfx}_w2_out", ("T_pad", out_t.shape[-1]), out_t.dtype)
        out_graph.add_node(
            IRNode(
                name=f"{pfx}_w2",
                semantic_op="fp8_grouped_gemm",
                inputs=(act_fp8, act_sc, m_idx),
                outputs=(w2_t,),
                weights=(w2_key,),
                attrs={**base_attrs, "weight_quant": "fp8_e4m3", "n_experts": n_experts, "result_name": "experts_w2"},
                target_lightop="fp8_grouped_gemm_contiguous",
            )
        )
        out_graph.add_node(
            IRNode(
                name=f"{pfx}_unpermute",
                semantic_op="moe_contiguous_unpermute",
                inputs=(w2_t, s_map, topk_weights),
                outputs=(out_t,),
                attrs={
                    **base_attrs,
                    "role": node.attrs.get("role"),
                    "result_name": node.attrs.get("result_name", "routed_output"),
                },
                target_lightop="moe_contiguous_unpermute",
            )
        )
        return out_t

    # Case 3: EP == 1, Decode / Verify -> CUDA-Graph-safe Masked Grouped FP8 GEMM chain
    # (w2 + moe_masked_combine auto-fuses into moe_fp8_w2_combine in FusionPass)
    a_fp8 = SymbolicTensor(f"{pfx}_m_fp8", (n_experts, "M_max", f_norm.shape[-1]), "fp8_e4m3")
    a_sc = SymbolicTensor(f"{pfx}_m_scale", (n_experts, "M_max", "K_blk"), "fp32")
    masked_m = SymbolicTensor(f"{pfx}_masked_m", (n_experts,), "int32")
    slot_pos = SymbolicTensor(f"{pfx}_slot_pos", ("T", "K"), "int32")
    out_graph.add_node(
        IRNode(
            name=f"{pfx}_scatter",
            semantic_op="moe_masked_scatter_fp8",
            inputs=(f_norm, topk_indices),
            outputs=(a_fp8, a_sc, masked_m, slot_pos),
            attrs={
                **base_attrs,
                "n_experts": n_experts,
                "result_names": ("moe_a_fp8", "moe_a_scale", "moe_masked_m", "moe_slot_pos"),
            },
            target_lightop="moe_masked_scatter_fp8",
        )
    )
    w13_t = SymbolicTensor(f"{pfx}_w13_out", (n_experts, "M_max", 2 * moe_inter), "bf16")
    out_graph.add_node(
        IRNode(
            name=f"{pfx}_w13",
            semantic_op="fp8_grouped_gemm",
            inputs=(a_fp8, a_sc, masked_m),
            outputs=(w13_t,),
            weights=(w13_key,),
            attrs={**base_attrs, "weight_quant": "fp8_e4m3", "n_experts": n_experts, "result_name": "experts_gate_up"},
            target_lightop="fp8_grouped_gemm_masked",
        )
    )
    act_fp8 = SymbolicTensor(f"{pfx}_act_fp8", (n_experts, "M_max", moe_inter), "fp8_e4m3")
    act_sc = SymbolicTensor(f"{pfx}_act_scale", (n_experts, "M_max", "N_blk"), "fp32")
    out_graph.add_node(
        IRNode(
            name=f"{pfx}_act_quant",
            semantic_op="silu_and_mul_fp8_quant",
            inputs=(w13_t, masked_m),
            outputs=(act_fp8, act_sc),
            attrs={
                **base_attrs,
                "swiglu_limit": swiglu_limit,
                "result_names": ("experts_swiglu_fp8", "experts_swiglu_scale"),
            },
            target_lightop="silu_and_mul_fp8_quant",
        )
    )
    w2_t = SymbolicTensor(f"{pfx}_w2_out", (n_experts, "M_max", out_t.shape[-1]), out_t.dtype)
    out_graph.add_node(
        IRNode(
            name=f"{pfx}_w2",
            semantic_op="fp8_grouped_gemm",
            inputs=(act_fp8, act_sc, masked_m),
            outputs=(w2_t,),
            weights=(w2_key,),
            attrs={**base_attrs, "weight_quant": "fp8_e4m3", "n_experts": n_experts, "result_name": "experts_w2"},
            target_lightop="fp8_grouped_gemm_masked",
        )
    )
    out_graph.add_node(
        IRNode(
            name=f"{pfx}_combine",
            semantic_op="moe_masked_combine",
            inputs=(w2_t, topk_indices, topk_weights, slot_pos),
            outputs=(out_t,),
            attrs={
                **base_attrs,
                "role": node.attrs.get("role"),
                "n_experts": n_experts,
                "result_name": node.attrs.get("result_name", "routed_output"),
            },
            target_lightop="moe_masked_combine",
        )
    )
    del tp
    return out_t


@register_rule(
    name="parallelism_pass",
    stage="parallelism",
    required=True,
    description="Expand MoE routed experts and insert TP/EP collectives from ParallelConfig + role",
)
def apply_parallelism_pass(graph: MacroGraph, cfg: CompileConfig, phase: str) -> MacroGraph:
    """Expand MoE blocks and insert TP / EP collectives strictly from ParallelConfig + role."""
    tp = cfg.parallel.tp_size
    ep = cfg.parallel.ep_size

    out_graph = MacroGraph(
        model_type=graph.model_type,
        hidden_size=graph.hidden_size,
        vocab_size=graph.vocab_size,
        inputs=list(graph.inputs),
        outputs=graph.outputs,
        _counter=graph._counter,
    )

    for node in graph.nodes:
        origin = {"module_path": node.attrs["module_path"]} if "module_path" in node.attrs else {}

        # 1. Expand transparent MoE routed experts into concrete EP / TP LightOps chains
        if node.semantic_op == "moe_routed_experts":
            out_t = _expand_moe_routed(out_graph, node, cfg=cfg, phase=phase, origin=origin)
            # If no shared expert follows (role == "moe_row"), insert TP AllReduce here when EP == 1
            if tp > 1 and ep <= 1 and node.attrs.get("role") == "moe_row":
                out_graph.add_node(
                    IRNode(
                        name=f"{node.name}_tp_allreduce",
                        semantic_op="tp_allreduce",
                        inputs=(out_t,),
                        outputs=(SymbolicTensor(out_t.name, out_t.shape, out_t.dtype),),
                        attrs={**origin, "tp_size": tp, "layer": node.attrs.get("layer", 0)},
                        target_lightop="tp_allreduce",
                    )
                )
            continue

        # 2. Keep all other nodes and insert TP AllReduce strictly from ParallelConfig + role
        out_graph.add_node(node)
        role = node.attrs.get("role")
        needs_tp_reduce = tp > 1 and (
            role in ("attn_row", "dense_row") or (role == "moe_row" and ep <= 1)
        )
        if needs_tp_reduce:
            t_out = node.outputs[0]
            out_graph.add_node(
                IRNode(
                    name=f"{node.name}_tp_allreduce",
                    semantic_op="tp_allreduce",
                    inputs=(t_out,),
                    outputs=(SymbolicTensor(t_out.name, t_out.shape, t_out.dtype),),
                    attrs={**origin, "tp_size": tp},
                    target_lightop="tp_allreduce",
                )
            )

    return out_graph
