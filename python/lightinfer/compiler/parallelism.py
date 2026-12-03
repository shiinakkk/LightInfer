"""ParallelismPass: Decouples TP / EP / DEP communication & weight sharding from ModelSpec.

ModelSpecs describe only pure mathematical roles (e.g., `role="attn_o"`, `role="moe_expert_w13"`).
This pass dynamically derives per-weight sharding and inserts the exact LightOps collective ops
(`tp_allreduce`, `ep_dispatch`, `ep_combine`) according to `ParallelConfig`.
"""

from __future__ import annotations

from lightinfer.compiler.ir import IRNode, MacroGraph, SymbolicTensor
from lightinfer.config import EngineConfig


def resolve_weight_shard(role: str, cfg: EngineConfig) -> str:
    """Derive concrete sharding policy ('col' | 'row' | 'expert' | 'replicated') from ParallelConfig."""
    tp = cfg.parallel.tp_size
    ep = cfg.parallel.ep_size

    if role in ("attn_col", "dense_col"):
        return "col" if tp > 1 else "replicated"
    if role in ("attn_row", "dense_row"):
        return "row" if tp > 1 else "replicated"
    if role in ("moe_expert_col", "moe_expert_row"):
        if ep > 1:
            return "expert"
        if tp > 1:
            return "col" if role == "moe_expert_col" else "row"
        return "replicated"
    return "replicated"


def apply_parallelism_pass(graph: MacroGraph, cfg: EngineConfig, phase: str) -> MacroGraph:
    """Expand MoE blocks and insert TP / EP collectives strictly before FusionPass."""
    tp = cfg.parallel.tp_size
    ep = cfg.parallel.ep_size
    grouped_gemm_op = "fp8_grouped_gemm_contiguous" if phase == "prefill" else "fp8_grouped_gemm_masked"

    out_graph = MacroGraph(
        model_type=graph.model_type,
        hidden_size=graph.hidden_size,
        vocab_size=graph.vocab_size,
        inputs=list(graph.inputs),
        outputs=graph.outputs,
    )

    for node in graph.nodes:
        # 1. Expand semantic `moe_ffn` into fine-grained LightOps chain + EP or TP collectives
        if node.semantic_op == "moe_ffn":
            inp = node.inputs[0]
            out_t = node.outputs[0]
            layer = node.attrs.get("layer", 0)
            pfx = node.name
            moe_inter = cfg.model.moe_intermediate_size

            # Route tokens to top-k experts
            route_t = SymbolicTensor(f"{pfx}_routed", inp.shape, "bf16")
            out_graph.add_node(
                IRNode(
                    name=f"{pfx}_route",
                    semantic_op="moe_topk_route",
                    inputs=(inp,),
                    outputs=(route_t,),
                    weights=(node.weights[0],) if node.weights else (),
                    attrs={k: v for k, v in node.attrs.items() if k != "role"},
                    target_lightop="moe_topk_route",
                )
            )

            cur_t = route_t
            if ep > 1:
                disp_t = SymbolicTensor(f"{pfx}_dispatched", inp.shape, "fp8_e4m3")
                out_graph.add_node(
                    IRNode(
                        name=f"{pfx}_ep_dispatch",
                        semantic_op="ep_dispatch",
                        inputs=(cur_t,),
                        outputs=(disp_t,),
                        attrs={"ep_size": ep, "layer": layer},
                        target_lightop="ep_dispatch",
                    )
                )
                cur_t = disp_t

            w13_t = SymbolicTensor(f"{pfx}_w13_out", ("T_e", 2 * moe_inter), "bf16")
            out_graph.add_node(
                IRNode(
                    name=f"{pfx}_w13",
                    semantic_op=grouped_gemm_op,
                    inputs=(cur_t,),
                    outputs=(w13_t,),
                    attrs={"layer": layer, "weight_quant": "fp8_e4m3"},
                    target_lightop=grouped_gemm_op,
                )
            )

            act_t = SymbolicTensor(f"{pfx}_act_fp8", ("T_e", moe_inter), "fp8_e4m3")
            out_graph.add_node(
                IRNode(
                    name=f"{pfx}_act_quant",
                    semantic_op="silu_and_mul_fp8_quant",
                    inputs=(w13_t,),
                    outputs=(act_t,),
                    attrs={"layer": layer, "swiglu_limit": node.attrs.get("swiglu_limit")},
                    target_lightop="silu_and_mul_fp8_quant",
                )
            )

            w2_out_name = f"{pfx}_w2_out" if ep > 1 else out_t.name
            w2_t = SymbolicTensor(w2_out_name, out_t.shape, out_t.dtype)
            out_graph.add_node(
                IRNode(
                    name=f"{pfx}_w2",
                    semantic_op=grouped_gemm_op,
                    inputs=(act_t,),
                    outputs=(w2_t,),
                    attrs={"layer": layer, "weight_quant": "fp8_e4m3"},
                    target_lightop=grouped_gemm_op,
                )
            )

            if ep > 1:
                out_graph.add_node(
                    IRNode(
                        name=f"{pfx}_ep_combine",
                        semantic_op="ep_combine",
                        inputs=(w2_t,),
                        outputs=(out_t,),
                        attrs={"ep_size": ep, "layer": layer},
                        target_lightop="ep_combine",
                    )
                )
            elif tp > 1:
                out_graph.add_node(
                    IRNode(
                        name=f"{pfx}_tp_allreduce",
                        semantic_op="tp_allreduce",
                        inputs=(w2_t,),
                        outputs=(SymbolicTensor(out_t.name, out_t.shape, out_t.dtype),),
                        attrs={"tp_size": tp, "layer": layer},
                        target_lightop="tp_allreduce",
                    )
                )
            continue

        # 2. Keep all other nodes and insert TP AllReduce strictly from ParallelConfig + role
        out_graph.add_node(node)
        role = node.attrs.get("role")
        needs_tp_reduce = tp > 1 and (
            node.semantic_op in ("attention_dsa", "attention_kda") or role == "dense_row"
        )
        if needs_tp_reduce:
            t_out = node.outputs[0]
            out_graph.add_node(
                IRNode(
                    name=f"{node.name}_tp_allreduce",
                    semantic_op="tp_allreduce",
                    inputs=(t_out,),
                    outputs=(SymbolicTensor(t_out.name, t_out.shape, t_out.dtype),),
                    attrs={"tp_size": tp},
                    target_lightop="tp_allreduce",
                )
            )

    return out_graph
