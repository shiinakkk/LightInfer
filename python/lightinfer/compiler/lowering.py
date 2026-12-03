"""Pass 2 & 3: Two-Level Lowering strictly onto the LightOps Target ISA.

1. Weight-precision & multi-phase lowering: maps semantic IR nodes onto lightops.ops.*
2. Data-driven fusion: queries lightops.ops.find_fused_op() so fusion patterns live in LightOps
3. Parallelism lowering: inserts lightops.ops.tp_allreduce after row-parallel nodes when tp > 1
"""

from __future__ import annotations

import lightops

from lightinfer.compiler.ir import IRNode, MacroGraph, SymbolicTensor
from lightinfer.config import EngineConfig


def _resolve_target_lightop(node: IRNode, phase: str) -> str:
    op = node.semantic_op
    if op == "embedding":
        return "embedding"
    if op == "rms_norm":
        return "rms_norm"
    if op == "mhc4_pre":
        return "mhc4_pre_norm_fp8_quant"
    if op == "mhc4_post":
        return "mhc4_post_expand"
    if op == "silu_and_mul":
        return "silu_and_mul_fp8_quant"
    if op == "linear":
        if node.attrs.get("weight_quant") == "fp8_e4m3":
            return "fp8_block_gemm"
        return "bf16_gemm"
    if op == "attention_kda":
        if phase == "prefill":
            return "kda_chunk_prefill"
        if phase == "verify":
            return "kda_replayssm_verify"
        return "kda_recurrent_decode"
    if op == "attention_dsa":
        return "dsa_sparse_mla_prefill" if phase == "prefill" else "dsa_sparse_mla_decode"
    if op == "moe_ffn":
        return "fp8_grouped_gemm_contiguous" if phase == "prefill" else "fp8_grouped_gemm_masked"
    # Direct LightOps ISA op name
    if op in lightops.ops.list_isa():
        return op
    raise KeyError(
        f"Semantic op '{op}' (node '{node.name}') cannot lower to any registered LightOps ISA op"
    )


def lower_graph_for_phase(graph: MacroGraph, cfg: EngineConfig, phase: str) -> MacroGraph:
    """Lower a semantic MacroGraph to a flat LightOps ISA graph for `phase`."""
    isa = lightops.ops.list_isa()
    lowered = MacroGraph(
        model_type=graph.model_type,
        hidden_size=graph.hidden_size,
        vocab_size=graph.vocab_size,
        inputs=list(graph.inputs),
        outputs=graph.outputs,
    )

    nodes = graph.nodes
    i = 0
    while i < len(nodes):
        cur = nodes[i]

        # Data-driven fusion: e.g. mhc4_pre + rms_norm (+ implicit fp8 quant) -> mhc4_pre_norm_fp8_quant
        if (
            cur.semantic_op == "mhc4_pre"
            and i + 1 < len(nodes)
            and nodes[i + 1].semantic_op == "rms_norm"
            and lightops.ops.find_fused_op(("mhc4_pre", "rms_norm", "fp8_dynamic_quant")) is not None
        ):
            nxt = nodes[i + 1]
            fused = IRNode(
                name=f"{cur.name}_fused_norm",
                semantic_op="mhc4_pre_norm_fp8_quant",
                inputs=cur.inputs,
                outputs=nxt.outputs,
                weights=cur.weights + nxt.weights,
                attrs={**cur.attrs, **nxt.attrs},
                target_lightop="mhc4_pre_norm_fp8_quant",
            )
            lowered.add_node(fused)
            i += 2
            continue

        target = _resolve_target_lightop(cur, phase)
        if target not in isa:
            raise RuntimeError(f"Lowered target '{target}' is missing from LightOps ISA registry")

        out_node = IRNode(
            name=cur.name,
            semantic_op=cur.semantic_op,
            inputs=cur.inputs,
            outputs=cur.outputs,
            weights=cur.weights,
            state_name=cur.state_name,
            attrs=dict(cur.attrs),
            target_lightop=target,
        )
        lowered.add_node(out_node)

        # Insert TP AllReduce strictly via LightOps ISA when tp_size > 1
        if cfg.parallel.tp_size > 1 and cur.attrs.get("tp_reduce", False):
            t_out = cur.outputs[0]
            ar_node = IRNode(
                name=f"{cur.name}_tp_allreduce",
                semantic_op="tp_allreduce",
                inputs=(t_out,),
                outputs=(SymbolicTensor(t_out.name, t_out.shape, t_out.dtype),),
                attrs={"tp_size": cfg.parallel.tp_size},
                target_lightop="tp_allreduce",
            )
            lowered.add_node(ar_node)
        i += 1

    return lowered
