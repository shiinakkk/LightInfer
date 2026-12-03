"""Two-Level Lowering strictly onto the LightOps Target ISA."""

from __future__ import annotations

import lightops

from lightinfer.compiler.fusion import apply_fusion_pass
from lightinfer.compiler.ir import IRNode, MacroGraph
from lightinfer.compiler.parallelism import apply_parallelism_pass
from lightinfer.config import EngineConfig


def _resolve_target_lightop(node: IRNode, phase: str) -> str:
    if node.target_lightop is not None:
        return node.target_lightop
    op = node.semantic_op
    if op == "embedding":
        return "embedding"
    if op == "rms_norm":
        return "rms_norm"
    if op == "mhc4_pre":
        return "mhc4_pre"
    if op == "mhc4_post":
        return "mhc4_post_expand"
    if op == "silu_and_mul":
        return "silu_and_mul_fp8_quant" if node.attrs.get("next_is_fp8") else "silu_and_mul"
    if op == "linear":
        return "fp8_block_gemm" if node.attrs.get("weight_quant") == "fp8_e4m3" else "bf16_gemm"
    if op == "attention_kda":
        if phase == "prefill":
            return "kda_chunk_prefill"
        if phase == "verify":
            return "kda_replayssm_verify"
        return "kda_recurrent_decode"
    if op == "attention_dsa":
        return "dsa_sparse_mla_prefill" if phase == "prefill" else "dsa_sparse_mla_decode"
    if op in lightops.ops.list_isa():
        return op
    raise KeyError(
        f"Semantic op '{op}' (node '{node.name}') cannot lower to any registered LightOps ISA op"
    )


def lower_graph_for_phase(graph: MacroGraph, cfg: EngineConfig, phase: str) -> MacroGraph:
    """Pipeline: ParallelismPass -> LightOps ISA Lowering -> Longest-Match FusionPass."""
    # 1. Insert TP / EP collectives & expand MoE before fusion so cross-comm fusions match
    par_graph = apply_parallelism_pass(graph, cfg, phase=phase)

    # 2. Lower every node strictly onto a registered LightOps ISA op
    isa = lightops.ops.list_isa()
    lowered = MacroGraph(
        model_type=par_graph.model_type,
        hidden_size=par_graph.hidden_size,
        vocab_size=par_graph.vocab_size,
        inputs=list(par_graph.inputs),
        outputs=par_graph.outputs,
    )
    for node in par_graph.nodes:
        target = _resolve_target_lightop(node, phase)
        if target not in isa:
            raise RuntimeError(f"Lowered target '{target}' is missing from LightOps ISA registry")
        lowered.add_node(
            IRNode(
                name=node.name,
                semantic_op=node.semantic_op,
                inputs=node.inputs,
                outputs=node.outputs,
                weights=node.weights,
                state_name=node.state_name,
                attrs=dict(node.attrs),
                target_lightop=target,
            )
        )

    # 3. Apply explicit user force_fusions + automatic longest-match LightOps fusion rules
    return apply_fusion_pass(lowered, cfg, phase=phase)
