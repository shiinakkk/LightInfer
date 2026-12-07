"""Two-Level Lowering strictly onto the LightOps Target ISA via PassManager.

The ordered pipeline stages live declaratively in `lightcompiler/pipeline.py`.
Every core pass (`parallelism`, `lowering`, `fusion`) and every optional optimization
rule (`lightcompiler/rules/*.py`) self-registers via `@register_rule(...)`.
"""

from __future__ import annotations

import lightops

from lightcompiler.ir import IRNode, MacroGraph
from lightcompiler.passes.manager import PassManager, register_rule
from lightcompiler.passes.pipeline import PHASE_PIPELINE_STAGES
from lightinfer.config import EngineConfig

# Lightweight structural IR ops that do not map to GPU kernels when an optimization is disabled
_STRUCTURAL_OPS = frozenset({"concat_last"})


def _resolve_target_lightop(node: IRNode, phase: str) -> str:
    if node.target_lightop is not None:
        return node.target_lightop
    op = node.semantic_op

    # 1. Data-driven phase-polymorphic resolution from LightOps ISA registry
    variant = lightops.ops.resolve_phase_variant(op, phase)
    if variant is not None:
        return variant

    # 2. Quantization- & semantic-driven lowering
    if op == "linear":
        return "fp8_block_gemm" if node.attrs.get("weight_quant") == "fp8_e4m3" else "bf16_gemm"
    if op == "mhc4_post":
        return "mhc4_post_expand"
    if op in _STRUCTURAL_OPS:
        return op
    if op in lightops.ops.list_isa():
        return op
    raise KeyError(
        f"Semantic op '{op}' (node '{node.name}') cannot lower to any registered LightOps ISA op"
    )


@register_rule(
    name="lightops_isa_lowering",
    stage="lowering",
    required=True,
    description="Resolve phase-polymorphic & quantized semantic ops onto registered LightOps ISA ops",
)
def apply_isa_lowering(graph: MacroGraph, cfg: EngineConfig, phase: str) -> MacroGraph:
    del cfg
    isa = lightops.ops.list_isa()
    lowered = MacroGraph(
        model_type=graph.model_type,
        hidden_size=graph.hidden_size,
        vocab_size=graph.vocab_size,
        inputs=list(graph.inputs),
        outputs=graph.outputs,
        _counter=graph._counter,
    )
    for node in graph.nodes:
        target = _resolve_target_lightop(node, phase)
        if target not in isa and target not in _STRUCTURAL_OPS:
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
    return lowered


def lower_graph_for_phase(
    graph: MacroGraph,
    cfg: EngineConfig,
    phase: str,
    *,
    pass_manager: PassManager | None = None,
    include_plugins: bool = False,
) -> MacroGraph:
    """Execute the declarative per-phase pipeline (`PHASE_PIPELINE_STAGES`) via PassManager."""
    pm = pass_manager if pass_manager is not None else PassManager()
    return pm.run_pipeline(
        PHASE_PIPELINE_STAGES,
        graph,
        cfg,
        phase,
        include_plugins=include_plugins,
    )
