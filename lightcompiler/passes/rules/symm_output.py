"""SymmOutputPass: Direct GEMM/combine outputs into ctx.symm_buf ahead of tp_allreduce.

Rule name: "symm_output_fusion" (disable via FusionConfig(disable_fusions=["symm_output_fusion"])).
"""

from __future__ import annotations

from lightcompiler.config import CompileConfig
from lightcompiler.ir import MacroGraph
from lightcompiler.passes.common import is_node_protected, is_rule_enabled
from lightcompiler.passes.manager import register_rule

RULE_NAME = "symm_output_fusion"

_SYMM_OUT_CAPABLE_OPS = frozenset(
    {
        "bf16_gemm",
        "fp8_block_gemm",
        "moe_masked_combine",
        "moe_fp8_w2_combine",
        "moe_contiguous_unpermute",
        "residual_add",
    }
)


@register_rule(
    name=RULE_NAME,
    stage="post_fuse",
    priority=60,
    description="Direct pre-tp_allreduce GEMM/combine outputs into ctx.symm_buf",
)
def apply_symm_output_pass(graph: MacroGraph, cfg: CompileConfig) -> MacroGraph:
    if not is_rule_enabled(RULE_NAME, cfg) or cfg.parallel.tp_size <= 1:
        return graph

    out = graph.clone()
    nodes = out.nodes

    for idx, node in enumerate(nodes):
        if node.target_lightop != "tp_allreduce" or not node.inputs:
            continue
        if is_node_protected(node, cfg):
            continue
        in_name = node.inputs[0].name
        # Find the immediate producer before this tp_allreduce (handling in-place rebind safely)
        prod_idx = -1
        for j in range(idx - 1, -1, -1):
            if any(t.name == in_name for t in nodes[j].outputs):
                prod_idx = j
                break
        if prod_idx < 0:
            continue
        prod = nodes[prod_idx]
        if is_node_protected(prod, cfg):
            continue
        # Ensure no intermediate node between prod and tp_allreduce reads the pre-reduced tensor
        intervening_use = any(
            any(t.name == in_name for t in nodes[k].inputs) for k in range(prod_idx + 1, idx)
        )
        if intervening_use:
            continue
        if prod.target_lightop in _SYMM_OUT_CAPABLE_OPS and len(prod.outputs) == 1:
            prod.attrs["use_symm_out"] = True

    return out
