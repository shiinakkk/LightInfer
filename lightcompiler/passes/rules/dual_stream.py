"""BranchStreamPass: Overlap data-independent sibling branches on ctx.aux_stream.

Rule name: "dual_stream_branches" (disable via FusionConfig(disable_fusions=["dual_stream_branches"])).

Detects independent branches within a module section (e.g. Shared Expert vs Router + Routed MoE)
that start from the same inputs and reconverge at a join node (e.g. moe_fp8_w2_combine,
moe_masked_combine, or residual_add), marks the smaller/auxiliary branch for CUDA-Graph-safe
fork onto `ctx.aux_stream`, and marks the join node to synchronize back onto the main stream.
"""

from __future__ import annotations

from lightcompiler.config import CompileConfig
from lightcompiler.ir import IRNode, MacroGraph
from lightcompiler.passes.common import is_node_protected, is_rule_enabled
from lightcompiler.passes.manager import register_rule

RULE_NAME = "dual_stream_branches"


@register_rule(
    name=RULE_NAME,
    stage="post_fuse",
    phases=("decode", "verify"),
    priority=50,
    after=("symm_output_fusion",),
    description="Overlap data-independent sibling branches on ctx.aux_stream (CUDA Graph safe)",
)
def apply_branch_stream_pass(graph: MacroGraph, cfg: CompileConfig, phase: str) -> MacroGraph:
    if phase == "prefill" or not is_rule_enabled(RULE_NAME, cfg):
        return graph

    out = graph.clone()
    nodes = out.nodes

    # Group contiguous runs by module_path
    start = 0
    while start < len(nodes):
        path = nodes[start].attrs.get("module_path", "")
        end = start + 1
        while end < len(nodes) and nodes[end].attrs.get("module_path", "") == path:
            end += 1

        if path:
            _annotate_section_dual_stream(nodes[start:end], cfg)
        start = end

    return out


def _annotate_section_dual_stream(section: list[IRNode], cfg: CompileConfig) -> None:
    shared_nodes = [
        n
        for n in section
        if n.attrs.get("branch") == "shared" and not is_node_protected(n, cfg)
    ]
    if not shared_nodes:
        return

    last_shared = shared_nodes[-1]
    if len(last_shared.outputs) != 1:
        return
    shared_out_name = last_shared.outputs[0].name
    shared_produced = {t.name for n in shared_nodes for t in n.outputs}

    # Locate the join node consuming shared_out (which may itself carry branch="routed" after residual absorption)
    join_node: IRNode | None = None
    for n in section:
        if n in shared_nodes:
            continue
        if any(t.name == shared_out_name for t in n.inputs):
            join_node = n
            break
    if join_node is None or is_node_protected(join_node, cfg):
        return

    routed_nodes = [
        n
        for n in section
        if n.attrs.get("branch") == "routed" and n is not join_node and not is_node_protected(n, cfg)
    ]
    if not routed_nodes:
        return

    routed_produced = {t.name for n in routed_nodes for t in n.outputs}
    shared_inputs = {t.name for n in shared_nodes for t in n.inputs} - shared_produced
    routed_inputs = {t.name for n in routed_nodes for t in n.inputs} - routed_produced

    # Verify strict data independence between the two sibling branches (before join_node)
    if (shared_inputs & routed_produced) or (routed_inputs & shared_produced):
        return

    # Annotate auxiliary branch nodes for CUDA-Graph-safe stream fork/join
    shared_nodes[0].attrs["stream_fork_inputs"] = tuple(sorted(shared_inputs))
    for n in shared_nodes:
        n.attrs["exec_stream"] = "aux"
    join_node.attrs["stream_join_aux"] = True
    join_node.attrs["stream_join_tensor"] = shared_out_name
