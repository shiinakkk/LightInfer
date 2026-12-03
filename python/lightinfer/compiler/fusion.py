"""FusionPass: Data-driven longest-match-first subgraph fusion with explicit user controls.

Reads centralized fusion rules from `lightops.ops.list_fusion_rules()` and honors:
1. `FusionConfig.force_fusions`   — explicit user-forced node groups (strictly validated)
2. `FusionConfig.disable_fusions` — rule blacklist (["*"] disables all auto fusions)
3. `FusionConfig.only_fusions`    — rule whitelist (if set)
4. `FusionConfig.no_fuse_nodes`   — fnmatch glob patterns (plus per-node `attrs["no_fuse"]`)
5. Single-consumer safety check   — never swallows an intermediate tensor referenced elsewhere
"""

from __future__ import annotations

import fnmatch
from collections import Counter

import lightops

from lightinfer.compiler.ir import IRNode, MacroGraph
from lightinfer.config import EngineConfig


def _is_node_protected(node: IRNode, no_fuse_globs: list[str]) -> bool:
    if node.attrs.get("no_fuse", False):
        return True
    return any(fnmatch.fnmatch(node.name, pat) for pat in no_fuse_globs)


def _count_tensor_uses(graph: MacroGraph) -> Counter[str]:
    uses: Counter[str] = Counter()
    for node in graph.nodes:
        for t in node.inputs:
            uses[t.name] += 1
    for t in graph.outputs:
        uses[t.name] += 1
    return uses


def _is_contiguous_chain_safe(slice_nodes: list[IRNode], tensor_uses: Counter[str]) -> bool:
    """Verify intermediate tensors are strictly linear (single-consumer, no external escape)."""
    for idx in range(len(slice_nodes) - 1):
        cur_outs = {t.name for t in slice_nodes[idx].outputs}
        nxt_ins = {t.name for t in slice_nodes[idx + 1].inputs}
        if not (cur_outs & nxt_ins):
            return False
        for tname in cur_outs:
            if tensor_uses[tname] != 1:
                return False
    return True


def _merge_nodes(slice_nodes: list[IRNode], target_op: str) -> IRNode:
    merged_weights: list[str] = []
    merged_attrs: dict[str, object] = {}
    for n in slice_nodes:
        merged_weights.extend(n.weights)
        merged_attrs.update(n.attrs)
    merged_attrs["fused_from"] = tuple(n.name for n in slice_nodes)
    return IRNode(
        name=f"{slice_nodes[0].name}__fused_{target_op}",
        semantic_op=target_op,
        inputs=slice_nodes[0].inputs,
        outputs=slice_nodes[-1].outputs,
        weights=tuple(merged_weights),
        state_name=next((n.state_name for n in slice_nodes if n.state_name), None),
        attrs=merged_attrs,
        target_lightop=target_op,
    )


def apply_fusion_pass(graph: MacroGraph, cfg: EngineConfig, phase: str) -> MacroGraph:
    fcfg = cfg.fusion
    isa = lightops.ops.list_isa()
    nodes = list(graph.nodes)

    # ------------------------------------------------------------------
    # Step A: Explicit user `force_fusions` (strict validation, fail fast)
    # ------------------------------------------------------------------
    for fspec in fcfg.force_fusions:
        if fspec.target not in isa:
            raise ValueError(
                f"force_fusions target '{fspec.target}' is not registered in LightOps ISA"
            )
        names = [n.name for n in nodes]
        k = len(fspec.nodes)
        found_idx = -1
        for i in range(len(nodes) - k + 1):
            if tuple(names[i : i + k]) == fspec.nodes:
                found_idx = i
                break
        if found_idx < 0:
            raise ValueError(
                f"force_fusions could not find contiguous node sequence {fspec.nodes} in phase '{phase}'"
            )
        slice_nodes = nodes[found_idx : found_idx + k]
        if any(_is_node_protected(n, fcfg.no_fuse_nodes) for n in slice_nodes):
            raise ValueError(
                f"force_fusions conflicts with no_fuse protection on nodes {fspec.nodes}"
            )
        fused = _merge_nodes(slice_nodes, fspec.target)
        fused.attrs["no_fuse"] = True  # Lock forced group from further automatic rewriting
        nodes = nodes[:found_idx] + [fused] + nodes[found_idx + k :]

    # ------------------------------------------------------------------
    # Step B: Automatic longest-match-first rules from LightOps registry
    # ------------------------------------------------------------------
    if "*" not in fcfg.disable_fusions:
        rules = lightops.ops.list_fusion_rules(phase=phase, enabled_only=True)
        active_rules = []
        for r in rules:
            if r.target in fcfg.disable_fusions:
                continue
            if fcfg.only_fusions is not None and r.target not in fcfg.only_fusions:
                continue
            if r.target not in isa:
                continue
            active_rules.append(r)

        temp_graph = MacroGraph(
            model_type=graph.model_type,
            hidden_size=graph.hidden_size,
            vocab_size=graph.vocab_size,
            inputs=list(graph.inputs),
            nodes=nodes,
            outputs=graph.outputs,
        )
        tensor_uses = _count_tensor_uses(temp_graph)

        for rule in active_rules:
            k = len(rule.pattern)
            out_nodes: list[IRNode] = []
            i = 0
            while i < len(nodes):
                if i + k <= len(nodes):
                    window = nodes[i : i + k]
                    ops_seq = tuple(n.target_lightop or n.semantic_op for n in window)
                    if (
                        ops_seq == rule.pattern
                        and not any(_is_node_protected(n, fcfg.no_fuse_nodes) for n in window)
                        and _is_contiguous_chain_safe(window, tensor_uses)
                        and (rule.can_fuse is None or rule.can_fuse(window, cfg))
                    ):
                        out_nodes.append(_merge_nodes(window, rule.target))
                        i += k
                        continue
                out_nodes.append(nodes[i])
                i += 1
            nodes = out_nodes

    return MacroGraph(
        model_type=graph.model_type,
        hidden_size=graph.hidden_size,
        vocab_size=graph.vocab_size,
        inputs=list(graph.inputs),
        nodes=nodes,
        outputs=graph.outputs,
    )
