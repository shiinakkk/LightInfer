"""Shared helpers for switchable compiler optimization passes."""

from __future__ import annotations

import fnmatch
from collections import Counter

from lightcompiler.config import CompileConfig
from lightcompiler.ir import IRNode, MacroGraph


def is_rule_enabled(rule_name: str, cfg: CompileConfig) -> bool:
    """Return True if a compiler optimization rule is enabled by CompileConfig.fusion."""
    fcfg = cfg.fusion
    if "*" in fcfg.disable_fusions or rule_name in fcfg.disable_fusions:
        return False
    if fcfg.only_fusions is not None and rule_name not in fcfg.only_fusions:
        return False
    return True


def is_node_protected(node: IRNode, cfg: CompileConfig) -> bool:
    """Return True if a node is protected from rewriting by no_fuse attr or glob."""
    if node.attrs.get("no_fuse", False):
        return True
    return any(fnmatch.fnmatch(node.name, pat) for pat in cfg.fusion.no_fuse_nodes)


def count_tensor_uses(graph: MacroGraph) -> Counter[str]:
    uses: Counter[str] = Counter()
    for node in graph.nodes:
        for t in node.inputs:
            uses[t.name] += 1
    for t in graph.outputs:
        uses[t.name] += 1
    return uses
