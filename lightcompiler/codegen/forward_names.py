"""Python locals for an exported forward. IR names remain available to passes and probes."""

from __future__ import annotations

import keyword
import re
from dataclasses import replace

from lightcompiler.ir import IRNode, MacroGraph, SymbolicTensor

_FORWARD_ARGS = frozenset(("input_ids", "weights", "states", "ctx"))


def _qualified(node: IRNode, role: str) -> str:
    path = node.attrs.get("module_path", "")
    if path in ("", "embedding", "output"):
        return role
    # Keep locals short; the section heading retains the exact module path.
    path = re.sub(r"^layers\.(\d+)\.", r"layer\1.", path)
    parts = ("attn" if part == "self_attn" else part for part in path.split("."))
    return f"{'.'.join(parts)}.{role}"


class ForwardNames:
    def __init__(self, graph: MacroGraph):
        self.used = {*_FORWARD_ARGS, "lightops", "_rt", "_"}
        self.used.update(t.name for t in graph.inputs)

    def fresh(self, hint: str) -> str:
        stem = re.sub(r"[^A-Za-z0-9_]+", "_", hint).strip("_") or "value"
        if stem[0].isdigit() or keyword.iskeyword(stem):
            stem = f"value_{stem}"
        name = stem
        suffix = 2
        while name in self.used:
            name = f"{stem}_{suffix}"
            suffix += 1
        self.used.add(name)
        return name

    def auxiliary(self, node: IRNode, role: str) -> str:
        if not node.attrs.get("module_path"):
            role = f"{node.name}_{role}"
        return self.fresh(_qualified(node, role))

    def for_emission(self, graph: MacroGraph) -> MacroGraph:
        """Resolve uses before definitions: an inserted allreduce can rebind an IR name."""
        values = {t.name: t for t in graph.inputs}

        def resolve(t: SymbolicTensor, where: str) -> SymbolicTensor:
            if t.name in values:
                return values[t.name]
            # A pass may reference a forward argument directly in a lowered graph.
            if t.name in _FORWARD_ARGS:
                return t
            raise ValueError(f"{where} refers to undefined tensor {t.name!r}")

        nodes = []
        for node in graph.nodes:
            inputs = tuple(resolve(t, node.name) for t in node.inputs)
            outputs = []
            result_names = node.attrs.get("result_names")
            for out_idx, t in enumerate(node.outputs):
                # The TP pass writes back to the same logical tensor. Rebind its
                # existing local even if the kernel returns separate storage.
                if (
                    node.target_lightop == "tp_allreduce"
                    and len(inputs) == len(node.outputs) == 1
                    and t.name == node.inputs[0].name
                ):
                    printed = replace(t, name=inputs[0].name)
                else:
                    if isinstance(result_names, (tuple, list)) and out_idx < len(result_names):
                        role = str(result_names[out_idx])
                    elif len(node.outputs) == 1:
                        role = node.attrs.get("result_name", node.name)
                    else:
                        role = t.name
                    printed = replace(t, name=self.fresh(_qualified(node, role)))
                values[t.name] = printed
                outputs.append(printed)
            nodes.append(replace(node, inputs=inputs, outputs=tuple(outputs)))
        return replace(
            graph, nodes=nodes, outputs=tuple(resolve(t, "return") for t in graph.outputs)
        )
