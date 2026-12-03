from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SymbolicTensor:
    name: str
    shape: tuple[int | str, ...]
    dtype: str  # "bf16" | "fp8_e4m3" | "fp32" | "int64"


@dataclass
class IRNode:
    """Single Macro-IR node lowered strictly onto a `lightops.ops.*` Target ISA call."""

    name: str
    semantic_op: str
    inputs: tuple[SymbolicTensor, ...] = ()
    outputs: tuple[SymbolicTensor, ...] = ()
    weights: tuple[str, ...] = ()
    state_name: str | None = None
    attrs: dict[str, Any] = field(default_factory=dict)
    # Filled by lowering pass (must belong to lightops.ops.*)
    target_lightop: str | None = None


@dataclass
class MacroGraph:
    model_type: str
    hidden_size: int
    vocab_size: int
    inputs: list[SymbolicTensor] = field(default_factory=list)
    nodes: list[IRNode] = field(default_factory=list)
    outputs: tuple[SymbolicTensor, ...] = ()

    def add_input(self, name: str, shape: tuple[int | str, ...], dtype: str) -> SymbolicTensor:
        t = SymbolicTensor(name=name, shape=shape, dtype=dtype)
        self.inputs.append(t)
        return t

    def add_node(self, node: IRNode) -> tuple[SymbolicTensor, ...]:
        self.nodes.append(node)
        return node.outputs

    def clone(self) -> MacroGraph:
        return MacroGraph(
            model_type=self.model_type,
            hidden_size=self.hidden_size,
            vocab_size=self.vocab_size,
            inputs=list(self.inputs),
            nodes=[
                IRNode(
                    name=n.name,
                    semantic_op=n.semantic_op,
                    inputs=n.inputs,
                    outputs=n.outputs,
                    weights=n.weights,
                    state_name=n.state_name,
                    attrs=dict(n.attrs),
                    target_lightop=n.target_lightop,
                )
                for n in self.nodes
            ],
            outputs=self.outputs,
        )
