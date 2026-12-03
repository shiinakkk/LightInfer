from __future__ import annotations

from collections.abc import Callable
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
    _counter: int = field(default=0, repr=False, compare=False)

    def _next_tensor(self, hint: str, shape: tuple[int | str, ...], dtype: str) -> SymbolicTensor:
        self._counter += 1
        return SymbolicTensor(name=f"{hint}_{self._counter}", shape=shape, dtype=dtype)

    def add_input(self, name: str, shape: tuple[int | str, ...], dtype: str) -> SymbolicTensor:
        t = SymbolicTensor(name=name, shape=shape, dtype=dtype)
        self.inputs.append(t)
        return t

    def add_node(self, node: IRNode) -> tuple[SymbolicTensor, ...]:
        self.nodes.append(node)
        return node.outputs

    # ------------------------------------------------------------------
    # Fluent Builder Sugar (compiles to standard IRNodes with zero magic)
    # ------------------------------------------------------------------

    def op(
        self,
        semantic_op: str,
        *inputs: SymbolicTensor,
        name: str,
        out_shape: tuple[int | str, ...] | None = None,
        out_dtype: str = "bf16",
        weights: tuple[str, ...] = (),
        state_name: str | None = None,
        **attrs: Any,
    ) -> SymbolicTensor:
        shape = out_shape if out_shape is not None else inputs[0].shape
        out = self._next_tensor(name, shape, out_dtype)
        return self.add_node(
            IRNode(
                name=name,
                semantic_op=semantic_op,
                inputs=inputs,
                outputs=(out,),
                weights=weights,
                state_name=state_name,
                attrs=attrs,
            )
        )[0]

    def embedding(self, tokens: SymbolicTensor, weight: str, *, name: str = "embed") -> SymbolicTensor:
        return self.op(
            "embedding",
            tokens,
            name=name,
            out_shape=("T", self.hidden_size),
            out_dtype="bf16",
            weights=(weight,),
        )

    def rms_norm(
        self, x: SymbolicTensor, weight: str, *, eps: float = 1e-5, name: str
    ) -> SymbolicTensor:
        return self.op("rms_norm", x, name=name, weights=(weight,), eps=eps)

    def linear(
        self,
        x: SymbolicTensor,
        weights: tuple[str, ...] | str,
        *,
        out_dim: int,
        role: str = "replicated",
        weight_quant: str = "bf16",
        name: str,
    ) -> SymbolicTensor:
        w_tuple = (weights,) if isinstance(weights, str) else weights
        return self.op(
            "linear",
            x,
            name=name,
            out_shape=("T", out_dim),
            weights=w_tuple,
            role=role,
            weight_quant=weight_quant,
        )

    def silu_and_mul(
        self,
        x: SymbolicTensor,
        *,
        swiglu_limit: float | None = None,
        next_is_fp8: bool = False,
        name: str,
    ) -> SymbolicTensor:
        last_dim = x.shape[-1]
        out_dim: int | str = last_dim // 2 if isinstance(last_dim, int) else last_dim
        return self.op(
            "silu_and_mul",
            x,
            name=name,
            out_shape=("T", out_dim),
            swiglu_limit=swiglu_limit,
            next_is_fp8=next_is_fp8,
        )

    def mhc4_pre(
        self,
        x: SymbolicTensor,
        weights: tuple[str, ...],
        *,
        layer: int,
        sinkhorn_iters: int = 20,
        name: str,
    ) -> SymbolicTensor:
        return self.op(
            "mhc4_pre",
            x,
            name=name,
            weights=weights,
            layer=layer,
            sinkhorn_iters=sinkhorn_iters,
        )

    def mhc4_post(
        self,
        residual: SymbolicTensor,
        branch: SymbolicTensor,
        *,
        layer: int,
        name: str,
    ) -> SymbolicTensor:
        return self.op("mhc4_post", residual, branch, name=name, layer=layer)

    def attention_dsa(
        self,
        x: SymbolicTensor,
        weights: tuple[str, ...],
        *,
        state_name: str = "dsa_kv",
        name: str,
        **attrs: Any,
    ) -> SymbolicTensor:
        return self.op(
            "attention_dsa",
            x,
            name=name,
            weights=weights,
            state_name=state_name,
            **attrs,
        )

    def attention_kda(
        self,
        x: SymbolicTensor,
        weights: tuple[str, ...],
        *,
        state_name: str = "kda_state",
        name: str,
        **attrs: Any,
    ) -> SymbolicTensor:
        return self.op(
            "attention_kda",
            x,
            name=name,
            weights=weights,
            state_name=state_name,
            **attrs,
        )

    def moe_ffn(
        self,
        x: SymbolicTensor,
        weights: tuple[str, ...],
        *,
        name: str,
        **attrs: Any,
    ) -> SymbolicTensor:
        return self.op("moe_ffn", x, name=name, weights=weights, **attrs)

    def repeat_layers(
        self,
        num_layers: int,
        x: SymbolicTensor,
        layer_fn: Callable[[int, SymbolicTensor], SymbolicTensor],
    ) -> SymbolicTensor:
        h = x
        for layer_idx in range(num_layers):
            h = layer_fn(layer_idx, h)
        return h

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
            _counter=self._counter,
        )
