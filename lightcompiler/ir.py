from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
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
    _scope: str = field(default="", init=False, repr=False, compare=False)

    @contextmanager
    def scope(self, path: str) -> Iterator[None]:
        """Group operations by model module in the exported forward (no execution boundary)."""
        parent = self._scope
        self._scope = f"{parent}.{path}" if parent else path
        try:
            yield
        finally:
            self._scope = parent

    def _next_tensor(self, hint: str, shape: tuple[int | str, ...], dtype: str) -> SymbolicTensor:
        self._counter += 1
        return SymbolicTensor(name=f"{hint}_{self._counter}", shape=shape, dtype=dtype)

    def add_input(self, name: str, shape: tuple[int | str, ...], dtype: str) -> SymbolicTensor:
        t = SymbolicTensor(name=name, shape=shape, dtype=dtype)
        self.inputs.append(t)
        return t

    def add_node(self, node: IRNode) -> tuple[SymbolicTensor, ...]:
        if self._scope:
            node.attrs.setdefault("module_path", self._scope)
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

    def multi_op(
        self,
        semantic_op: str,
        *inputs: SymbolicTensor,
        name: str,
        outputs_spec: tuple[tuple[str, tuple[int | str, ...], str], ...],
        weights: tuple[str, ...] = (),
        state_name: str | None = None,
        **attrs: Any,
    ) -> tuple[SymbolicTensor, ...]:
        outs = tuple(self._next_tensor(hint, shape, dtype) for hint, shape, dtype in outputs_spec)
        return self.add_node(
            IRNode(
                name=name,
                semantic_op=semantic_op,
                inputs=inputs,
                outputs=outs,
                weights=weights,
                state_name=state_name,
                attrs=attrs,
            )
        )

    def fp8_dynamic_quant(
        self,
        x: SymbolicTensor,
        *,
        name: str,
        **attrs: Any,
    ) -> tuple[SymbolicTensor, SymbolicTensor]:
        d = x.shape[-1]
        sc_d: int | str = d // 128 if isinstance(d, int) else d
        q_shape = (*x.shape[:-1], d)
        s_shape = (*x.shape[:-1], sc_d)
        rbase = str(attrs.pop("result_name", name))
        if rbase.endswith("_fp8"):
            rbase = rbase[:-4]
        attrs.setdefault("result_names", (f"{rbase}_fp8", f"{rbase}_scale"))
        outs = self.multi_op(
            "fp8_dynamic_quant",
            x,
            name=name,
            outputs_spec=((f"{name}_fp8", q_shape, "fp8_e4m3"), (f"{name}_scale", s_shape, "fp32")),
            **attrs,
        )
        return outs[0], outs[1]

    def layer_norm(
        self,
        x: SymbolicTensor,
        weight: str,
        bias: str | None = None,
        *,
        eps: float = 1e-5,
        name: str,
        **attrs: Any,
    ) -> SymbolicTensor:
        w = (weight, bias) if bias is not None else (weight,)
        return self.op("layer_norm", x, name=name, weights=w, eps=eps, **attrs)

    def residual_add(
        self,
        x: SymbolicTensor,
        y: SymbolicTensor,
        *,
        name: str,
        **attrs: Any,
    ) -> SymbolicTensor:
        return self.op("residual_add", x, y, name=name, out_shape=x.shape, out_dtype=x.dtype, **attrs)

    def embedding(
        self, tokens: SymbolicTensor, weight: str, *, name: str = "embed", **attrs: Any
    ) -> SymbolicTensor:
        return self.op(
            "embedding",
            tokens,
            name=name,
            out_shape=("T", self.hidden_size),
            out_dtype="bf16",
            weights=(weight,),
            **attrs,
        )

    def rms_norm(
        self, x: SymbolicTensor, weight: str, *, eps: float = 1e-5, name: str, **attrs: Any
    ) -> SymbolicTensor:
        return self.op("rms_norm", x, name=name, weights=(weight,), eps=eps, **attrs)

    def linear(
        self,
        x: SymbolicTensor,
        weights: tuple[str, ...] | str,
        *,
        out_dim: int,
        role: str = "replicated",
        weight_quant: str = "bf16",
        name: str,
        **attrs: Any,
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
            **attrs,
        )

    def silu_and_mul(
        self,
        x: SymbolicTensor,
        *,
        swiglu_limit: float | None = None,
        next_is_fp8: bool = False,
        name: str,
        **attrs: Any,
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
            **attrs,
        )

    def mhc4_pre(
        self,
        x: SymbolicTensor,
        weights: tuple[str, ...],
        *,
        layer: int,
        sinkhorn_iters: int = 20,
        name: str,
        **attrs: Any,
    ) -> SymbolicTensor:
        return self.op(
            "mhc4_pre",
            x,
            name=name,
            weights=weights,
            layer=layer,
            sinkhorn_iters=sinkhorn_iters,
            **attrs,
        )

    def mhc4_post(
        self,
        residual: SymbolicTensor,
        branch: SymbolicTensor,
        *,
        layer: int,
        name: str,
        **attrs: Any,
    ) -> SymbolicTensor:
        return self.op("mhc4_post", residual, branch, name=name, layer=layer, **attrs)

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
