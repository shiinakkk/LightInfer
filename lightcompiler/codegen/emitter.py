"""Pass 4: Executable Multi-Phase Python Codegen (Zero Model-Specific Hardcoding).

Auto-generates runnable `forward_prefill`, `forward_decode`, and `forward_verify`
functions strictly targeting `lightops.ops.*` and generic model-agnostic runtime
helpers in `lightinfer.runtime.execution` (`_rt`).
"""

from __future__ import annotations

import types
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from lightcompiler.codegen.forward_names import ForwardNames
from lightcompiler.codegen.loop_codegen import fold_layer_loop
from lightcompiler.ir import IRNode, MacroGraph

if TYPE_CHECKING:
    from lightcompiler.passes.manager import PassExecutionLog
    from lightcompiler.frontend import ModelSpec


@dataclass(frozen=True)
class CompiledModelArtifact:
    model_type: str
    phase_graphs: dict[str, MacroGraph]
    workspace_bytes: int
    forward_source: str
    pass_log: PassExecutionLog | None = None

    def explain(self, phase: str | None = None) -> str:
        """Return a human-readable execution plan showing every pass, status, and node delta."""
        if self.pass_log is None:
            return "(no pass execution log recorded)"
        return self.pass_log.explain(phase=phase)

    @property
    def filename(self) -> str:
        return f"generated_{self.model_type}_forward.py"

    def dump(self, output_dir: str | Path | None = None) -> Path:
        out = Path(output_dir) if output_dir is not None else Path.cwd() / "generated_models"
        out.mkdir(parents=True, exist_ok=True)
        path = out / self.filename
        path.write_bytes(self.forward_source.encode("utf-8"))
        return path

    def compile_module(self, *, module_name: str | None = None) -> types.ModuleType:
        """Compile generated Python source into an executable in-memory module."""
        name = module_name or f"lightcompiler._generated.{self.model_type}_forward"
        mod = types.ModuleType(name)
        exec(
            compile(self.forward_source, f"<{name}>", "exec"),
            mod.__dict__,
        )
        return mod

    def get_phase_fn(self, phase: str) -> Callable:
        mod = self.compile_module()
        return getattr(mod, f"forward_{phase}")


def _subblock_tag(node_name: str, layer: int) -> str:
    if "attn" in node_name:
        return "attn"
    if "ffn" in node_name or "mlp" in node_name:
        return "ffn"
    return f"sub_{layer}"


def _call(result: str | tuple[str, ...], operator: str, *args: str, label: str = "") -> str:
    """Wrap at argument/result boundaries; short calls stay on one line."""
    lhs = result if isinstance(result, str) else ", ".join(result)
    note = "  # " + " ".join(label.splitlines()) if label else ""
    target = f"{lhs} = " if lhs else ""
    single = f"    {target}{operator}({', '.join(args)}){note}"
    if len(single) <= 104:
        return single

    def wrapped(items: tuple[str, ...]) -> str:
        rows: list[str] = []
        for item in items:
            if rows and "\n" not in item and len(rows[-1]) + len(item) + 2 <= 100:
                rows[-1] += f" {item},"
            else:
                rows.append(f"        {item},")
        return "\n".join(rows)

    if not isinstance(result, str) and len(result) > 1 and len(lhs) + len(operator) > 84:
        target = "(\n" + wrapped(result) + "\n    ) = "
    return f"    {target}{operator}(\n{wrapped(args)}\n    ){note}"


def _weight(key: str) -> str:
    return f"weights[{key!r}]"


def _emit_phase_fn(
    phase: str,
    phase_graph: MacroGraph,
    emit_probes: bool,
    *,
    unroll_layers: bool,
    module_refs: set[str],
) -> str:
    input_args = [t.name for t in phase_graph.inputs] or ["input_ids"]
    first_input_arg = input_args[0]
    fn_sig = ", ".join([*input_args, "weights", "states", "ctx"])
    lines = [
        f"def forward_{phase}({fn_sig}):",
        f'    """Auto-generated LightOps forward for {phase_graph.model_type} ({phase})."""',
    ]
    has_mhc = any(
        n.target_lightop in (
            "mhc4_pre",
            "mhc4_pre_norm_fp8_quant",
            "mhc4_post_expand",
            "mhc4_post_pre_norm_fp8_quant",
        )
        for n in phase_graph.nodes
    )
    names = ForwardNames(phase_graph)
    graph = names.for_emission(phase_graph)
    output_names = {t.name for t in graph.outputs}
    sections: list[tuple[str, int]] = []
    previous_section = None
    phase_arg = f"phase={phase!r}"
    fp8_twin: dict[str, tuple[str, str]] = {}
    mhc_mix: dict[tuple[int, str], tuple[str, str]] = {}
    # Map logical tensor name (before ForwardNames rename) -> emitted local name for stream join
    logical_to_local: dict[str, str] = {}
    for orig_n, ren_n in zip(phase_graph.nodes, graph.nodes, strict=True):
        for orig_t, ren_t in zip(orig_n.outputs, ren_n.outputs, strict=True):
            logical_to_local[orig_t.name] = ren_t.name

    in_aux_stream = False
    active_aux_token: str | None = None

    def emit(result: str | tuple[str, ...], operator: str, *args: str, label: str = "") -> None:
        module_refs.add(operator.partition(".")[0])
        lines.extend(_call(result, operator, *args, label=label).splitlines())

    def ensure_fp8(bf16_var: str) -> tuple[str, str]:
        if bf16_var in fp8_twin:
            return fp8_twin[bf16_var]
        a_fp8, a_sc = names.fresh(f"{bf16_var}_fp8"), names.fresh(f"{bf16_var}_scale")
        emit((a_fp8, a_sc), "lightops.ops.fp8_dynamic_quant", bf16_var, phase_arg)
        fp8_twin[bf16_var] = (a_fp8, a_sc)
        return a_fp8, a_sc

    def symm_out_kwarg(rows_expr: str, cols_expr: str, dtype_expr: str) -> str:
        module_refs.add("_rt")
        return f"out=_rt.symmetric_output_view(ctx, {rows_expr}, {cols_expr}, {dtype_expr})"

    def prepare_mhc_pre_args(
        node: IRNode,
        value_var: str,
        weights_tuple: tuple[str, ...],
        layer: int,
        tag: str,
        sinkhorn_iters: int,
        eps: float,
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        pm = names.auxiliary(node, "post_mix")
        cm = names.auxiliary(node, "combine_mix")
        fp8 = names.fresh(f"{value_var}_fp8")
        scale = names.fresh(f"{value_var}_scale")
        mhc_mix[(layer, tag)] = (pm, cm)
        fp8_twin[value_var] = (fp8, scale)
        base, fn, hc_scale, norm = weights_tuple[:4]
        args = (
            _weight(fn),
            _weight(hc_scale),
            _weight(base),
            _weight(norm),
            f"sinkhorn_iters={sinkhorn_iters}",
            f"norm_eps={eps}",
            "quantize_fp8=True",
            "workspace=ctx.workspace",
            phase_arg,
        )
        return (value_var, pm, cm, fp8, scale), args

    nodes = graph.nodes
    for node in nodes:
        op = node.target_lightop
        inputs = tuple(t.name for t in node.inputs)
        outputs = tuple(t.name for t in node.outputs)
        out_name = outputs[0] if outputs else "_"
        in_t = inputs[0] if inputs else ""

        # Close aux stream when leaving an aux-annotated branch
        wants_aux = node.attrs.get("exec_stream") == "aux"
        if in_aux_stream and not wants_aux:
            assert active_aux_token is not None
            emit("", "_rt.exit_aux_stream", active_aux_token)
            in_aux_stream = False

        path = node.attrs.get("module_path", "")
        if path != previous_section:
            lines.append("")
            sections.append((path, len(lines)))
            if path:
                heading = {"embedding": "Embedding", "output": "Output"}.get(path, path)
                lines.append("    # " + " ".join(heading.splitlines()))
            previous_section = path
        elif op in ("moe_topk_route", "fp8_grouped_gemm_contiguous", "fp8_grouped_gemm_masked"):
            lines.append("")

        # Enter aux stream at the start of an aux-annotated branch (quantize shared BF16 input on main stream first)
        if wants_aux and not in_aux_stream:
            fork_vars: list[str] = []
            if op == "fp8_block_gemm" and not node.attrs.get("pre_quantized", False) and in_t:
                a_fp8, a_sc = ensure_fp8(in_t)
                fork_vars.extend([a_fp8, a_sc])
            elif inputs:
                fork_vars.append(in_t)
            active_aux_token = names.auxiliary(node, "aux_stream")
            tup = "(" + ", ".join(fork_vars) + (",)" if len(fork_vars) == 1 else ")")
            emit(active_aux_token, "_rt.enter_aux_stream", "ctx", tup, phase_arg)
            in_aux_stream = True

        # Join aux stream before a join node consumes the auxiliary branch output
        if node.attrs.get("stream_join_aux") and active_aux_token is not None:
            join_logical = node.attrs.get("stream_join_tensor", "")
            join_local = logical_to_local.get(join_logical, inputs[-1])
            emit("", "_rt.join_aux_stream", active_aux_token, join_local)
            active_aux_token = None

        probe_value, probe_name = out_name, node.name

        # ------------------------------------------------------------------
        # Standard & Norm / Residual Ops
        # ------------------------------------------------------------------
        if op == "embedding":
            emit(
                out_name,
                "lightops.ops.embedding",
                in_t,
                _weight(node.weights[0]),
                phase_arg,
                label=node.name,
            )
            if has_mhc:
                lines.append(
                    f"    {out_name} = {out_name}.unsqueeze(1).expand(-1, 4, -1).contiguous()"
                )

        elif op == "mhc4_pre":
            layer = int(node.attrs.get("layer", 0))
            pm = names.auxiliary(node, "post_mix")
            cm = names.auxiliary(node, "combine_mix")
            mhc_mix[(layer, _subblock_tag(node.name, layer))] = (pm, cm)
            base, fn, hc_scale = node.weights[:3]
            emit(
                (out_name, pm, cm),
                "lightops.ops.mhc4_pre",
                in_t,
                _weight(fn),
                _weight(hc_scale),
                _weight(base),
                f"sinkhorn_iters={int(node.attrs.get('sinkhorn_iters', 20))}",
                "workspace=ctx.workspace",
                phase_arg,
                label=node.name,
            )

        elif op == "mhc4_pre_norm_fp8_quant":
            layer = int(node.attrs.get("layer", 0))
            pre_outs, args = prepare_mhc_pre_args(
                node,
                out_name,
                node.weights,
                layer,
                _subblock_tag(node.name, layer),
                int(node.attrs.get("sinkhorn_iters", 20)),
                float(node.attrs.get("eps", 1e-5)),
            )
            emit(pre_outs, "lightops.ops.mhc4_pre_norm_fp8_quant", in_t, *args, label=node.name)

        elif op == "mhc4_post_expand":
            layer = int(node.attrs.get("layer", 0))
            pm, cm = mhc_mix.get(
                (layer, _subblock_tag(node.name, layer)), ("_pm_missing", "_cm_missing")
            )
            emit(out_name, "lightops.ops.mhc4_post_expand", *inputs, pm, cm, phase_arg, label=node.name)

        elif op == "mhc4_post_pre_norm_fp8_quant":
            post_layer = int(node.attrs.get("post_layer", 0))
            post_name = str(node.attrs.get("post_node_name", node.name))
            pre_layer = int(node.attrs.get("pre_layer", post_layer))
            pre_name = str(node.attrs.get("pre_node_name", node.name))
            pm, cm = mhc_mix.get(
                (post_layer, _subblock_tag(post_name, post_layer)), ("_pm_missing", "_cm_missing")
            )
            res_var, next_norm_var = outputs[0], outputs[1]
            pre_outs, args = prepare_mhc_pre_args(
                node,
                next_norm_var,
                tuple(node.attrs["pre_weights"]),
                pre_layer,
                _subblock_tag(pre_name, pre_layer),
                int(node.attrs.get("pre_sinkhorn_iters", 20)),
                float(node.attrs.get("pre_eps", 1e-5)),
            )
            emit(
                (res_var, *pre_outs),
                "lightops.ops.mhc4_post_pre_norm_fp8_quant",
                *inputs,
                pm,
                cm,
                *args,
                label=f"{post_name} + {pre_name}",
            )
            probe_value = next_norm_var

        elif op == "rms_norm":
            norm_in = in_t
            is_final_norm = node.name == "final_norm"
            out_is_graph_output = out_name in output_names
            if is_final_norm and not out_is_graph_output and (phase == "prefill" or has_mhc or len(graph.outputs) == 1):
                norm_in = names.fresh("lm_head_in") if in_t in output_names else in_t
                emit(
                    norm_in,
                    "_rt.prepare_final_norm_input",
                    in_t,
                    "ctx",
                    f"is_prefill={phase == 'prefill'!r}",
                    f"has_mhc={has_mhc!r}",
                )
            elif is_final_norm and out_is_graph_output and has_mhc:
                norm_in = names.fresh("mhc_collapsed") if in_t in output_names else in_t
                emit(
                    norm_in,
                    "_rt.prepare_final_norm_input",
                    in_t,
                    "ctx",
                    "is_prefill=False",
                    "has_mhc=True",
                )
            emit(
                out_name,
                "lightops.ops.rms_norm",
                norm_in,
                _weight(node.weights[0]),
                f"eps={float(node.attrs.get('eps', 1e-5))}",
                phase_arg,
                label=node.name,
            )
            if is_final_norm and not out_is_graph_output:
                emit(
                    out_name,
                    "_rt.finalize_hidden_for_lm_head",
                    out_name,
                    "ctx",
                    f"is_prefill={phase == 'prefill'!r}",
                )

        elif op == "fused_rms_norm_fp8_quant":
            y_var, q_var, s_var = outputs[0], outputs[1], outputs[2]
            fp8_twin[y_var] = (q_var, s_var)
            emit(
                (y_var, q_var, s_var),
                "lightops.ops.fused_rms_norm_fp8_quant",
                in_t,
                _weight(node.weights[0]),
                f"eps={float(node.attrs.get('eps', 1e-5))}",
                phase_arg,
                label=node.name,
            )
            probe_value = y_var

        elif op == "layer_norm":
            bias_kw = (f"bias={_weight(node.weights[1])}",) if len(node.weights) > 1 else ()
            emit(
                out_name,
                "lightops.ops.layer_norm",
                in_t,
                _weight(node.weights[0]),
                *bias_kw,
                f"eps={float(node.attrs.get('eps', 1e-5))}",
                phase_arg,
                label=node.name,
            )

        elif op == "fp8_dynamic_quant":
            q_var, s_var = outputs[0], outputs[1]
            fp8_twin[in_t] = (q_var, s_var)
            emit((q_var, s_var), "lightops.ops.fp8_dynamic_quant", in_t, phase_arg, label=node.name)
            probe_value = q_var

        elif op == "rms_norm_gated":
            o_in, g_in = inputs[0], inputs[1]
            emit(
                out_name,
                "lightops.ops.rms_norm_gated",
                o_in,
                _weight(node.weights[0]),
                f"{g_in}.view_as({o_in})",
                f"eps={float(node.attrs.get('eps', 1e-5))}",
                phase_arg,
                label=node.name,
            )
            lines.append(f"    {out_name} = {out_name}.flatten(1)")

        elif op == "residual_add":
            extra = ()
            if node.attrs.get("use_symm_out"):
                extra = (symm_out_kwarg(f"{inputs[0]}.shape[0]", f"{inputs[0]}.shape[1]", f"{inputs[0]}.dtype"),)
            emit(out_name, "lightops.ops.residual_add", inputs[0], inputs[1], *extra, phase_arg, label=node.name)

        # ------------------------------------------------------------------
        # Linear / GEMM / Activation / Structural View Ops
        # ------------------------------------------------------------------
        elif op == "concat_last":
            emit(out_name, "_rt.concat_last", *inputs, label=node.name)

        elif op == "bf16_gemm":
            if len(outputs) > 1:
                packed_key = str(node.attrs["packed_weight_key"])
                splits_key = str(node.attrs["packed_splits_meta_key"])
                fused_var = names.auxiliary(node, "fused_proj")
                emit(fused_var, "lightops.ops.bf16_gemm", in_t, _weight(packed_key), phase_arg, label=node.name)
                emit(outputs, "_rt.split_last", fused_var, f"weights.meta[{splits_key!r}]")
                probe_value = fused_var
            else:
                gemm_in = in_t
                if node.name == "lm_head" and phase == "prefill" and in_t in output_names:
                    gemm_in = names.fresh("lm_head_in")
                    emit(gemm_in, "_rt.prefill_lm_head_input", in_t, "ctx")
                w_key = str(node.attrs["packed_weight_key"]) if node.attrs.get("horizontally_fused") else node.weights[0]
                extra = ()
                if node.attrs.get("use_symm_out"):
                    extra = (symm_out_kwarg(f"{gemm_in}.shape[0]", f"{_weight(w_key)}.shape[0]", f"{gemm_in}.dtype"),)
                emit(out_name, "lightops.ops.bf16_gemm", gemm_in, _weight(w_key), *extra, phase_arg, label=node.name)

        elif op == "fp8_block_gemm":
            w_key = str(node.attrs["packed_weight_key"]) if node.attrs.get("horizontally_fused") else node.weights[0]
            if len(node.weights) == 2 and not node.attrs.get("horizontally_fused") and w_key.endswith(".gate_proj.weight"):
                w_key = w_key.replace(".gate_proj.weight", ".w13.weight")
            if node.attrs.get("pre_quantized") and len(inputs) == 2:
                a_fp8, a_sc = inputs[0], inputs[1]
            else:
                a_fp8, a_sc = ensure_fp8(in_t)

            if len(outputs) > 1:
                splits_key = str(node.attrs["packed_splits_meta_key"])
                fused_var = names.auxiliary(node, "fused_proj")
                emit(
                    fused_var,
                    "lightops.ops.fp8_block_gemm",
                    a_fp8,
                    a_sc,
                    _weight(w_key),
                    _weight(f"{w_key}_scale_inv"),
                    phase_arg,
                    label=node.name,
                )
                emit(outputs, "_rt.split_last", fused_var, f"weights.meta[{splits_key!r}]")
                probe_value = fused_var
            else:
                extra = ()
                if node.attrs.get("use_symm_out"):
                    extra = (
                        symm_out_kwarg(
                            f"{a_fp8}.shape[0]",
                            f"{_weight(w_key)}.shape[0]",
                            f"ctx.symm_buf.dtype if ctx.symm_buf is not None else {a_fp8}.dtype",
                        ),
                    )
                emit(
                    out_name,
                    "lightops.ops.fp8_block_gemm",
                    a_fp8,
                    a_sc,
                    _weight(w_key),
                    _weight(f"{w_key}_scale_inv"),
                    *extra,
                    phase_arg,
                    label=node.name,
                )

        elif op == "silu_and_mul":
            limit = node.attrs.get("swiglu_limit")
            kw = (f"swiglu_limit={float(limit)}",) if limit is not None else ()
            emit(out_name, "lightops.ops.silu_and_mul", in_t, *kw, phase_arg, label=node.name)

        elif op == "silu_and_mul_fp8_quant":
            masked_kw = (f"masked_m={inputs[1]}",) if len(inputs) >= 2 else ()
            if len(outputs) == 2:
                q_var, s_var = outputs[0], outputs[1]
                emit((q_var, s_var), "lightops.ops.silu_and_mul_fp8_quant", in_t, *masked_kw, phase_arg, label=node.name)
                probe_value = q_var
            else:
                fp8 = names.fresh(f"{out_name}_fp8")
                scale = names.fresh(f"{out_name}_scale")
                fp8_twin[out_name] = (fp8, scale)
                emit((fp8, scale), "lightops.ops.silu_and_mul_fp8_quant", in_t, *masked_kw, phase_arg, label=node.name)
                probe_value = fp8

        # ------------------------------------------------------------------
        # KDA Stateful Primitives
        # ------------------------------------------------------------------
        elif op == "causal_conv1d_prefill":
            layer = int(node.attrs.get("layer", 0))
            st = node.state_name or "kda_state"
            field = str(node.attrs.get("state_field", "conv_q_buffer"))
            conv_buf = names.auxiliary(node, "conv_buf")
            conv_idx = names.auxiliary(node, "conv_idx")
            conv_cu = names.auxiliary(node, "conv_cu")
            emit(
                (conv_buf, conv_idx, conv_cu),
                "_rt.bind_state",
                f"states[{st!r}]",
                repr(op),
                "ctx",
                f"layer={layer}",
                phase_arg,
                f"field={field!r}",
            )
            emit(
                out_name,
                "lightops.ops.causal_conv1d_prefill",
                in_t,
                _weight(node.weights[0]),
                f"conv_state={conv_buf}",
                f"cache_indices={conv_idx}",
                f"cu_seqlens={conv_cu}",
                f"apply_silu={bool(node.attrs.get('apply_silu', True))}",
                phase_arg,
                label=node.name,
            )

        elif op == "causal_conv1d_update":
            layer = int(node.attrs.get("layer", 0))
            st = node.state_name or "kda_state"
            field = str(node.attrs.get("state_field", "conv_q_buffer"))
            conv_buf = names.auxiliary(node, "conv_buf")
            conv_idx = names.auxiliary(node, "conv_idx")
            if phase == "verify":
                conv_steps = names.auxiliary(node, "conv_steps")
                emit(
                    (conv_buf, conv_idx, conv_steps),
                    "_rt.bind_state",
                    f"states[{st!r}]",
                    repr(op),
                    "ctx",
                    f"layer={layer}",
                    phase_arg,
                    f"field={field!r}",
                )
                emit(
                    out_name,
                    "_rt.causal_conv1d_verify",
                    in_t,
                    conv_buf,
                    _weight(node.weights[0]),
                    conv_idx,
                    conv_steps,
                    f"apply_silu={bool(node.attrs.get('apply_silu', True))}",
                    phase_arg,
                    label=node.name,
                )
            else:
                emit(
                    (conv_buf, conv_idx),
                    "_rt.bind_state",
                    f"states[{st!r}]",
                    repr(op),
                    "ctx",
                    f"layer={layer}",
                    phase_arg,
                    f"field={field!r}",
                )
                emit(
                    out_name,
                    "lightops.ops.causal_conv1d_update",
                    in_t,
                    conv_buf,
                    _weight(node.weights[0]),
                    conv_idx,
                    f"apply_silu={bool(node.attrs.get('apply_silu', True))}",
                    phase_arg,
                    label=node.name,
                )

        elif op in ("kda_chunk_prefill", "kda_recurrent_decode", "kda_replayssm_verify"):
            if node.attrs.get("minimal"):
                st_var = names.auxiliary(node, "state_view")
                layer_kw = (f"layer={int(node.attrs['layer'])}",) if "layer" in node.attrs else ("layer=None",)
                emit(st_var, "_rt.bind_state", f"states[{node.state_name!r}]", repr(op), "ctx", *layer_kw, phase_arg)
                emit(out_name, f"lightops.ops.{op}", in_t, f"state={st_var}", phase_arg, label=node.name)
            else:
                layer = int(node.attrs.get("layer", 0))
                st = node.state_name or "kda_state"
                q_c, k_c, v_c, a_in, b_in = inputs[:5]
                a_log_w, dt_bias_w = node.weights[0], node.weights[1]
                ssm_buf = names.auxiliary(node, "ssm_buf")
                ssm_idx = names.auxiliary(node, "ssm_idx")
                h_expr = f"{_weight(a_log_w)}.shape[0]"
                d_expr = f"{q_c}.shape[-1] // {h_expr}"
                if op == "kda_chunk_prefill":
                    emit(
                        (ssm_buf, ssm_idx),
                        "_rt.bind_state",
                        f"states[{st!r}]",
                        repr(op),
                        "ctx",
                        f"layer={layer}",
                        phase_arg,
                    )
                    emit(
                        out_name,
                        "lightops.ops.kda_chunk_prefill",
                        f"{q_c}.view({q_c}.shape[0], {h_expr}, {d_expr})",
                        f"{k_c}.view({k_c}.shape[0], {h_expr}, {d_expr})",
                        f"{v_c}.view({v_c}.shape[0], {h_expr}, {d_expr})",
                        f"{a_in}.view({a_in}.shape[0], {h_expr}, {d_expr})",
                        b_in,
                        _weight(a_log_w),
                        f"{_weight(dt_bias_w)}.view({h_expr}, {d_expr})",
                        ssm_buf,
                        ssm_idx,
                        phase_arg,
                        label=node.name,
                    )
                elif op == "kda_replayssm_verify":
                    ssm_acc = names.auxiliary(node, "ssm_acc")
                    ssm_steps = names.auxiliary(node, "ssm_steps")
                    emit(
                        (ssm_buf, ssm_idx, ssm_acc, ssm_steps),
                        "_rt.bind_state",
                        f"states[{st!r}]",
                        repr(op),
                        "ctx",
                        f"layer={layer}",
                        phase_arg,
                    )
                    b_expr = f"{ssm_idx}.shape[0]"
                    s_expr = f"({q_c}.shape[0] // {b_expr})"
                    emit(
                        out_name,
                        "lightops.ops.kda_replayssm_verify",
                        f"{q_c}.view({b_expr}, {s_expr}, {h_expr}, {d_expr})",
                        f"{k_c}.view({b_expr}, {s_expr}, {h_expr}, {d_expr})",
                        f"{v_c}.view({b_expr}, {s_expr}, {h_expr}, {d_expr})",
                        f"{a_in}.view({b_expr}, {s_expr}, {h_expr}, {d_expr})",
                        f"{b_in}.view({b_expr}, {s_expr}, {h_expr})",
                        _weight(a_log_w),
                        f"{_weight(dt_bias_w)}.view({h_expr}, {d_expr})",
                        ssm_buf,
                        ssm_idx,
                        f"accept_lens={ssm_acc}",
                        f"step_states={ssm_steps}",
                        phase_arg,
                        label=node.name,
                    )
                    lines.append(f"    {out_name} = {out_name}.view({q_c}.shape[0], {h_expr}, {d_expr})")
                else:
                    emit(
                        (ssm_buf, ssm_idx),
                        "_rt.bind_state",
                        f"states[{st!r}]",
                        repr(op),
                        "ctx",
                        f"layer={layer}",
                        phase_arg,
                    )
                    emit(
                        out_name,
                        "lightops.ops.kda_recurrent_decode",
                        f"{q_c}.view({q_c}.shape[0], {h_expr}, {d_expr})",
                        f"{k_c}.view({k_c}.shape[0], {h_expr}, {d_expr})",
                        f"{v_c}.view({v_c}.shape[0], {h_expr}, {d_expr})",
                        f"{a_in}.view({a_in}.shape[0], {h_expr}, {d_expr})",
                        b_in,
                        _weight(a_log_w),
                        f"{_weight(dt_bias_w)}.view({h_expr}, {d_expr})",
                        ssm_buf,
                        ssm_idx,
                        phase_arg,
                        label=node.name,
                    )

        # ------------------------------------------------------------------
        # DSA / Absorbed MLA Primitives
        # ------------------------------------------------------------------
        elif op == "indexer_rope_write_paged_kv":
            layer = int(node.attrs.get("layer", 0))
            st = node.state_name or "dsa_kv"
            idx_h = int(node.attrs.get("index_n_heads", 32))
            idx_d = int(node.attrs.get("index_head_dim", 128))
            q_idx_in, k_idx_in, kv_c_in = inputs[:3]
            idx_buf = names.auxiliary(node, "indexer_buf")
            kv_slots = names.auxiliary(node, "kv_slots")
            kv_buf = names.auxiliary(node, "kv_buf")
            emit(
                (idx_buf, kv_slots, kv_buf),
                "_rt.bind_state",
                f"states[{st!r}]",
                repr(op),
                "ctx",
                f"layer={layer}",
                phase_arg,
            )
            emit(
                out_name,
                "lightops.ops.indexer_rope_write_paged_kv",
                f"{q_idx_in}.view({q_idx_in}.shape[0], {idx_h}, {idx_d})",
                k_idx_in,
                "ctx.rope_cos",
                "ctx.rope_sin",
                "ctx.batch_meta.positions",
                idx_buf,
                kv_slots,
                f"kv_latent={kv_c_in}",
                f"kv_cache={kv_buf}",
                f"interleaved={bool(node.attrs.get('interleaved', True))}",
                phase_arg,
                label=node.name,
            )

        elif op == "dsa_indexer_topk":
            layer = int(node.attrs.get("layer", 0))
            st = node.state_name or "dsa_kv"
            q_rot_in, idx_w_in = inputs[0], inputs[1]
            idx_buf = names.auxiliary(node, "indexer_buf")
            bt_var = names.auxiliary(node, "block_table")
            sl_var = names.auxiliary(node, "seq_lens")
            emit(
                (idx_buf, bt_var, sl_var),
                "_rt.bind_state",
                f"states[{st!r}]",
                repr(op),
                "ctx",
                f"layer={layer}",
                phase_arg,
                f"t_len={q_rot_in}.shape[0]",
            )
            emit(
                out_name,
                "lightops.ops.dsa_indexer_topk",
                q_rot_in,
                idx_buf,
                idx_w_in,
                bt_var,
                sl_var,
                f"topk={int(node.attrs.get('index_topk', 2048))}",
                "workspace=ctx.workspace",
                phase_arg,
                label=node.name,
            )

        elif op == "bf16_head_gemm_nt":
            w_key = str(node.attrs.get("derived_weight") or node.weights[0])
            if node.attrs.get("reshape_input_3d"):
                x_expr = f"{in_t}.view({in_t}.shape[0], {_weight(w_key)}.shape[0], {_weight(w_key)}.shape[2]).contiguous()"
            else:
                x_expr = f"{in_t}.contiguous()"
            emit(
                out_name,
                "lightops.ops.bf16_head_gemm_nt",
                x_expr,
                _weight(w_key),
                phase_arg,
                label=node.name,
            )
            if node.attrs.get("flatten_output"):
                lines.append(f"    {out_name} = {out_name}.flatten(1)")

        elif op in ("dsa_sparse_mla_prefill", "dsa_sparse_mla_decode"):
            if node.attrs.get("minimal"):
                st_var = names.auxiliary(node, "state_view")
                layer_kw = (f"layer={int(node.attrs['layer'])}",) if "layer" in node.attrs else ("layer=None",)
                emit(st_var, "_rt.bind_state", f"states[{node.state_name!r}]", repr(op), "ctx", *layer_kw, phase_arg)
                emit(out_name, f"lightops.ops.{op}", in_t, f"state={st_var}", phase_arg, label=node.name)
            else:
                layer = int(node.attrs.get("layer", 0))
                st = node.state_name or "dsa_kv"
                q_abs_in, topk_in = inputs[0], inputs[1]
                qk_dim = int(node.attrs.get("qk_dim", 256))
                kv_buf = names.auxiliary(node, "kv_buf")
                emit(
                    kv_buf,
                    "_rt.bind_state",
                    f"states[{st!r}]",
                    repr(op),
                    "ctx",
                    f"layer={layer}",
                    phase_arg,
                )
                emit(
                    out_name,
                    f"lightops.ops.{op}",
                    q_abs_in,
                    kv_buf,
                    topk_in,
                    f"sm_scale=_rt.inv_sqrt({qk_dim})",
                    "workspace=ctx.workspace",
                    phase_arg,
                    label=node.name,
                )

        # ------------------------------------------------------------------
        # Standard GQA Attention Primitive
        # ------------------------------------------------------------------
        elif op == "gqa_attention":
            layer = int(node.attrs.get("layer", 0))
            st = node.state_name or "kv_cache"
            q_in, k_in, v_in = inputs[0], inputs[1], inputs[2]
            head_dim = int(node.attrs.get("head_dim", 64))
            k_buf = names.auxiliary(node, "k_buf")
            v_buf = names.auxiliary(node, "v_buf")
            kv_slots = names.auxiliary(node, "kv_slots")
            bt_var = names.auxiliary(node, "block_table")
            sl_var = names.auxiliary(node, "seq_lens")
            emit(
                (k_buf, v_buf, kv_slots, bt_var, sl_var),
                "_rt.bind_state",
                f"states[{st!r}]",
                repr(op),
                "ctx",
                f"layer={layer}",
                phase_arg,
            )
            emit(
                out_name,
                "lightops.ops.gqa_attention",
                f"{q_in}.view({q_in}.shape[0], -1, {head_dim})",
                f"{k_in}.view({k_in}.shape[0], -1, {head_dim})",
                f"{v_in}.view({v_in}.shape[0], -1, {head_dim})",
                "ctx.rope_cos",
                "ctx.rope_sin",
                "ctx.batch_meta.positions",
                k_buf,
                v_buf,
                kv_slots,
                bt_var,
                sl_var,
                f"interleaved_rope={bool(node.attrs.get('interleaved_rope', False))}",
                phase_arg,
                label=node.name,
            )
            lines.append(f"    {out_name} = {out_name}.flatten(1)")

        # ------------------------------------------------------------------
        # MoE Primitives (EP & TP)
        # ------------------------------------------------------------------
        elif op == "moe_topk_route":
            bias_kw = (f"bias={_weight(node.weights[0])}",) if node.weights else ()
            emit(
                outputs,
                "lightops.ops.moe_topk_route",
                in_t,
                *bias_kw,
                f"topk={int(node.attrs.get('topk', 8))}",
                f"routed_scaling_factor={float(node.attrs.get('routed_scaling_factor', 2.5))}",
                f"renormalize={bool(node.attrs.get('renormalize', True))}",
                phase_arg,
                label=node.name,
            )
            probe_value = outputs[0]

        elif op == "moe_masked_scatter_fp8":
            f_norm_in, topk_ids_in = inputs[0], inputs[1]
            a_fp8, a_sc = ensure_fp8(f_norm_in)
            n_exp = int(node.attrs.get("n_experts", 288))
            module_refs.add("_rt")
            emit(
                outputs,
                "lightops.ops.moe_masked_scatter_fp8",
                a_fp8,
                a_sc,
                topk_ids_in,
                str(n_exp),
                f"_rt.moe_masked_m_max({f_norm_in}.shape[0])",
                phase_arg,
                label=node.name,
            )
            probe_value = outputs[0]

        elif op == "moe_contiguous_permute_fp8":
            f_norm_in, topk_ids_in = inputs[0], inputs[1]
            a_fp8, a_sc = ensure_fp8(f_norm_in)
            n_exp = int(node.attrs.get("n_experts", 288))
            emit(
                outputs,
                "lightops.ops.moe_contiguous_permute_fp8",
                a_fp8,
                a_sc,
                topk_ids_in,
                str(n_exp),
                phase_arg,
                label=node.name,
            )
            probe_value = outputs[0]

        elif op == "fp8_grouped_gemm_masked":
            if len(inputs) == 3:
                a_fp8, a_sc, masked_m = inputs[0], inputs[1], inputs[2]
                w_key = node.weights[0]
                raw_s = f"{w_key}_scale_inv"
                packed_s = w_key.replace(".weight", ".sfb_packed")
                n_exp = int(node.attrs.get("n_experts", 288))
                module_refs.add("_rt")
                scale_expr = (
                    f"_rt.select_moe_scale({_weight(raw_s)}, weights.get({packed_s!r}), "
                    f"num_tokens={first_input_arg}.shape[0], topk={int(node.attrs.get('topk', 8))}, num_experts={n_exp})"
                )
                exp_m_expr = (
                    f"_rt.moe_expected_m({first_input_arg}.shape[0], {int(node.attrs.get('topk', 8))}, {n_exp})"
                )
                emit(
                    out_name,
                    "lightops.ops.fp8_grouped_gemm_masked",
                    a_fp8,
                    a_sc,
                    _weight(w_key),
                    scale_expr,
                    masked_m,
                    f"expected_m={exp_m_expr}",
                    phase_arg,
                    label=node.name,
                )
            else:
                emit(out_name, "lightops.ops.fp8_grouped_gemm_masked", *inputs, phase_arg, label=node.name)

        elif op == "fp8_grouped_gemm_contiguous":
            if len(inputs) == 3:
                a_fp8, a_sc, m_idx = inputs[0], inputs[1], inputs[2]
                w_key = node.weights[0]
                emit(
                    out_name,
                    "lightops.ops.fp8_grouped_gemm_contiguous",
                    a_fp8,
                    a_sc,
                    _weight(w_key),
                    _weight(f"{w_key}_scale_inv"),
                    m_idx,
                    phase_arg,
                    label=node.name,
                )
            else:
                emit(out_name, "lightops.ops.fp8_grouped_gemm_contiguous", *inputs, phase_arg, label=node.name)

        elif op == "moe_masked_combine":
            w2_out, topk_ids, topk_w, slot_pos = inputs[:4]
            extra_kw: list[str] = []
            if len(inputs) >= 5:
                extra_kw.append(f"shared_out={inputs[4]}")
            if node.attrs.get("use_symm_out"):
                extra_kw.append(symm_out_kwarg(f"{topk_ids}.shape[0]", f"{w2_out}.shape[-1]", f"{w2_out}.dtype"))
            emit(
                out_name,
                "lightops.ops.moe_masked_combine",
                w2_out,
                topk_ids,
                topk_w,
                slot_pos,
                *extra_kw,
                phase_arg,
                label=node.name,
            )

        elif op == "moe_fp8_w2_combine":
            act_fp8, act_sc, topk_ids, topk_w, slot_pos = inputs[:5]
            w_key = node.weights[0]
            extra_kw = []
            if len(inputs) >= 6:
                extra_kw.append(f"shared_out={inputs[5]}")
            if node.attrs.get("use_symm_out"):
                dtype_expr = f"{inputs[5]}.dtype" if len(inputs) >= 6 else "torch.bfloat16"
                if dtype_expr == "torch.bfloat16":
                    module_refs.add("torch")
                extra_kw.append(symm_out_kwarg(f"{topk_ids}.shape[0]", f"{_weight(w_key)}.shape[1]", dtype_expr))
            emit(
                out_name,
                "lightops.ops.moe_fp8_w2_combine",
                act_fp8,
                act_sc,
                _weight(w_key),
                _weight(f"{w_key}_scale_inv"),
                topk_ids,
                topk_w,
                slot_pos,
                *extra_kw,
                phase_arg,
                label=node.name,
            )

        elif op == "moe_contiguous_unpermute":
            w2_out, scatter_map, topk_w = inputs[:3]
            extra_kw = []
            if len(inputs) >= 4:
                extra_kw.append(f"shared_out={inputs[3]}")
            if node.attrs.get("use_symm_out"):
                dtype_expr = f"{inputs[3]}.dtype" if len(inputs) >= 4 else f"{w2_out}.dtype"
                cols_expr = f"{inputs[3]}.shape[-1]" if len(inputs) >= 4 else f"{w2_out}.shape[-1]"
                extra_kw.append(symm_out_kwarg(f"{scatter_map}.shape[0]", cols_expr, dtype_expr))
            emit(
                out_name,
                "lightops.ops.moe_contiguous_unpermute",
                w2_out,
                scatter_map,
                topk_w,
                *extra_kw,
                phase_arg,
                label=node.name,
            )

        elif op == "tp_allreduce":
            emit(
                out_name,
                "lightops.ops.tp_allreduce",
                in_t,
                "group=ctx.tp_group",
                "symm_buf=ctx.symm_buf",
                "symm_group_name=ctx.symm_group_name",
                "symm_hdl=ctx.symm_hdl",
                phase_arg,
                label=node.name,
            )
            if out_name == in_t:
                fp8_twin.pop(in_t, None)

        else:
            if node.state_name:
                st_var = names.auxiliary(node, "state_view")
                layer_kw = (f"layer={int(node.attrs['layer'])}",) if "layer" in node.attrs else ("layer=None",)
                emit(
                    st_var,
                    "_rt.bind_state",
                    f"states[{node.state_name!r}]",
                    repr(op),
                    "ctx",
                    *layer_kw,
                    phase_arg,
                )
                state = (f"state={st_var}",)
            else:
                state = ()
            emit(outputs, f"lightops.ops.{op}", *inputs, *state, phase_arg, label=node.name)

        if emit_probes and node.outputs:
            lines.append(f"    ctx.record_probe({probe_name!r}, {probe_value})")

    if in_aux_stream and active_aux_token is not None:
        emit("", "_rt.exit_aux_stream", active_aux_token)

    lines.append("    return " + ", ".join(t.name for t in graph.outputs))
    source = "\n".join(lines)
    return source if unroll_layers else fold_layer_loop(source, phase_graph, sections)


def generate_code(
    spec: ModelSpec,
    phase_graphs: dict[str, MacroGraph],
    workspace_bytes: int,
    *,
    emit_probes: bool = False,
    unroll_layers: bool = False,
    pass_log: PassExecutionLog | None = None,
    runtime_import: str = "from lightinfer.runtime import execution as _rt",
) -> CompiledModelArtifact:
    header = [
        f'"""Auto-generated by LightCompiler Macro-IR Compiler for {spec.model_type}.',
        f"Target ISA: lightops.ops.* exclusively | Static Workspace: {workspace_bytes // (1024 * 1024)} MiB",
        '"""',
        "",
        "import lightops",
    ]
    module_refs: set[str] = set()
    body = [
        _emit_phase_fn(phase, g, emit_probes, unroll_layers=unroll_layers, module_refs=module_refs)
        for phase, g in phase_graphs.items()
    ]
    if "torch" in module_refs:
        header.append("import torch")
    if "_rt" in module_refs and runtime_import:
        header.append(runtime_import)
    source = "\n\n\n".join(["\n".join(header), *body]) + "\n"
    return CompiledModelArtifact(
        model_type=spec.model_type,
        phase_graphs=phase_graphs,
        workspace_bytes=workspace_bytes,
        forward_source=source,
        pass_log=pass_log,
    )
