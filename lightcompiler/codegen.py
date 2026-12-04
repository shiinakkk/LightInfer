"""Pass 4: Executable Multi-Phase Python Codegen (with --dump-generated Escape Hatch).

Auto-generates runnable `forward_prefill`, `forward_decode`, and `forward_verify`
functions directly from lowered + fused MacroGraphs targeting `lightops.ops.*`.
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from lightcompiler.ir import IRNode, MacroGraph
from lightcompiler.specs.base import ModelSpec


@dataclass(frozen=True)
class CompiledModelArtifact:
    model_type: str
    phase_graphs: dict[str, MacroGraph]
    workspace_bytes: int
    forward_source: str

    def dump(self, output_dir: str | Path | None = None) -> Path:
        if output_dir is None:
            from lightinfer.compiled import COMPILED_MODELS_DIR

            out = COMPILED_MODELS_DIR
        else:
            out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"generated_{self.model_type}_forward.py"
        path.write_text(self.forward_source, encoding="utf-8")
        return path

    def compile_module(self) -> types.ModuleType:
        """Compile generated Python source into an executable in-memory module."""
        mod = types.ModuleType(f"lightinfer.compiled.generated_{self.model_type}_forward")
        exec(compile(self.forward_source, f"<generated_{self.model_type}_forward>", "exec"), mod.__dict__)
        return mod

    def get_phase_fn(self, phase: str) -> Callable:
        mod = self.compile_module()
        return getattr(mod, f"forward_{phase}")


def _subblock_tag(node_name: str, layer: int) -> str:
    return "attn" if "attn" in node_name else ("ffn" if "ffn" in node_name else f"sub_{layer}")


def _emit_phase_fn(phase: str, graph: MacroGraph, emit_probes: bool) -> str:
    lines = [
        f"def forward_{phase}(input_ids, weights, states, ctx):",
        f'    """Auto-generated flat LightOps ISA execution graph for {graph.model_type} ({phase})."""',
    ]

    has_mhc = any(
        n.target_lightop in ("mhc4_pre_norm_fp8_quant", "mhc4_pre", "mhc4_post_expand")
        for n in graph.nodes
    )
    # Track FP8 quantized twin tensors & mHC mix tensors produced by upstream nodes
    fp8_twin: dict[str, tuple[str, str]] = {}
    mhc_mix: dict[tuple[int, str], tuple[str, str]] = {}
    # Track MoE routing tensors per layer prefix so expanded MoE nodes chain cleanly
    moe_route_state: dict[int, tuple[str, str, str, str]] = {}  # layer -> (inp_name, tw_name, ti_name, sh_future)
    skip_nodes: set[int] = set()

    nodes = graph.nodes
    for idx, node in enumerate(nodes):
        if idx in skip_nodes:
            continue
        op = node.target_lightop
        out_name = node.outputs[0].name if node.outputs else "_"

        if op == "embedding":
            w_key = node.weights[0]
            lines.append(
                f"    {out_name} = lightops.ops.embedding({node.inputs[0].name}, weights['{w_key}'], phase='{phase}')  # {node.name}"
            )
            if has_mhc:
                lines.append(f"    {out_name} = {out_name}.unsqueeze(1).expand(-1, 4, -1).contiguous()")

        elif op == "mhc4_pre_norm_fp8_quant":
            layer = int(node.attrs.get("layer", 0))
            sub = _subblock_tag(node.name, layer)
            hc_base, hc_fn, hc_scale, norm_w = node.weights[0], node.weights[1], node.weights[2], node.weights[3]
            pm, cm = f"_pm_l{layer}_{sub}", f"_cm_l{layer}_{sub}"
            fp8_v, sc_v = f"_fp8_{out_name}", f"_sc_{out_name}"
            mhc_mix[(layer, sub)] = (pm, cm)
            fp8_twin[out_name] = (fp8_v, sc_v)
            iters = int(node.attrs.get("sinkhorn_iters", 20))
            eps = float(node.attrs.get("eps", 1e-5))
            lines.append(
                f"    {out_name}, {pm}, {cm}, {fp8_v}, {sc_v} = lightops.ops.mhc4_pre_norm_fp8_quant("
                f"{node.inputs[0].name}, weights['{hc_fn}'], weights['{hc_scale}'], weights['{hc_base}'], "
                f"weights['{norm_w}'], sinkhorn_iters={iters}, norm_eps={eps}, quantize_fp8=True, "
                f"workspace=ctx.workspace, phase='{phase}')  # {node.name}"
            )

        elif op == "mhc4_post_expand":
            layer = int(node.attrs.get("layer", 0))
            sub = _subblock_tag(node.name, layer)
            pm, cm = mhc_mix.get((layer, sub), ("_pm_missing", "_cm_missing"))
            # Generic cross-boundary fusion: mhc4_post_expand (sublayer i) + mhc4_pre_norm_fp8_quant (sublayer i+1)
            if (
                idx + 1 < len(nodes)
                and nodes[idx + 1].target_lightop == "mhc4_pre_norm_fp8_quant"
                and nodes[idx + 1].inputs
                and nodes[idx + 1].inputs[0].name == out_name
            ):
                nxt = nodes[idx + 1]
                n_layer = int(nxt.attrs.get("layer", 0))
                n_sub = _subblock_tag(nxt.name, n_layer)
                n_out = nxt.outputs[0].name
                hc_base, hc_fn, hc_scale, norm_w = nxt.weights[0], nxt.weights[1], nxt.weights[2], nxt.weights[3]
                n_pm, n_cm = f"_pm_l{n_layer}_{n_sub}", f"_cm_l{n_layer}_{n_sub}"
                n_fp8, n_sc = f"_fp8_{n_out}", f"_sc_{n_out}"
                mhc_mix[(n_layer, n_sub)] = (n_pm, n_cm)
                fp8_twin[n_out] = (n_fp8, n_sc)
                iters = int(nxt.attrs.get("sinkhorn_iters", 20))
                eps = float(nxt.attrs.get("eps", 1e-5))
                lines.append(
                    f"    {out_name}, {n_out}, {n_pm}, {n_cm}, {n_fp8}, {n_sc} = "
                    f"lightops.ops.mhc4_post_pre_norm_fp8_quant("
                    f"{node.inputs[0].name}, {node.inputs[1].name}, {pm}, {cm}, "
                    f"weights['{hc_fn}'], weights['{hc_scale}'], weights['{hc_base}'], weights['{norm_w}'], "
                    f"sinkhorn_iters={iters}, norm_eps={eps}, quantize_fp8=True, "
                    f"workspace=ctx.workspace, phase='{phase}')  # {node.name} + {nxt.name}"
                )
                skip_nodes.add(idx + 1)
            else:
                lines.append(
                    f"    {out_name} = lightops.ops.mhc4_post_expand("
                    f"{node.inputs[0].name}, {node.inputs[1].name}, {pm}, {cm}, phase='{phase}')  # {node.name}"
                )

        elif op == "rms_norm":
            w_key = node.weights[0]
            eps = float(node.attrs.get("eps", 1e-5))
            in_t = node.inputs[0].name
            if node.name == "final_norm" and has_mhc:
                lines.append(f"    {in_t} = {in_t}.sum(dim=1) if {in_t}.ndim == 3 else {in_t}")
            lines.append(
                f"    {out_name} = lightops.ops.rms_norm({in_t}, weights['{w_key}'], eps={eps}, phase='{phase}')  # {node.name}"
            )

        elif op in ("kda_chunk_prefill", "kda_recurrent_decode", "kda_replayssm_verify"):
            layer = int(node.attrs.get("layer", 0))
            lines.append(
                f"    {out_name} = _rt.run_kda_attention({node.inputs[0].name}, weights, states['kda_state'], ctx, "
                f"layer={layer}, kda_op=lightops.ops.{op}, phase='{phase}')  # {node.name}"
            )

        elif op in ("dsa_sparse_mla_prefill", "dsa_sparse_mla_decode"):
            layer = int(node.attrs.get("layer", 0))
            in_t = node.inputs[0].name
            topk = int(node.attrs.get("index_topk", 2048))
            fp8_args = (
                f", h_fp8={fp8_twin[in_t][0]}, h_scale={fp8_twin[in_t][1]}"
                if in_t in fp8_twin
                else ""
            )
            lines.append(
                f"    {out_name} = _rt.run_dsa_attention({in_t}, weights, states['dsa_kv'], ctx, "
                f"layer={layer}, mla_op=lightops.ops.{op}, phase='{phase}', index_topk={topk}{fp8_args})  # {node.name}"
            )

        elif op == "fp8_block_gemm":
            in_t = node.inputs[0].name
            # Dense W13 has 2 weight keys (gate_proj, up_proj) pre-packed as mlp.w13.weight
            if len(node.weights) == 2 and node.weights[0].endswith(".gate_proj.weight"):
                w_key = node.weights[0].replace(".gate_proj.weight", ".w13.weight")
            else:
                w_key = node.weights[0]
            s_key = f"{w_key}_scale_inv"
            if in_t in fp8_twin:
                a_fp8, a_sc = fp8_twin[in_t]
            else:
                a_fp8, a_sc = f"_q_{in_t}", f"_qs_{in_t}"
                lines.append(f"    {a_fp8}, {a_sc} = _rt.quant_fp8_1x128({in_t})")
            out_arg = ""
            if (
                idx + 1 < len(nodes)
                and nodes[idx + 1].target_lightop == "tp_allreduce"
                and nodes[idx + 1].inputs
                and nodes[idx + 1].inputs[0].name == out_name
            ):
                out_arg = f", out=_rt._symm_out(ctx, {a_fp8}.shape[0], weights['{w_key}'].shape[0], ctx.symm_buf.dtype if ctx.symm_buf is not None else {a_fp8}.dtype)"
            lines.append(
                f"    {out_name} = lightops.ops.fp8_block_gemm({a_fp8}, {a_sc}, weights['{w_key}'], weights['{s_key}']{out_arg}, phase='{phase}')  # {node.name}"
            )

        elif op == "silu_and_mul_fp8_quant":
            in_t = node.inputs[0].name
            fp8_v, sc_v = f"_fp8_{out_name}", f"_sc_{out_name}"
            fp8_twin[out_name] = (fp8_v, sc_v)
            lines.append(
                f"    {fp8_v}, {sc_v} = lightops.ops.silu_and_mul_fp8_quant({in_t}, phase='{phase}')  # {node.name}"
            )

        elif op == "bf16_gemm":
            w_key = node.weights[0]
            lines.append(
                f"    {out_name} = lightops.ops.bf16_gemm({node.inputs[0].name}, weights['{w_key}'], phase='{phase}')  # {node.name}"
            )

        elif op == "moe_topk_route":
            layer = int(node.attrs.get("layer", 0))
            in_t = node.inputs[0].name
            gate_w = node.weights[0]
            bias_k = gate_w.replace(".weight", ".e_score_correction_bias")
            topk = int(node.attrs.get("topk", 8))
            scale = float(node.attrs.get("routed_scaling_factor", 2.5))
            rl_v = f"_rl_l{layer}"
            tw_v, ti_v = f"_tw_l{layer}", f"_ti_l{layer}"
            sh_v = f"_sh_l{layer}"
            moe_route_state[layer] = (in_t, tw_v, ti_v, sh_v)
            fp8_args = (
                f", h_fp8={fp8_twin[in_t][0]}, h_scale={fp8_twin[in_t][1]}"
                if in_t in fp8_twin
                else ""
            )
            lines.append(
                f"    {sh_v} = _rt.launch_shared_expert_async({in_t}, weights, layer={layer}, phase='{phase}', ctx=ctx{fp8_args})"
            )
            lines.append(
                f"    {rl_v} = lightops.ops.bf16_gemm({in_t}, weights['{gate_w}'], phase='{phase}')"
            )
            lines.append(
                f"    {tw_v}, {ti_v} = lightops.ops.moe_topk_route({rl_v}, bias=weights['{bias_k}'], "
                f"topk={topk}, routed_scaling_factor={scale}, renormalize=True, phase='{phase}')  # {node.name}"
            )

        elif op in ("fp8_grouped_gemm_contiguous", "fp8_grouped_gemm_masked") and node.name.endswith("_w13"):
            layer = int(node.attrs.get("layer", 0))
            in_t, tw_v, ti_v, sh_v = moe_route_state[layer]
            n_exp = int(node.attrs.get("n_experts", 288))
            # Fold the immediately following silu_and_mul_fp8_quant and _w2 nodes of this MoE block
            final_out = out_name
            if (
                idx + 2 < len(nodes)
                and nodes[idx + 1].target_lightop == "silu_and_mul_fp8_quant"
                and nodes[idx + 2].name.endswith("_w2")
            ):
                final_out = nodes[idx + 2].outputs[0].name
                skip_nodes.add(idx + 1)
                skip_nodes.add(idx + 2)
            fp8_args = (
                f", h_fp8={fp8_twin[in_t][0]}, h_scale={fp8_twin[in_t][1]}"
                if in_t in fp8_twin
                else ""
            )
            lines.append(
                f"    {final_out} = _rt.run_moe_w13_act_w2_shared({in_t}, {tw_v}, {ti_v}, weights, "
                f"layer={layer}, grouped_op=lightops.ops.{op}, phase='{phase}', n_experts={n_exp}, ctx=ctx, shared_future={sh_v}{fp8_args})  # {node.name}"
            )

        elif op == "tp_allreduce":
            lines.append(
                f"    {out_name} = lightops.ops.tp_allreduce({node.inputs[0].name}, group=ctx.tp_group, "
                f"symm_buf=ctx.symm_buf, symm_group_name=ctx.symm_group_name, symm_hdl=ctx.symm_hdl, phase='{phase}')  # {node.name}"
            )

        else:
            in_args = ", ".join(t.name for t in node.inputs)
            out_lhs = ", ".join(t.name for t in node.outputs)
            state_arg = f", state=states['{node.state_name}']" if node.state_name else ""
            lines.append(
                f"    {out_lhs} = lightops.ops.{op}({in_args}{state_arg}, phase='{phase}')  # {node.name}"
            )

        if emit_probes and node.outputs:
            t0 = node.outputs[0].name
            lines.append(f"    ctx.record_probe('{node.name}', {t0})")

    out_ret = ", ".join(t.name for t in graph.outputs)
    lines.append(f"    return {out_ret}")
    return "\n".join(lines)


def generate_code(
    spec: ModelSpec,
    phase_graphs: dict[str, MacroGraph],
    workspace_bytes: int,
    *,
    emit_probes: bool = False,
) -> CompiledModelArtifact:
    header = [
        f'"""Auto-generated by LightInfer Macro-IR Compiler for {spec.model_type}.',
        f"Target ISA: lightops.ops.* exclusively | Static Workspace: {workspace_bytes // (1024*1024)} MiB",
        '"""',
        "",
        "import lightops",
        "from lightinfer.runtime import ops_bridge as _rt",
        "",
    ]
    body = [_emit_phase_fn(phase, g, emit_probes) for phase, g in phase_graphs.items()]
    source = "\n".join(header) + "\n\n\n".join(body) + "\n"
    return CompiledModelArtifact(
        model_type=spec.model_type,
        phase_graphs=phase_graphs,
        workspace_bytes=workspace_bytes,
        forward_source=source,
    )
