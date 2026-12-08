"""FusionPass: Data-driven longest-match-first subgraph fusion with explicit user controls.

Reads centralized fusion rules from `lightops.ops.list_fusion_rules()` and honors:
1. `FusionConfig.force_fusions`   — explicit user-forced node groups (strictly validated)
2. `FusionConfig.disable_fusions` — rule blacklist (["*"] disables all auto fusions)
3. `FusionConfig.only_fusions`    — rule whitelist (if set)
4. `FusionConfig.no_fuse_nodes`   — fnmatch glob patterns (plus per-node `attrs["no_fuse"]`)
5. Multi-output / preserve-intermediate support (e.g. mhc4_post_pre_norm_fp8_quant,
   fused_rms_norm_fp8_quant) and MoE shared-residual absorption (moe_combine_shared_residual).
"""

from __future__ import annotations

from collections import Counter

import lightops

from lightcompiler.config import CompileConfig
from lightcompiler.ir import IRNode, MacroGraph
from lightcompiler.passes.common import count_tensor_uses, is_node_protected, is_rule_enabled
from lightcompiler.passes.manager import register_rule


def _is_contiguous_chain_safe(
    slice_nodes: list[IRNode],
    tensor_uses: Counter[str],
    *,
    preserve_intermediate_outputs: bool = False,
) -> bool:
    """Verify consecutive nodes are connected; allow extra consumers only when preserved."""
    for idx in range(len(slice_nodes) - 1):
        cur_outs = {t.name for t in slice_nodes[idx].outputs}
        nxt_ins = {t.name for t in slice_nodes[idx + 1].inputs}
        if not (cur_outs & nxt_ins):
            return False
        if not preserve_intermediate_outputs:
            for tname in cur_outs:
                if tensor_uses[tname] != 1:
                    return False
    return True


def _merge_nodes(
    slice_nodes: list[IRNode],
    target_op: str,
    *,
    preserve_intermediate_outputs: bool = False,
) -> IRNode:
    merged_weights: list[str] = []
    merged_attrs: dict[str, object] = {}
    for n in slice_nodes:
        merged_weights.extend(n.weights)
        merged_attrs.update(n.attrs)
    merged_attrs["fused_from"] = tuple(n.name for n in slice_nodes)

    # Specialized SSA wiring for multi-input / multi-output fusions
    if target_op == "mhc4_post_pre_norm_fp8_quant" and len(slice_nodes) == 2:
        post_node, pre_node = slice_nodes
        merged_attrs["post_layer"] = post_node.attrs.get("layer", 0)
        merged_attrs["post_node_name"] = post_node.name
        merged_attrs["pre_layer"] = pre_node.attrs.get("layer", 0)
        merged_attrs["pre_node_name"] = pre_node.name
        merged_attrs["pre_weights"] = pre_node.weights
        merged_attrs["pre_eps"] = pre_node.attrs.get("eps", 1e-5)
        merged_attrs["pre_sinkhorn_iters"] = pre_node.attrs.get("sinkhorn_iters", 20)
        merged_attrs["result_names"] = (
            post_node.attrs.get("result_name", "residual"),
            pre_node.attrs.get("result_name", "norm"),
        )
        # Keep destination section so exported forward headings remain clean and foldable
        if "module_path" in pre_node.attrs:
            merged_attrs["module_path"] = pre_node.attrs["module_path"]
        return IRNode(
            name=f"{post_node.name}__fused_{target_op}",
            semantic_op=target_op,
            inputs=post_node.inputs,
            outputs=(*post_node.outputs, *pre_node.outputs),
            weights=tuple(merged_weights),
            state_name=None,
            attrs=merged_attrs,
            target_lightop=target_op,
        )

    if target_op == "fused_rms_norm_fp8_quant" and len(slice_nodes) == 2:
        norm_node, quant_node = slice_nodes
        merged_attrs["result_names"] = (
            norm_node.attrs.get("result_name", "norm"),
            f"{norm_node.attrs.get('result_name', 'norm')}_fp8",
            f"{norm_node.attrs.get('result_name', 'norm')}_scale",
        )
        return IRNode(
            name=f"{norm_node.name}__fused_{target_op}",
            semantic_op=target_op,
            inputs=norm_node.inputs,
            outputs=(*norm_node.outputs, *quant_node.outputs),
            weights=tuple(merged_weights),
            state_name=None,
            attrs=merged_attrs,
            target_lightop=target_op,
        )

    if target_op == "silu_and_mul_fp8_quant" and len(slice_nodes) == 2:
        act_node, quant_node = slice_nodes
        base = str(act_node.attrs.get("result_name", "swiglu"))
        merged_attrs["result_names"] = (f"{base}_fp8", f"{base}_scale")
        return IRNode(
            name=f"{act_node.name}__fused_{target_op}",
            semantic_op=target_op,
            inputs=act_node.inputs,
            outputs=quant_node.outputs,
            weights=tuple(merged_weights),
            state_name=None,
            attrs=merged_attrs,
            target_lightop=target_op,
        )

    if target_op == "moe_fp8_w2_combine" and len(slice_nodes) == 2:
        w2_node, comb_node = slice_nodes
        # w2_node.inputs = (act_fp8, act_sc, masked_m)
        # comb_node.inputs = (w2_out, topk_indices, topk_weights, slot_pos [, shared_out])
        act_fp8, act_sc = w2_node.inputs[0], w2_node.inputs[1]
        comb_extra = comb_node.inputs[1:]  # (topk_indices, topk_weights, slot_pos [, shared_out])
        merged_attrs["result_name"] = comb_node.attrs.get("result_name", "routed_output")
        return IRNode(
            name=f"{w2_node.name}__fused_{target_op}",
            semantic_op=target_op,
            inputs=(act_fp8, act_sc, *comb_extra),
            outputs=comb_node.outputs,
            weights=w2_node.weights,
            state_name=None,
            attrs=merged_attrs,
            target_lightop=target_op,
        )

    # Default contiguous chain merge: collect all external inputs from the slice
    internal_outs: set[str] = set()
    external_inputs = []
    seen_ins: set[str] = set()
    for idx, n in enumerate(slice_nodes):
        for t in n.inputs:
            if t.name not in internal_outs and t.name not in seen_ins:
                external_inputs.append(t)
                seen_ins.add(t.name)
        if idx < len(slice_nodes) - 1:
            for t in n.outputs:
                internal_outs.add(t.name)

    if preserve_intermediate_outputs:
        outputs = tuple(t for n in slice_nodes for t in n.outputs)
    else:
        outputs = slice_nodes[-1].outputs

    return IRNode(
        name=f"{slice_nodes[0].name}__fused_{target_op}",
        semantic_op=target_op,
        inputs=tuple(external_inputs),
        outputs=outputs,
        weights=tuple(merged_weights),
        state_name=next((n.state_name for n in slice_nodes if n.state_name), None),
        attrs=merged_attrs,
        target_lightop=target_op,
    )


def _absorb_moe_shared_residual(nodes: list[IRNode], cfg: CompileConfig) -> list[IRNode]:
    """Fuse `(moe_masked_combine | moe_fp8_w2_combine | moe_contiguous_unpermute) + residual_add`
    by passing `shared_out` directly into the combine op (`moe_combine_shared_residual`)."""
    if not is_rule_enabled("moe_combine_shared_residual", cfg):
        return nodes

    combine_ops = frozenset({"moe_masked_combine", "moe_fp8_w2_combine", "moe_contiguous_unpermute"})
    uses = Counter(t.name for n in nodes for t in n.inputs)
    out_nodes: list[IRNode] = []
    i = 0
    while i < len(nodes):
        cur = nodes[i]
        if (
            i + 1 < len(nodes)
            and cur.target_lightop in combine_ops
            and not cur.attrs.get("has_shared_out", False)
            and not is_node_protected(cur, cfg)
        ):
            nxt = nodes[i + 1]
            if (
                nxt.target_lightop == "residual_add"
                and not is_node_protected(nxt, cfg)
                and len(cur.outputs) == 1
                and uses[cur.outputs[0].name] == 1
                and len(nxt.inputs) == 2
                and cur.outputs[0].name in (nxt.inputs[0].name, nxt.inputs[1].name)
            ):
                shared_t = nxt.inputs[1] if nxt.inputs[0].name == cur.outputs[0].name else nxt.inputs[0]
                merged_attrs = dict(cur.attrs)
                merged_attrs["has_shared_out"] = True
                merged_attrs["result_name"] = nxt.attrs.get("result_name", "experts_output")
                merged_attrs["role"] = nxt.attrs.get("role", cur.attrs.get("role"))
                merged_attrs["fused_from"] = (cur.name, nxt.name)
                out_nodes.append(
                    IRNode(
                        name=cur.name,
                        semantic_op=cur.semantic_op,
                        inputs=(*cur.inputs, shared_t),
                        outputs=nxt.outputs,
                        weights=cur.weights,
                        state_name=cur.state_name,
                        attrs=merged_attrs,
                        target_lightop=cur.target_lightop,
                    )
                )
                i += 2
                continue
        out_nodes.append(cur)
        i += 1
    return out_nodes


@register_rule(
    name="lightops_fusion_pass",
    stage="fusion",
    required=True,
    description="Data-driven longest-match-first LightOps FusionRule matching + shared-residual absorption",
)
def apply_fusion_pass(graph: MacroGraph, cfg: CompileConfig, phase: str) -> MacroGraph:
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
        if any(is_node_protected(n, cfg) for n in slice_nodes):
            raise ValueError(
                f"force_fusions conflicts with no_fuse protection on nodes {fspec.nodes}"
            )
        fused = _merge_nodes(slice_nodes, fspec.target)
        fused.attrs["no_fuse"] = True  # Lock forced group from further automatic rewriting
        nodes = nodes[:found_idx] + [fused] + nodes[found_idx + k :]

    # ------------------------------------------------------------------
    # Step B: Automatic longest-match-first rules from LightOps registry (fixed-point)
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

        for _round in range(4):
            changed = False
            for rule in active_rules:
                temp_graph = MacroGraph(
                    model_type=graph.model_type,
                    hidden_size=graph.hidden_size,
                    vocab_size=graph.vocab_size,
                    inputs=list(graph.inputs),
                    nodes=nodes,
                    outputs=graph.outputs,
                )
                tensor_uses = count_tensor_uses(temp_graph)
                k = len(rule.pattern)
                out_nodes: list[IRNode] = []
                i = 0
                while i < len(nodes):
                    if i + k <= len(nodes):
                        window = nodes[i : i + k]
                        ops_seq = tuple(n.target_lightop or n.semantic_op for n in window)
                        if (
                            ops_seq == rule.pattern
                            and not any(is_node_protected(n, cfg) for n in window)
                            and _is_contiguous_chain_safe(
                                window,
                                tensor_uses,
                                preserve_intermediate_outputs=rule.preserve_intermediate_outputs,
                            )
                            and (rule.can_fuse is None or rule.can_fuse(window, cfg))
                        ):
                            out_nodes.append(
                                _merge_nodes(
                                    window,
                                    rule.target,
                                    preserve_intermediate_outputs=rule.preserve_intermediate_outputs,
                                )
                            )
                            i += k
                            changed = True
                            continue
                    out_nodes.append(nodes[i])
                    i += 1
                nodes = out_nodes

            # Absorb shared expert residual into MoE combine ops
            new_nodes = _absorb_moe_shared_residual(nodes, cfg)
            if len(new_nodes) != len(nodes):
                changed = True
            nodes = new_nodes
            if not changed:
                break

    return MacroGraph(
        model_type=graph.model_type,
        hidden_size=graph.hidden_size,
        vocab_size=graph.vocab_size,
        inputs=list(graph.inputs),
        nodes=nodes,
        outputs=graph.outputs,
        _counter=graph._counter,
    )
