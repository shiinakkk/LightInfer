"""HorizontalGemmFusionPass: Merge sibling Linear projections sharing the same input.

Rule name: "horizontal_gemm_fusion" (disable via FusionConfig(disable_fusions=["horizontal_gemm_fusion"])).

Handles two general patterns across any architecture (KDA, GQA, Dense SwiGLU, Shared MoE):
1. Fused-concat siblings (e.g. gate_proj + up_proj -> concat_last):
   Replaces [linear(x, w1), linear(x, w2), concat_last] with one packed linear(x, w13).
2. Multi-output split siblings (e.g. KDA q/k/v/f_a/g_a/b, GQA q/k/v):
   Replaces N sibling linear(x, wi) with one packed linear(x, packed_w) producing N split outputs.
"""

from __future__ import annotations

from lightcompiler.config import CompileConfig
from lightcompiler.ir import IRNode, MacroGraph
from lightcompiler.passes.common import count_tensor_uses, is_node_protected, is_rule_enabled
from lightcompiler.passes.manager import register_rule

RULE_NAME = "horizontal_gemm_fusion"


def _can_group(a: IRNode, b: IRNode, cfg: CompileConfig) -> bool:
    if a.semantic_op != "linear" or b.semantic_op != "linear":
        return False
    if is_node_protected(a, cfg) or is_node_protected(b, cfg):
        return False
    if a.inputs != b.inputs:
        return False
    if a.attrs.get("weight_quant") != b.attrs.get("weight_quant"):
        return False
    if a.attrs.get("module_path") != b.attrs.get("module_path"):
        return False
    if a.attrs.get("branch") != b.attrs.get("branch"):
        return False
    ga = a.attrs.get("horizontal_group")
    gb = b.attrs.get("horizontal_group")
    return ga is not None and ga == gb


@register_rule(
    name=RULE_NAME,
    stage="pre_parallel",
    priority=80,
    description="Merge sibling same-input Linear projections (qkvfgb, qkv, w13)",
)
def apply_horizontal_gemm_fusion(graph: MacroGraph, cfg: CompileConfig) -> MacroGraph:
    if not is_rule_enabled(RULE_NAME, cfg):
        return graph

    tensor_uses = count_tensor_uses(graph)
    nodes = list(graph.nodes)
    consumed: set[int] = set()
    out_nodes: list[IRNode] = []

    i = 0
    while i < len(nodes):
        if i in consumed:
            i += 1
            continue
        node = nodes[i]
        if (
            node.semantic_op == "linear"
            and node.attrs.get("horizontal_group") is not None
            and not is_node_protected(node, cfg)
        ):
            # Gather all sibling linear nodes in this horizontal group sharing the same input
            group_indices = [i]
            j = i + 1
            while j < len(nodes):
                if j not in consumed and _can_group(node, nodes[j], cfg):
                    group_indices.append(j)
                j += 1

            if len(group_indices) >= 2:
                group = [nodes[idx] for idx in group_indices]
                for idx in group_indices:
                    consumed.add(idx)

                packed_key = group[0].attrs.get("packed_weight_key")
                splits_meta_key = group[0].attrs.get("packed_splits_meta_key")
                source_weights = tuple(w for n in group for w in n.weights)
                total_out_dim = sum(
                    int(n.outputs[0].shape[-1]) for n in group if isinstance(n.outputs[0].shape[-1], int)
                )
                split_sizes = tuple(
                    int(n.outputs[0].shape[-1]) for n in group if isinstance(n.outputs[0].shape[-1], int)
                )

                # Pattern 1: All sibling outputs feed exclusively into an immediate concat_last
                last_idx = group_indices[-1]
                next_idx = last_idx + 1
                group_out_names = tuple(n.outputs[0].name for n in group)
                if (
                    group[0].attrs.get("fuse_cat_output", False)
                    and next_idx < len(nodes)
                    and next_idx not in consumed
                    and nodes[next_idx].semantic_op == "concat_last"
                    and tuple(t.name for t in nodes[next_idx].inputs) == group_out_names
                    and all(tensor_uses[name] == 1 for name in group_out_names)
                ):
                    cat_node = nodes[next_idx]
                    consumed.add(next_idx)
                    merged_attrs = dict(group[0].attrs)
                    merged_attrs.pop("horizontal_group", None)
                    merged_attrs.pop("fuse_cat_output", None)
                    merged_attrs["horizontally_fused"] = True
                    merged_attrs["packed_weight_key"] = packed_key
                    merged_attrs["source_weights"] = source_weights
                    merged_attrs["fused_from"] = tuple(n.name for n in (*group, cat_node))
                    merged_attrs["result_name"] = cat_node.attrs.get("result_name", "gate_up")
                    out_nodes.append(
                        IRNode(
                            name=cat_node.name,
                            semantic_op="linear",
                            inputs=group[0].inputs,
                            outputs=cat_node.outputs,
                            weights=source_weights,
                            attrs=merged_attrs,
                        )
                    )
                    i += 1
                    continue

                # Pattern 2: Multi-output horizontal projection (e.g. qkvfgb or qkv)
                merged_attrs = dict(group[0].attrs)
                merged_attrs.pop("horizontal_group", None)
                merged_attrs["horizontally_fused"] = True
                merged_attrs["packed_weight_key"] = packed_key
                merged_attrs["packed_splits_meta_key"] = splits_meta_key
                merged_attrs["source_weights"] = source_weights
                merged_attrs["horizontal_splits"] = split_sizes
                merged_attrs["fused_from"] = tuple(n.name for n in group)
                merged_attrs["result_names"] = tuple(
                    n.attrs.get("result_name", n.name) for n in group
                )
                merged_attrs.pop("result_name", None)
                out_nodes.append(
                    IRNode(
                        name=f"{group[0].name}__hgemm_{group[0].attrs['horizontal_group']}",
                        semantic_op="linear",
                        inputs=group[0].inputs,
                        outputs=tuple(n.outputs[0] for n in group),
                        weights=source_weights,
                        attrs=merged_attrs,
                    )
                )
                i += 1
                continue

        out_nodes.append(node)
        i += 1

    return MacroGraph(
        model_type=graph.model_type,
        hidden_size=graph.hidden_size,
        vocab_size=graph.vocab_size,
        inputs=list(graph.inputs),
        nodes=out_nodes,
        outputs=graph.outputs,
        _counter=graph._counter,
    )
