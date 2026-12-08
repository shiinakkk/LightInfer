"""Pass 1: 0-GPU Static Structure & Weight Verifier.

Audits a declarative ModelSpec against config.json + model.safetensors.index.json in <1s
without touching GPUs or loading checkpoint shards:
1. 100% weight key coverage (reports missing or unmapped keys, filtering optional vision/mtp scopes)
2. FP8 128x128 scale key pairing
3. TP sharding divisibility & FP8 block alignment invariants
4. Graph dataflow validity (every node input produced before use; declared states exist)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from lightcompiler.ir import MacroGraph
from lightcompiler.passes.core.parallelism import resolve_weight_shard
from lightcompiler.config import CompileConfig
from lightcompiler.frontend import ModelSpec


@dataclass
class VerificationReport:
    ok: bool
    num_expected_keys: int
    num_graph_nodes: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def verify_model_spec(
    spec: ModelSpec,
    cfg: CompileConfig,
    *,
    companion_specs: tuple[ModelSpec, ...] = (),
    checkpoint_weight_keys: set[str] | None = None,
    index_json_path: str | Path | None = None,
    ignore_prefixes: tuple[str, ...] = ("model.visual.", "model.language_model.layers.45."),
) -> VerificationReport:
    errors: list[str] = []
    warnings: list[str] = []
    tp = cfg.parallel.tp_size
    ep = cfg.parallel.ep_size
    fp8_block = cfg.model.fp8_block_size[0]

    if ep > 1 and cfg.model.n_routed_experts % ep != 0:
        errors.append(
            f"n_routed_experts ({cfg.model.n_routed_experts}) not divisible by ep_size ({ep})"
        )

    # 1. Expected keys & dynamic TP / EP / FP8 alignment invariants
    expected_keys: set[str] = set()
    weight_defs: dict[str, tuple[tuple[int, ...], str, str]] = {}
    all_specs = (spec, *companion_specs)
    for cur_spec in all_specs:
        seen_in_spec: set[str] = set()
        for w in cur_spec.weights:
            if w.key in seen_in_spec:
                errors.append(f"Duplicate WeightSpec key in '{cur_spec.model_type}': {w.key}")
            seen_in_spec.add(w.key)
            sig = (w.shape, w.dtype, w.role)
            if w.key in weight_defs:
                if weight_defs[w.key] != sig:
                    errors.append(
                        f"Shared weight '{w.key}' mismatch between specs: {weight_defs[w.key]} vs {sig}"
                    )
                continue
            weight_defs[w.key] = sig
            expected_keys.add(w.key)
            if w.has_fp8_scale:
                if not w.scale_key:
                    errors.append(f"FP8 weight '{w.key}' missing scale_key")
                else:
                    expected_keys.add(w.scale_key)
                if len(w.shape) == 2 and (w.shape[0] % fp8_block != 0 or w.shape[1] % fp8_block != 0):
                    errors.append(
                        f"FP8 weight '{w.key}' shape {w.shape} not aligned to block {fp8_block}"
                    )

            shard = resolve_weight_shard(w.role, cfg)
            if tp > 1 and len(w.shape) >= 2:
                if shard == "col" and w.shape[0] % tp != 0:
                    errors.append(f"Col-sharded '{w.key}' dim0={w.shape[0]} not divisible by tp={tp}")
                if shard == "row" and w.shape[1] % tp != 0:
                    errors.append(f"Row-sharded '{w.key}' dim1={w.shape[1]} not divisible by tp={tp}")
                if w.has_fp8_scale and shard == "col" and (w.shape[0] // tp) % fp8_block != 0:
                    errors.append(
                        f"Col-sharded FP8 '{w.key}' per-rank dim0={w.shape[0] // tp} not divisible by {fp8_block}"
                    )
                if w.has_fp8_scale and shard == "row" and (w.shape[1] // tp) % fp8_block != 0:
                    errors.append(
                        f"Row-sharded FP8 '{w.key}' per-rank dim1={w.shape[1] // tp} not divisible by {fp8_block}"
                    )

    # 2. Optional 0-GPU comparison against safetensors index.json
    if index_json_path is not None and checkpoint_weight_keys is None:
        with Path(index_json_path).open("r", encoding="utf-8") as f:
            checkpoint_weight_keys = set(json.load(f)["weight_map"].keys())

    if checkpoint_weight_keys is not None:
        filtered_ckpt = {
            k for k in checkpoint_weight_keys if not any(k.startswith(p) for p in ignore_prefixes)
        }
        missing = sorted(expected_keys - filtered_ckpt)
        unmapped = sorted(filtered_ckpt - expected_keys)
        if missing:
            errors.append(
                f"Missing {len(missing)} expected weights in checkpoint (first 5: {missing[:5]})"
            )
        if unmapped:
            errors.append(
                f"Found {len(unmapped)} unmapped checkpoint weights (first 5: {unmapped[:5]})"
            )

    # 3. Symbolic MacroGraph dataflow & state binding verification
    num_nodes = 0
    for cur_spec in all_specs:
        if cur_spec.build_graph is None:
            continue
        graph = cur_spec.build_graph(cfg)
        assert isinstance(graph, MacroGraph)
        num_nodes += len(graph.nodes)
        defined_tensors = {t.name for t in graph.inputs}
        declared_states = {s.name for s in cur_spec.states}
        for node in graph.nodes:
            for inp in node.inputs:
                if inp.name not in defined_tensors:
                    errors.append(f"Node '{node.name}' references undefined tensor '{inp.name}'")
            for wkey in node.weights:
                if wkey not in expected_keys:
                    errors.append(f"Node '{node.name}' references undeclared weight '{wkey}'")
            if node.state_name is not None and node.state_name not in declared_states:
                errors.append(f"Node '{node.name}' references undeclared state '{node.state_name}'")
            for out in node.outputs:
                defined_tensors.add(out.name)
        for out in graph.outputs:
            if out.name not in defined_tensors:
                errors.append(f"Graph output '{out.name}' is never produced")

    return VerificationReport(
        ok=len(errors) == 0,
        num_expected_keys=len(expected_keys),
        num_graph_nodes=num_nodes,
        errors=errors,
        warnings=warnings,
    )
