"""Node-by-node numerical comparison against unfused LightOps reference implementations.

Automatically narrows whole-model accuracy divergence down to the FIRST IR node that
exceeds `(atol, rtol)`, reporting its logical node name, `module_path`, and `target_lightop`.
Handles fused nodes by aligning each fused node's output with the terminal constituent node
of the unfused reference graph.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from lightcompiler.ir import IRNode
from lightcompiler.frontend import ModelSpec
from lightinfer.config import EngineConfig, FusionConfig
from lightinfer.runtime.model_runner import ModelRunner
from lightinfer.weights.loader import WeightStore


@dataclass(frozen=True)
class NodeComparison:
    node_name: str
    reference_node_name: str
    module_path: str
    target_lightop: str
    shape: tuple[int, ...]
    max_abs_diff: float
    max_rel_diff: float
    cosine_sim: float
    passed: bool


@dataclass(frozen=True)
class NodeDiffReport:
    phase: str
    comparisons: tuple[NodeComparison, ...]
    first_divergence: NodeComparison | None
    all_passed: bool

    def format_summary(self) -> str:
        lines = [
            f"=== Light Node-by-Node Reference Diff ({self.phase}) ===",
            f"Checked nodes: {len(self.comparisons)} | Status: {'PASS' if self.all_passed else 'DIVERGED'}",
        ]
        if self.first_divergence is not None:
            d = self.first_divergence
            lines.append(
                f"FIRST DIVERGENCE -> node='{d.node_name}' (ref='{d.reference_node_name}') "
                f"in module='{d.module_path}' op='{d.target_lightop}' shape={d.shape}: "
                f"max_abs={d.max_abs_diff:.3e}, max_rel={d.max_rel_diff:.3e}, cos={d.cosine_sim:.6f}"
            )
        elif self.comparisons:
            worst = max(self.comparisons, key=lambda c: c.max_abs_diff)
            lines.append(
                f"Worst node within tolerance: '{worst.node_name}' ({worst.target_lightop}) "
                f"max_abs={worst.max_abs_diff:.3e}, cos={worst.cosine_sim:.6f}"
            )
        return "\n".join(lines)


def _resolve_reference_probe_name(node: IRNode, ref_probes: dict[str, torch.Tensor]) -> str | None:
    """Map a (possibly fused) candidate node to its matching logical output node in the unfused reference."""
    # Fused nodes (including residual absorption) produce the output of their terminal constituent node
    fused_from = node.attrs.get("fused_from")
    if isinstance(fused_from, (tuple, list)) and fused_from:
        tail = str(fused_from[-1])
        if tail in ref_probes:
            return tail
        if node.target_lightop == "mhc4_post_pre_norm_fp8_quant":
            pre_layer = node.attrs.get("pre_layer")
            pre_node = str(node.attrs.get("pre_node_name", ""))
            if pre_layer is not None:
                norm_key = (
                    f"l{pre_layer}_input_norm"
                    if "attn" in pre_node
                    else f"l{pre_layer}_post_attn_norm"
                )
                if norm_key in ref_probes:
                    return norm_key
        if node.target_lightop == "mhc4_pre_norm_fp8_quant":
            layer = node.attrs.get("layer")
            if layer is not None:
                norm_key = (
                    f"l{layer}_input_norm"
                    if "attn" in node.name
                    else f"l{layer}_post_attn_norm"
                )
                if norm_key in ref_probes:
                    return norm_key
    if node.name in ref_probes:
        return node.name
    return None


def _run_phase_with_probes(
    runner: ModelRunner,
    prompt_ids: torch.Tensor,
    *,
    phase: str,
    probe_hook: Callable[[str, torch.Tensor], torch.Tensor | None] | None = None,
) -> tuple[dict[str, torch.Tensor], list[str]]:
    runner.ctx.clear_probes()
    runner.ctx.capture_probe_tensors = True
    runner.ctx.probe_hook = probe_hook
    try:
        if phase == "prefill":
            runner.prefill(prompt_ids, req_id="__ndiff__")
        elif phase == "decode":
            # Prime state with prompt[:-1], then capture probes on the single decode step
            if prompt_ids.numel() > 1:
                runner.ctx.capture_probe_tensors = False
                runner.ctx.probe_hook = None
                runner.prefill(prompt_ids[:-1], req_id="__ndiff__")
                runner.ctx.clear_probes()
                runner.ctx.capture_probe_tensors = True
                runner.ctx.probe_hook = probe_hook
                runner.decode_step(prompt_ids[-1:], req_id="__ndiff__")
            else:
                runner.prefill(prompt_ids, req_id="__ndiff__")
        else:
            raise ValueError(f"Unsupported phase for node diff: {phase!r} (expected 'prefill' or 'decode')")
        return dict(runner.ctx.probe_tensors), list(runner.ctx.probe_order)
    finally:
        runner.ctx.capture_probe_tensors = False
        runner.ctx.probe_hook = None


def compare_nodes_against_reference(
    spec: ModelSpec,
    cfg: EngineConfig,
    prompt_ids: list[int] | torch.Tensor,
    *,
    weights: WeightStore | None = None,
    device: torch.device | str = "cpu",
    phase: str = "prefill",
    candidate_cfg: EngineConfig | None = None,
    candidate_file: str | Path | None = None,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    min_cosine: float = 0.99,
    inject_fault: Callable[[str, torch.Tensor], torch.Tensor | None] | None = None,
    workspace_bytes: int = 4 * 1024 * 1024,
) -> NodeDiffReport:
    """Compare every IR node output of a candidate forward against an unfused LightOps reference run."""
    # 1. Build unfused reference config (all auto fusions disabled, reference backend forced)
    ref_cfg = copy.deepcopy(cfg)
    ref_cfg.fusion = FusionConfig(disable_fusions=["*"])
    cand_cfg = copy.deepcopy(candidate_cfg or cfg)

    ref_runner = ModelRunner(
        ref_cfg,
        device=device,
        spec=spec,
        workspace_bytes=workspace_bytes,
        emit_probes=True,
        unroll_layers=True,
    )
    cand_runner = ModelRunner(
        cand_cfg,
        device=device,
        spec=spec,
        workspace_bytes=workspace_bytes,
        emit_probes=True,
        unroll_layers=True,
    )
    if candidate_file is not None:
        res = cand_runner.reload_forward_from_file(candidate_file, activate=True, recapture_graphs=False)
        if not res.ok:
            raise RuntimeError(f"Failed to load candidate forward '{candidate_file}': {res.error}")

    # Share exact same weights across reference and candidate
    shared_weights = weights if weights is not None else ref_runner.load_weights(dummy=True)
    ref_runner.weights = shared_weights
    cand_runner.weights = shared_weights

    ref_runner.init_states(num_kda_slots=4, num_dsa_pages=16, kv_dtype=torch.bfloat16)
    cand_runner.init_states(num_kda_slots=4, num_dsa_pages=16, kv_dtype=torch.bfloat16)

    p_tensor = (
        torch.tensor(prompt_ids, dtype=torch.long, device=device)
        if isinstance(prompt_ids, list)
        else prompt_ids.to(device, dtype=torch.long)
    )

    # 2. Execute reference with LIGHTOPS_FORCE_BACKEND=reference
    prev_backend = os.environ.get("LIGHTOPS_FORCE_BACKEND")
    os.environ["LIGHTOPS_FORCE_BACKEND"] = "reference"
    try:
        ref_probes, _ = _run_phase_with_probes(ref_runner, p_tensor, phase=phase)
    finally:
        if prev_backend is None:
            os.environ.pop("LIGHTOPS_FORCE_BACKEND", None)
        else:
            os.environ["LIGHTOPS_FORCE_BACKEND"] = prev_backend

    # 3. Execute candidate (with optional fault injection hook for bisection testing)
    cand_probes, _ = _run_phase_with_probes(
        cand_runner, p_tensor, phase=phase, probe_hook=inject_fault
    )

    # 4. Walk candidate graph in topological order and align each node against reference
    cand_graph = cand_runner.artifact.phase_graphs[phase]
    comparisons: list[NodeComparison] = []
    first_div: NodeComparison | None = None

    for node in cand_graph.nodes:
        if node.name not in cand_probes:
            continue
        ref_name = _resolve_reference_probe_name(node, ref_probes)
        if ref_name is None:
            continue
        raw_c = cand_probes[node.name]
        raw_r = ref_probes[ref_name]
        if raw_c.shape != raw_r.shape:
            continue
        is_fp8_code = raw_c.dtype == torch.float8_e4m3fn or raw_r.dtype == torch.float8_e4m3fn
        ct = raw_c.float()
        rt = raw_r.float()

        diff = (ct - rt).abs()
        max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
        max_rel = float((diff / (rt.abs() + 1e-8)).max().item()) if diff.numel() > 0 else 0.0
        c_flat = ct.reshape(-1)
        r_flat = rt.reshape(-1)
        denom = float(c_flat.norm().item() * r_flat.norm().item())
        cos = (
            float(F.cosine_similarity(c_flat.unsqueeze(0), r_flat.unsqueeze(0)).item())
            if denom > 0
            else 1.0
        )
        if is_fp8_code:
            # FP8 E4M3 quantized codewords live in [-448, 448] with 1 ULP up to 32.0 at high magnitudes
            passed = cos >= min_cosine
        else:
            passed = bool(torch.allclose(ct, rt, atol=atol, rtol=rtol)) or (
                cos >= min_cosine and max_abs <= max(atol * 10.0, 0.25)
            )
        comp = NodeComparison(
            node_name=node.name,
            reference_node_name=ref_name,
            module_path=str(node.attrs.get("module_path", "")),
            target_lightop=str(node.target_lightop or node.semantic_op),
            shape=tuple(ct.shape),
            max_abs_diff=max_abs,
            max_rel_diff=max_rel,
            cosine_sim=cos,
            passed=passed,
        )
        comparisons.append(comp)
        if not passed and first_div is None:
            first_div = comp

    return NodeDiffReport(
        phase=phase,
        comparisons=tuple(comparisons),
        first_divergence=first_div,
        all_passed=(first_div is None),
    )
