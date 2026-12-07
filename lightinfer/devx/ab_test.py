"""One-click A/B verification & profiling on a weight-resident ModelRunner.

Shares the exact same GPU/CPU WeightStore and initial state snapshot between baseline
and candidate forwards (from a hand-edited `.py` file or an alternate EngineConfig/FusionConfig).
Correctness probes never contaminate timing measurements.
"""

from __future__ import annotations

import ast
import difflib
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from lightinfer.config import EngineConfig
from lightinfer.runtime.model_runner import ModelRunner


@dataclass(frozen=True)
class StepComparison:
    step_name: str
    max_abs_diff: float
    mean_abs_diff: float
    cosine_sim: float
    baseline_top1: int
    candidate_top1: int
    top1_match: bool
    passed: bool


@dataclass(frozen=True)
class ABReport:
    baseline_slot: str
    candidate_slot: str
    steps: tuple[StepComparison, ...]
    all_passed: bool
    baseline_ops: dict[str, int]
    candidate_ops: dict[str, int]
    op_delta: dict[str, int]
    source_diff: str
    baseline_ms: float | None = None
    candidate_ms: float | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    def format_summary(self) -> str:
        lines = [
            f"=== Light A/B Report ({self.baseline_slot} vs {self.candidate_slot}) ===",
            f"Overall Correctness: {'PASS' if self.all_passed else 'FAIL'}",
        ]
        for s in self.steps:
            status = "OK" if s.passed else "DIFF"
            lines.append(
                f"  [{status}] {s.step_name}: max_abs={s.max_abs_diff:.3e}, "
                f"cos={s.cosine_sim:.6f}, top1={s.baseline_top1} vs {s.candidate_top1}"
            )
        if self.op_delta:
            delta_str = ", ".join(f"{k}:{v:+d}" for k, v in sorted(self.op_delta.items()))
            lines.append(f"LightOps Call Delta: {delta_str}")
        else:
            lines.append("LightOps Call Delta: identical operator counts")
        if self.baseline_ms is not None and self.candidate_ms is not None:
            diff_pct = (
                ((self.candidate_ms - self.baseline_ms) / self.baseline_ms * 100.0)
                if self.baseline_ms > 0
                else 0.0
            )
            lines.append(
                f"Timing (probes disabled): baseline={self.baseline_ms:.3f} ms, "
                f"candidate={self.candidate_ms:.3f} ms ({diff_pct:+.1f}%)"
            )
        return "\n".join(lines)


def _extract_lightops_calls(source: str, phase: str = "decode") -> Counter[str]:
    counts: Counter[str] = Counter()
    tree = ast.parse(source)
    target_fn = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == f"forward_{phase}":
            target_fn = node
            break
    if target_fn is None:
        return counts
    for node in ast.walk(target_fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            # Match lightops.ops.<name>
            val = node.func.value
            if (
                isinstance(val, ast.Attribute)
                and val.attr == "ops"
                and isinstance(val.value, ast.Name)
                and val.value.id == "lightops"
            ):
                counts[node.func.attr] += 1
    return counts


def _compare_logits(
    step_name: str, base: torch.Tensor, cand: torch.Tensor, *, atol: float, rtol: float
) -> StepComparison:
    bf = base[-1].detach().float().cpu()
    cf = cand[-1].detach().float().cpu()
    diff = (bf - cf).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    denom = float(bf.norm().item() * cf.norm().item())
    cos = float(F.cosine_similarity(bf.unsqueeze(0), cf.unsqueeze(0)).item()) if denom > 0 else 1.0
    b_top = int(bf.argmax().item())
    c_top = int(cf.argmax().item())
    passed = bool(torch.allclose(cf, bf, atol=atol, rtol=rtol))
    return StepComparison(
        step_name=step_name,
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        cosine_sim=cos,
        baseline_top1=b_top,
        candidate_top1=c_top,
        top1_match=(b_top == c_top),
        passed=passed,
    )


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def run_ab_compare(
    runner: ModelRunner,
    prompt_ids: list[int] | torch.Tensor,
    *,
    candidate_file: str | Path | None = None,
    candidate_cfg: EngineConfig | None = None,
    baseline_slot: str = "default",
    candidate_slot: str = "candidate",
    decode_steps: int = 2,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    measure_timing: bool = False,
    warmup: int = 1,
    measure_iters: int = 3,
    phase_for_op_diff: str = "decode",
) -> ABReport:
    """Run deterministic A/B correctness (and optional separate timing) on a single weight-resident runner."""
    if runner.weights is None:
        raise RuntimeError("ModelRunner must have weights loaded before running A/B compare")
    if candidate_file is None and candidate_cfg is None and candidate_slot not in runner.slots:
        raise ValueError("Provide either candidate_file, candidate_cfg, or an already-loaded candidate_slot")

    prev_active = runner.active_slot
    init_snap = runner.snapshot_states()

    # 1. Load candidate into its own slot without touching weights or baseline slot
    if candidate_file is not None:
        res = runner.reload_forward_from_file(
            candidate_file, slot=candidate_slot, activate=False, recapture_graphs=False
        )
        if not res.ok:
            raise RuntimeError(f"Failed to load candidate file '{candidate_file}': {res.error}")
    elif candidate_cfg is not None:
        res = runner.reload_forward_from_compiler(
            candidate_cfg, slot=candidate_slot, activate=False, recapture_graphs=False
        )
        if not res.ok:
            raise RuntimeError(f"Failed to compile candidate config: {res.error}")

    base_slot_obj = runner.slots[baseline_slot]
    cand_slot_obj = runner.slots[candidate_slot]

    # 2. Compute operator call delta & unified source diff
    base_ops = _extract_lightops_calls(base_slot_obj.source, phase=phase_for_op_diff)
    cand_ops = _extract_lightops_calls(cand_slot_obj.source, phase=phase_for_op_diff)
    all_op_names = sorted(set(base_ops) | set(cand_ops))
    op_delta = {k: cand_ops[k] - base_ops[k] for k in all_op_names if cand_ops[k] != base_ops[k]}
    source_diff = "".join(
        difflib.unified_diff(
            base_slot_obj.source.splitlines(keepends=True),
            cand_slot_obj.source.splitlines(keepends=True),
            fromfile=f"{baseline_slot}.py",
            tofile=f"{candidate_slot}.py",
            n=2,
        )
    )

    p_tensor = (
        torch.tensor(prompt_ids, dtype=torch.long, device=runner.device)
        if isinstance(prompt_ids, list)
        else prompt_ids.to(runner.device, dtype=torch.long)
    )

    try:
        # 3. Run baseline (prefill + forced greedy decode tokens)
        runner.restore_states(init_snap)
        runner.use_slot(baseline_slot, recapture_graphs=False)
        base_logits: list[tuple[str, torch.Tensor]] = []
        forced_tokens: list[int] = []

        lg = runner.prefill(p_tensor, req_id="__ab__")
        base_logits.append(("prefill", lg.detach().clone()))
        tok = int(lg[-1].argmax().item())
        for step in range(decode_steps):
            forced_tokens.append(tok)
            lg = runner.decode_step(torch.tensor([tok], device=runner.device), req_id="__ab__")
            base_logits.append((f"decode_{step}", lg.detach().clone()))
            tok = int(lg[-1].argmax().item())

        # 4. Run candidate from exact same initial state & exact same forced tokens
        runner.restore_states(init_snap)
        runner.use_slot(candidate_slot, recapture_graphs=False)
        cand_logits: list[tuple[str, torch.Tensor]] = []

        lg = runner.prefill(p_tensor, req_id="__ab__")
        cand_logits.append(("prefill", lg.detach().clone()))
        for step, forced_tok in enumerate(forced_tokens):
            lg = runner.decode_step(torch.tensor([forced_tok], device=runner.device), req_id="__ab__")
            cand_logits.append((f"decode_{step}", lg.detach().clone()))

        comparisons = tuple(
            _compare_logits(name, b_t, c_t, atol=atol, rtol=rtol)
            for (name, b_t), (_, c_t) in zip(base_logits, cand_logits, strict=True)
        )

        # 5. Optional separate timing (zero probes active)
        base_ms: float | None = None
        cand_ms: float | None = None
        if measure_timing and measure_iters > 0:
            prev_cap = runner.ctx.capture_probe_tensors
            runner.ctx.capture_probe_tensors = False

            def _bench(slot_name: str) -> float:
                runner.use_slot(slot_name, recapture_graphs=False)
                for _ in range(warmup):
                    runner.restore_states(init_snap)
                    runner.prefill(p_tensor, req_id="__ab__")
                    for ft in forced_tokens:
                        runner.decode_step(torch.tensor([ft], device=runner.device), req_id="__ab__")
                _sync_device(runner.device)
                t0 = time.perf_counter()
                for _ in range(measure_iters):
                    runner.restore_states(init_snap)
                    runner.prefill(p_tensor, req_id="__ab__")
                    for ft in forced_tokens:
                        runner.decode_step(torch.tensor([ft], device=runner.device), req_id="__ab__")
                _sync_device(runner.device)
                return (time.perf_counter() - t0) * 1000.0 / measure_iters

            base_ms = _bench(baseline_slot)
            cand_ms = _bench(candidate_slot)
            runner.ctx.capture_probe_tensors = prev_cap
    finally:
        runner.restore_states(init_snap)
        runner.use_slot(prev_active, recapture_graphs=False)

    return ABReport(
        baseline_slot=baseline_slot,
        candidate_slot=candidate_slot,
        steps=comparisons,
        all_passed=all(c.passed for c in comparisons),
        baseline_ops=dict(base_ops),
        candidate_ops=dict(cand_ops),
        op_delta=op_delta,
        source_diff=source_diff,
        baseline_ms=base_ms,
        candidate_ms=cand_ms,
    )
