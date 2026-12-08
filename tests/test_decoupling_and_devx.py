"""End-to-end verification of Light's three-layer decoupling & white-box developer loop:

1. Zero model-specific runtime coupling in compiled forwards (GLM runs with models/ blocked).
2. Every optimization rule is independently toggleable and numerically equivalent on shared weights.
3. Weight-resident hot-reload from disk & compiler with atomic rollback on broken files.
4. One-click A/B comparison (op delta, source diff, forced-token logits parity, separate timing).
5. Node-by-node reference diff with exact first-divergence localization on fault injection.
6. Second real architecture (Llama-style GQA via YAML spec) automatically inheriting all rules.
7. Explicit @override registration and numerical verification.
"""

from __future__ import annotations

import ast
import copy
import sys
from pathlib import Path

import pytest
import torch

from lightcompiler import (
    clear_overrides,
    compile_model_spec,
    get_override,
    list_overrides,
    override,
    verify_model_spec,
    verify_override,
)
from lightcompiler.frontend import build_model_spec, load_model_spec_from_yaml
from lightinfer.config import EngineConfig, FusionConfig, ModelConfig, ParallelConfig
from lightinfer.devx import compare_nodes_against_reference, run_ab_compare
from lightinfer.runtime.model_runner import ModelRunner
from models.glm5_next import GLM5NextConfig


def _tiny_glm_config(*, tp_size: int = 1, disable_fusions: list[str] | None = None) -> EngineConfig:
    return EngineConfig(
        model=GLM5NextConfig(
            model_type="glm5_next",
            num_hidden_layers=4,
            hidden_size=128,
            intermediate_size=256,
            moe_intermediate_size=128,
            num_attention_heads=4,
            q_lora_rank=128,
            kv_lora_rank=128,
            qk_nope_head_dim=32,
            v_head_dim=32,
            kda_head_dim=32,
            index_n_heads=4,
            index_head_dim=32,
            index_topk=16,
            n_routed_experts=4,
            num_experts_per_tok=2,
            num_dense_layers=2,
            dsa_layer_indices=(1, 3),
            vocab_size=256,
        ),
        parallel=ParallelConfig(tp_size=tp_size),
        fusion=FusionConfig(disable_fusions=list(disable_fusions or [])),
    )


def test_compiled_glm_has_zero_model_execution_coupling(monkeypatch: pytest.MonkeyPatch) -> None:
    """No hand-written lightinfer/models or legacy ops_bridge may exist; compiled GLM uses lightops + _rt only."""
    monkeypatch.setenv("LIGHTOPS_FORCE_BACKEND", "reference")
    repo_root = Path(__file__).resolve().parents[1]
    assert not (repo_root / "lightinfer" / "models").exists()
    assert not (repo_root / "lightinfer" / "runtime" / "ops_bridge.py").exists()

    cfg = _tiny_glm_config()
    runner = ModelRunner(cfg, device="cpu", workspace_bytes=4 * 1024 * 1024)
    src = runner.artifact.forward_source
    assert "_glm" not in src
    assert "lightinfer.models" not in src
    assert "ops_bridge" not in src

    runner.load_weights(dummy=True)
    runner.init_states(num_kda_slots=4, num_dsa_pages=16, kv_dtype=torch.bfloat16)
    out = runner.generate([1, 5, 9, 17], max_new_tokens=3, temperature=0.0)
    assert len(out) == 3


@pytest.mark.parametrize(
    "rule_name,expected_present_when_on,expected_absent_when_off",
    [
        ("mhc4_post_pre_norm_fp8_quant", "mhc4_post_pre_norm_fp8_quant", "mhc4_post_pre_norm_fp8_quant"),
        ("horizontal_gemm_fusion", "qkvfgb_proj.weight", "qkvfgb_proj.weight"),
        ("fused_rms_norm_fp8_quant", "fused_rms_norm_fp8_quant", "fused_rms_norm_fp8_quant"),
        ("moe_fp8_w2_combine", "moe_fp8_w2_combine", "moe_fp8_w2_combine"),
        ("dual_stream_branches", "enter_aux_stream", "enter_aux_stream"),
        ("moe_combine_shared_residual", "shared_out=", "shared_out="),
    ],
)
def test_every_optimization_rule_is_independently_toggleable_and_equivalent(
    monkeypatch: pytest.MonkeyPatch,
    rule_name: str,
    expected_present_when_on: str,
    expected_absent_when_off: str,
) -> None:
    """Disabling any single compiler rule removes its generated pattern while preserving logits parity
    on the exact same WeightStore (zero weight reload via slice views)."""
    monkeypatch.setenv("LIGHTOPS_FORCE_BACKEND", "reference")
    base_cfg = _tiny_glm_config()
    off_cfg = _tiny_glm_config(disable_fusions=[rule_name])

    runner = ModelRunner(base_cfg, device="cpu", workspace_bytes=4 * 1024 * 1024)
    runner.load_weights(dummy=True)
    runner.init_states(num_kda_slots=4, num_dsa_pages=16, kv_dtype=torch.bfloat16)

    assert expected_present_when_on in runner.artifact.forward_source
    # Cross-layer mHC disable must keep intra-sublayer mhc4_pre_norm_fp8_quant active
    report = run_ab_compare(
        runner,
        [2, 7, 11, 23],
        candidate_cfg=off_cfg,
        decode_steps=2,
        atol=2e-2,
        rtol=2e-2,
    )
    cand_src = runner.slots["candidate"].source
    assert expected_absent_when_off not in cand_src
    if rule_name == "mhc4_post_pre_norm_fp8_quant":
        assert "mhc4_pre_norm_fp8_quant" in cand_src
    assert report.all_passed, report.format_summary()
    assert all(s.cosine_sim > 0.999 for s in report.steps), report.format_summary()


def test_symm_output_fusion_is_independently_toggleable_on_tp4() -> None:
    on_cfg = EngineConfig(model=GLM5NextConfig(), parallel=ParallelConfig(tp_size=4))
    off_cfg = EngineConfig(
        model=GLM5NextConfig(),
        parallel=ParallelConfig(tp_size=4),
        fusion=FusionConfig(disable_fusions=["symm_output_fusion"]),
    )
    spec = build_model_spec(on_cfg)
    art_on = compile_model_spec(spec, on_cfg)
    art_off = compile_model_spec(spec, off_cfg)
    assert "symmetric_output_view" in art_on.forward_source
    assert "symmetric_output_view" not in art_off.forward_source


def test_weight_resident_hot_reload_and_atomic_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Editing an exported forward on disk hot-swaps without reloading weights, and a broken edit rolls back."""
    monkeypatch.setenv("LIGHTOPS_FORCE_BACKEND", "reference")
    cfg = _tiny_glm_config()
    runner = ModelRunner(cfg, device="cpu", workspace_bytes=4 * 1024 * 1024)
    weights = runner.load_weights(dummy=True)
    runner.init_states(num_kda_slots=4, num_dsa_pages=16, kv_dtype=torch.bfloat16)

    snap = runner.snapshot_states()
    prompt = torch.tensor([1, 4, 8, 12], dtype=torch.long)
    orig_logits = runner.prefill(prompt).detach().clone()

    # 1. Dump forward, hand-edit `return logits` -> `return logits * 2.0`, hot-reload from disk
    dumped = runner.artifact.dump(tmp_path)
    edited_path = tmp_path / "edited_forward.py"
    edited_src = dumped.read_text(encoding="utf-8").replace("return logits", "return logits * 2.0")
    edited_path.write_text(edited_src, encoding="utf-8")

    res = runner.reload_forward_from_file(edited_path, slot="exp", activate=True)
    assert res.ok and res.slot == "exp"
    assert runner.weights is weights  # Exact same weight store object (zero reload)

    runner.restore_states(snap)
    new_logits = runner.prefill(prompt).detach().clone()
    torch.testing.assert_close(new_logits, orig_logits * 2.0, atol=1e-3, rtol=1e-3)

    # 2. Attempt to hot-reload a syntactically broken file -> must fail cleanly & keep previous slot working
    broken_path = tmp_path / "broken_forward.py"
    broken_path.write_text("def forward_prefill(:\n    pass\n", encoding="utf-8")
    bad = runner.reload_forward_from_file(broken_path, slot="exp", activate=True)
    assert not bad.ok and bad.error is not None
    assert runner.active_slot == "exp"

    runner.restore_states(snap)
    still_ok = runner.prefill(prompt).detach().clone()
    torch.testing.assert_close(still_ok, new_logits, atol=0, rtol=0)

    # 3. Instant switch back to default slot + one-click A/B detects the hand edit
    runner.use_slot("default")
    ab = run_ab_compare(
        runner,
        prompt,
        candidate_file=edited_path,
        decode_steps=1,
        measure_timing=True,
        warmup=0,
        measure_iters=1,
    )
    assert not ab.all_passed
    assert ab.baseline_ms is not None and ab.candidate_ms is not None
    assert "return logits * 2.0" in ab.source_diff


def test_node_by_node_reference_diff_passes_and_pinpoints_injected_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Node-by-node diff verifies fused GLM against unfused reference AND pinpoints an injected fault."""
    monkeypatch.setenv("LIGHTOPS_FORCE_BACKEND", "reference")
    cfg = _tiny_glm_config()
    spec = build_model_spec(cfg)
    prompt = [3, 11, 29, 41]

    # 1. Clean fused candidate vs unfused reference must pass all aligned nodes
    clean = compare_nodes_against_reference(
        spec, cfg, prompt, phase="prefill", atol=2e-2, rtol=2e-2
    )
    assert len(clean.comparisons) >= 20
    assert clean.all_passed, clean.format_summary()

    # 2. Inject an explicit fault on one interior DSA node -> must pinpoint that exact node
    fault_node = "l1_dsa_q_a_proj"

    def _inject(name: str, tensor: torch.Tensor) -> torch.Tensor | None:
        if name == fault_node:
            return tensor + 5.0
        return None

    bad = compare_nodes_against_reference(
        spec,
        cfg,
        prompt,
        phase="prefill",
        atol=2e-2,
        rtol=2e-2,
        inject_fault=_inject,
    )
    assert not bad.all_passed
    assert bad.first_divergence is not None
    assert bad.first_divergence.node_name == fault_node
    assert bad.first_divergence.module_path == "layers.1.self_attn"
    assert bad.first_divergence.target_lightop == "fp8_block_gemm"
    assert bad.first_divergence.max_abs_diff >= 4.5


def test_second_model_llama_gqa_yaml_inherits_all_compiler_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Second real architecture (Llama-style GQA) onboarded purely via YAML spec:
    - Zero model-name branches in shared compiler/runtime
    - Automatically inherits horizontal GEMM fusion (qkv + w13), TP AllReduce, SymmOutput, loop folding
    - Runs end-to-end prefill + cached decode with StandardKVStateManager & passes node-by-node diff."""
    monkeypatch.setenv("LIGHTOPS_FORCE_BACKEND", "reference")
    gqa_yaml = tmp_path / "tiny_llama_gqa.yaml"
    gqa_yaml.write_text(
        """
model_type: llama_gqa
num_layers: 4
hidden_size: 128
vocab_size: 256
rms_norm_eps: 1.0e-5
weight_quant: bf16
residual:
  kind: standard
attention:
  default: gqa
  gqa:
    num_heads: 8
    num_kv_heads: 4
    head_dim: 16
    weight_quant: bf16
ffn:
  first_k_dense_replace: 4
  dense:
    intermediate_size: 256
""",
        encoding="utf-8",
    )

    # 1. Under TP=2: 0-GPU verify + horizontal qkv/w13 fusion + TP AllReduce + SymmOutput + loop fold
    tp2_cfg = EngineConfig(
        model=ModelConfig(model_type="llama_gqa", num_hidden_layers=4, hidden_size=128, vocab_size=256),
        parallel=ParallelConfig(tp_size=2),
    )
    tp2_spec = load_model_spec_from_yaml(gqa_yaml, tp2_cfg)
    vrep = verify_model_spec(tp2_spec, tp2_cfg)
    assert vrep.ok, vrep.errors
    tp2_art = compile_model_spec(tp2_spec, tp2_cfg)
    assert "qkv_proj.weight" in tp2_art.forward_source
    assert "w13.weight" in tp2_art.forward_source
    assert "tp_allreduce" in tp2_art.forward_source
    assert "symmetric_output_view" in tp2_art.forward_source
    assert "_glm" not in tp2_art.forward_source
    assert any(isinstance(n, ast.For) for n in ast.walk(ast.parse(tp2_art.forward_source)))

    # 2. Under TP=1: run end-to-end prefill + multi-step decode with StandardKVStateManager only
    tp1_cfg = EngineConfig(
        model=ModelConfig(model_type="llama_gqa", num_hidden_layers=4, hidden_size=128, vocab_size=256),
        parallel=ParallelConfig(tp_size=1),
    )
    tp1_spec = load_model_spec_from_yaml(gqa_yaml, tp1_cfg)
    runner = ModelRunner(tp1_cfg, device="cpu", spec=tp1_spec, workspace_bytes=2 * 1024 * 1024)
    runner.load_weights(dummy=True)
    runner.init_states(num_kv_pages=16, kv_dtype=torch.bfloat16)
    assert list(runner.states.keys()) == ["kv_cache"]

    # 3. A/B compare fused (qkv + w13) vs unfused (disable horizontal_gemm_fusion) on same weights
    unfused_cfg = copy.deepcopy(tp1_cfg)
    unfused_cfg.fusion = FusionConfig(disable_fusions=["horizontal_gemm_fusion"])
    ab = run_ab_compare(runner, [1, 3, 7, 15], candidate_cfg=unfused_cfg, decode_steps=3, atol=1e-2, rtol=1e-2)
    assert ab.all_passed, ab.format_summary()
    assert all(s.top1_match for s in ab.steps)
    assert ab.op_delta.get("bf16_gemm", 0) > 0  # Disabling horizontal fusion splits QKV & W13 into more GEMMs

    # 4. Node-by-node diff against unfused reference passes completely
    ndiff = compare_nodes_against_reference(
        tp1_spec, tp1_cfg, [1, 3, 7, 15], weights=runner.weights, phase="decode", atol=1e-2, rtol=1e-2
    )
    assert len(ndiff.comparisons) >= 10
    assert ndiff.all_passed, ndiff.format_summary()


def test_explicit_override_registry_and_verification() -> None:
    clear_overrides()
    try:
        @override("residual_add", phase="decode", reason="custom fast add test")
        def _fast_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return x + y

        entry = get_override("residual_add", "decode")
        assert entry is not None and not entry.verified
        assert len(list_overrides()) == 1

        ok, max_diff = verify_override(
            entry,
            lambda a, b: a + b,
            torch.randn(4, 16),
            torch.randn(4, 16),
        )
        assert ok and max_diff == 0.0
        verified = get_override("residual_add", "decode")
        assert verified is not None and verified.verified
    finally:
        clear_overrides()


def test_pass_manager_auto_discovery_ordering_explain_and_ssa_check() -> None:
    from lightcompiler import (
        IRNode,
        SymbolicTensor,
        list_registered_rules,
        register_rule,
        unregister_rule,
    )
    from lightcompiler.passes import topological_sort_rules

    # 1. Built-in rules are auto-discovered without explicit imports in lowering.py
    names = [r.name for r in list_registered_rules()]
    assert "horizontal_gemm_fusion" in names
    assert "symm_output_fusion" in names
    assert "dual_stream_branches" in names
    assert names.index("symm_output_fusion") < names.index("dual_stream_branches")

    # 2. Dynamically registered @register_rule runs automatically in dependency order & appears in explain()
    execution_order: list[str] = []
    try:
        @register_rule(name="_test_rule_second", stage="post_fuse", after=("_test_rule_first",), phases=("decode",))
        def _rule_second(graph, cfg):
            execution_order.append("second")
            g = graph.clone()
            g.nodes[0].attrs["_test_tag"] = "second"
            return g

        @register_rule(name="_test_rule_first", stage="post_fuse", phases=("decode",))
        def _rule_first(graph, cfg):
            execution_order.append("first")
            g = graph.clone()
            g.nodes[0].attrs["_test_tag"] = "first"
            return g

        cfg = _tiny_glm_config(disable_fusions=["dual_stream_branches"])
        art = compile_model_spec(build_model_spec(cfg), cfg)
        assert execution_order == ["first", "second"]
        assert art.phase_graphs["decode"].nodes[0].attrs["_test_tag"] == "second"

        plan_text = art.explain(phase="decode")
        assert "[APPLIED      ]" in plan_text
        assert "[DISABLED     ]" in plan_text
        assert "dual_stream_branches" in plan_text
        assert "_test_rule_first" in plan_text
        assert "_test_rule_second" in plan_text

        prefill_plan = art.explain(phase="prefill")
        assert "[SKIPPED_PHASE]" in prefill_plan
    finally:
        unregister_rule("_test_rule_first")
        unregister_rule("_test_rule_second")

    # 3. Cyclic dependency detection fails fast
    try:
        @register_rule(name="_test_cyc_a", stage="post_fuse", after=("_test_cyc_b",))
        def _cyc_a(graph, cfg):
            return graph

        @register_rule(name="_test_cyc_b", stage="post_fuse", after=("_test_cyc_a",))
        def _cyc_b(graph, cfg):
            return graph

        with pytest.raises(ValueError, match="Cyclic rule dependency"):
            topological_sort_rules(list_registered_rules(stage="post_fuse"))
    finally:
        unregister_rule("_test_cyc_a")
        unregister_rule("_test_cyc_b")

    # 4. Per-pass SSA verifier catches a broken rule immediately with the offending rule's name
    try:
        @register_rule(name="_test_broken_ssa_rule", stage="post_fuse", phases=("decode",))
        def _broken(graph, cfg):
            g = graph.clone()
            g.nodes.append(
                IRNode(
                    name="dangling_op",
                    semantic_op="rms_norm",
                    target_lightop="rms_norm",
                    inputs=(SymbolicTensor("nonexistent_tensor", ("T", 128), "bf16"),),
                    outputs=(SymbolicTensor("bad_out", ("T", 128), "bf16"),),
                )
            )
            return g

        cfg = _tiny_glm_config()
        with pytest.raises(ValueError, match="SSA verification failed after pass '_test_broken_ssa_rule'"):
            compile_model_spec(build_model_spec(cfg), cfg)
    finally:
        unregister_rule("_test_broken_ssa_rule")


def test_online_kernel_hot_reload_weight_resident_and_graph_recapture(tmp_path: Path) -> None:
    cfg = _tiny_glm_config()
    runner = ModelRunner(cfg, device="cpu", workspace_bytes=4 * 1024 * 1024)
    runner.load_weights(dummy=True)
    runner.init_states(num_kda_slots=8, num_dsa_pages=32, kv_dtype=torch.bfloat16)
    weights_id = id(runner.weights)
    init_snap = runner.snapshot_states()

    prompt = torch.tensor([1, 3, 7, 15], dtype=torch.long)
    try:
        base_logits = runner.prefill(prompt, req_id="k0").detach().clone()

        # 1. Hot-reload an equivalent rms_norm kernel (weights & forward completely untouched)
        kfile = tmp_path / "hot_rms.py"
        kfile.write_text(
            """
import torch
from lightops.dispatch.registry import register_kernel

@register_kernel(
    op="rms_norm",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=99,
)
def rms_norm_hot(x, weight, eps=1e-6, out=None):
    xf = x.to(torch.float32)
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    res = (xf * inv * weight.to(torch.float32)).to(x.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res
""",
            encoding="utf-8",
        )
        res_eq = runner.reload_kernel_from_file(kfile)
        assert res_eq.ok, res_eq.error
        assert id(runner.weights) == weights_id
        assert ("rms_norm", "reference") in runner.list_hot_kernels()

        runner.restore_states(init_snap)
        eq_logits = runner.prefill(prompt, req_id="k0").detach().clone()
        assert torch.allclose(eq_logits.float(), base_logits.float(), atol=1e-4, rtol=1e-4)

        # 2. Hot-reload a perturbed version of the same file -> output shifts immediately
        kfile.write_text(
            """
import torch
from lightops.dispatch.registry import register_kernel

@register_kernel(
    op="rms_norm",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=99,
)
def rms_norm_shifted(x, weight, eps=1e-6, out=None):
    xf = x.to(torch.float32)
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    res = (xf * inv * weight.to(torch.float32) * 1.5).to(x.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res
""",
            encoding="utf-8",
        )
        res_shift = runner.reload_kernel_from_file(kfile)
        assert res_shift.ok, res_shift.error
        runner.restore_states(init_snap)
        shift_logits = runner.prefill(prompt, req_id="k0").detach().clone()
        assert (shift_logits.float() - base_logits.float()).abs().max().item() > 1e-2

        # 3. Broken kernel file rolls back atomically without clobbering active hot kernel
        broken_kfile = tmp_path / "broken_kernel.py"
        broken_kfile.write_text("def syntax_error(:\n    pass\n", encoding="utf-8")
        res_bad = runner.reload_kernel_from_file(broken_kfile)
        assert not res_bad.ok and res_bad.error
        runner.restore_states(init_snap)
        still_shift = runner.prefill(prompt, req_id="k0").detach().clone()
        assert torch.equal(still_shift, shift_logits)

        # 4. CUDA Graph invalidation & recapture hook (plus rollback if recapture fails)
        recap_calls: list[tuple[int, ...]] = []
        orig_capture = runner.capture_decode_graphs

        def _fake_capture(batch_sizes=(1,), *, max_pages=64):
            recap_calls.append(tuple(batch_sizes))
            for bs in batch_sizes:
                runner.cuda_graph._decode_graphs[bs] = object()  # type: ignore[assignment]
            return list(batch_sizes)

        runner.capture_decode_graphs = _fake_capture  # type: ignore[method-assign]
        runner.cuda_graph._decode_graphs[1] = object()  # type: ignore[assignment]
        runner.cuda_graph._decode_graphs[4] = object()  # type: ignore[assignment]
        try:
            res_recap = runner.reload_kernel_from_file(kfile, recapture_graphs=True)
            assert res_recap.ok and res_recap.recaptured_buckets == (1, 4)
            assert recap_calls == [(1, 4)]

            # Simulate capture failure on a bad kernel -> kernel registry rolls back to previous
            fail_once = {"flag": True}

            def _failing_capture(batch_sizes=(1,), *, max_pages=64):
                if fail_once["flag"]:
                    fail_once["flag"] = False
                    raise RuntimeError("simulated host sync during capture")
                return _fake_capture(batch_sizes, max_pages=max_pages)

            runner.capture_decode_graphs = _failing_capture  # type: ignore[method-assign]
            res_fail_cap = runner.reload_kernel_fn(
                "rms_norm", lambda x, weight, eps=1e-6, out=None: torch.zeros_like(x), recapture_graphs=True
            )
            assert not res_fail_cap.ok
            assert "rolled back" in (res_fail_cap.error or "")
            # Previous shifted kernel is still active after rollback
            runner.restore_states(init_snap)
            after_rb = runner.prefill(prompt, req_id="k0").detach().clone()
            assert torch.equal(after_rb, shift_logits)
        finally:
            runner.cuda_graph._decode_graphs.clear()
            runner.capture_decode_graphs = orig_capture  # type: ignore[method-assign]

        # 5. Restore returns exact bit-identical baseline logits
        runner.restore_kernel("rms_norm")
        assert runner.list_hot_kernels() == {}
        runner.restore_states(init_snap)
        restored_logits = runner.prefill(prompt, req_id="k0").detach().clone()
        assert torch.equal(restored_logits, base_logits)
    finally:
        runner.restore_kernel()


def test_one_click_ab_compare_for_hot_reloaded_kernel(tmp_path: Path) -> None:
    cfg = _tiny_glm_config()
    runner = ModelRunner(cfg, device="cpu", workspace_bytes=4 * 1024 * 1024)
    runner.load_weights(dummy=True)
    runner.init_states(num_kda_slots=8, num_dsa_pages=32, kv_dtype=torch.bfloat16)

    equiv_kfile = tmp_path / "equiv_rms.py"
    equiv_kfile.write_text(
        """
import torch
def rms_norm(x, weight, eps=1e-6, out=None):
    xf = x.float()
    res = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res
""",
        encoding="utf-8",
    )

    ab_ok = run_ab_compare(
        runner,
        [1, 3, 7, 15],
        candidate_kernel_file=equiv_kfile,
        candidate_kernel_op="rms_norm",
        decode_steps=2,
        atol=1e-4,
        rtol=1e-4,
        measure_timing=True,
        warmup=1,
        measure_iters=1,
    )
    assert ab_ok.all_passed, ab_ok.format_summary()
    assert ab_ok.baseline_ms is not None and ab_ok.candidate_ms is not None
    assert "Hot-reloaded kernel(s): rms_norm" in ab_ok.format_summary()
    # A/B leaves zero residual kernel overrides
    assert runner.list_hot_kernels() == {}

    perturbed_kfile = tmp_path / "perturbed_rms.py"
    perturbed_kfile.write_text(
        """
import torch
def rms_norm(x, weight, eps=1e-6, out=None):
    xf = x.float()
    res = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float() * 2.0).to(x.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res
""",
        encoding="utf-8",
    )

    ab_diff = run_ab_compare(
        runner,
        [1, 3, 7, 15],
        candidate_kernel_file=perturbed_kfile,
        candidate_kernel_op="rms_norm",
        decode_steps=1,
        atol=1e-3,
        rtol=1e-3,
    )
    assert not ab_diff.all_passed
    assert runner.list_hot_kernels() == {}


def test_state_manager_bind_inversion_and_custom_non_layered_state() -> None:
    """Verify emitter delegates state/index binding to StateManager.bind() & prepare_step()."""
    from lightcompiler.codegen.emitter import generate_code
    from lightcompiler.frontend.spec import ModelSpec, StateSpec
    from lightcompiler.ir import IRNode, MacroGraph, SymbolicTensor
    from lightinfer.memory import DSAKVStateManager, KDAStateManager, StandardKVStateManager, StateManager
    from lightinfer.runtime.context import BatchMeta, ExecContext

    # 1. Built-ins implement the upgraded StateManager protocol (prepare_step + bind)
    assert isinstance(KDAStateManager(1, 2), StateManager)
    assert isinstance(DSAKVStateManager(1, 4), StateManager)
    assert isinstance(StandardKVStateManager(1, 4), StateManager)

    # 2. Compiled GLM-5.3-Flash forward uses _rt.bind_state, zero hardcoded buffer/table fields, and still folds loops
    cfg = _tiny_glm_config()
    art = compile_model_spec(build_model_spec(cfg), cfg)
    src = art.forward_source
    assert "_rt.bind_state(" in src
    assert "for layer in range(" in src
    for forbidden in (
        ".ssm_buffer[",
        ".conv_q_buffer[",
        ".conv_k_buffer[",
        ".conv_v_buffer[",
        ".kv_buffer[",
        ".indexer_buffer[",
        ".k_buffer[",
        ".v_buffer[",
        "ctx.batch_meta.block_table",
        "ctx.batch_meta.kda_cache_indices",
    ):
        assert forbidden not in src, f"Hardcoded state access leaked into generated forward: {forbidden}"

    # 3. Cross-layer shared + self-addressed StateManager works via prepare_step() + bind()
    class _CrossLayerSharedDSAState:
        name = "dsa_kv"

        def __init__(self) -> None:
            self.shared_kv = torch.zeros((4, 16, 32), dtype=torch.bfloat16)
            self.shared_idx = torch.zeros((4, 16, 16), dtype=torch.bfloat16)
            self.prepared_batches: list[Any] = []
            self.bound_layers: list[int | None] = []
            self.cur_bt = torch.zeros((1, 4), dtype=torch.int32)
            self.cur_sl = torch.ones((1,), dtype=torch.int32)
            self.cur_slots = torch.zeros((1,), dtype=torch.int32)

        def alloc(self, req_id: str, num_units: int) -> list[int]:
            return list(range(num_units))

        def free(self, handles: list[int] | tuple[int, ...]) -> None:
            pass

        def checkpoint(self, req_id: str, token_pos: int) -> list[int]:
            return []

        def restore(self, req_id: str, handles: list[int]) -> None:
            pass

        def snapshot_for_spec(self, batch: Any) -> None:
            pass

        def commit_spec(self, batch: Any, accept_lens: torch.Tensor) -> None:
            pass

        def evict_to_tier(self, handles: list[int], ctx: Any) -> None:
            pass

        def prefetch_from_tier(self, handles: list[int], ctx: Any) -> None:
            pass

        def prepare_step(self, batch: Any, ctx: Any) -> None:
            self.prepared_batches.append(batch)
            self.cur_sl.fill_(int(ctx.batch_meta.seq_lens[0].item()))

        def bind(self, op: str, ctx: Any, *, layer: int | None = None, phase: str = "decode", **kwargs: Any) -> Any:
            self.bound_layers.append(layer)
            if op == "dsa_indexer_topk":
                return self.shared_idx, self.cur_bt, self.cur_sl
            if op == "indexer_rope_write_paged_kv":
                return self.shared_idx, self.cur_slots, self.shared_kv
            return self.shared_kv

    shared_mgr = _CrossLayerSharedDSAState()
    assert isinstance(shared_mgr, StateManager)
    ctx = ExecContext.create("cpu", workspace_bytes=1024 * 1024)
    ctx.batch_meta = BatchMeta(
        positions=torch.tensor([0], dtype=torch.int32),
        slot_mapping=torch.tensor([0], dtype=torch.int32),
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        seq_lens=torch.tensor([7], dtype=torch.int32),
        kda_cache_indices=torch.tensor([0], dtype=torch.int32),
        extra={"engram_keys": torch.tensor([42], dtype=torch.int32)},
    )
    shared_mgr.prepare_step({"req_id": "r0"}, ctx)
    # Two distinct logical layers transparently bind to the SAME shared buffer & manager-owned seq_lens
    kv0 = shared_mgr.bind("dsa_sparse_mla_decode", ctx, layer=3, phase="decode")
    kv1 = shared_mgr.bind("dsa_sparse_mla_decode", ctx, layer=7, phase="decode")
    assert kv0 is kv1 and kv0 is shared_mgr.shared_kv
    _, _, sl_bound = shared_mgr.bind("dsa_indexer_topk", ctx, layer=7, phase="decode")
    assert int(sl_bound[0].item()) == 7 and shared_mgr.bound_layers == [3, 7, 7]

    # 4. Non-layered global state (no `layer` attr) emits bind_state(..., layer=None) and reads BatchMeta.extra
    class _GlobalEngramState:
        def __init__(self) -> None:
            self.table = torch.arange(64, dtype=torch.float32)

        def bind(self, op: str, ctx: Any, *, layer: int | None = None, phase: str = "decode", **kwargs: Any) -> Any:
            assert layer is None
            return self.table[ctx.batch_meta.extra["engram_keys"]]

    g = MacroGraph(model_type="engram_test", hidden_size=16, vocab_size=32)
    x = g.add_input("input_ids", ("T",), "int64")
    y = g.add_node(
        IRNode(
            name="global_mem_read",
            semantic_op="engram_lookup",
            target_lightop="engram_lookup",
            inputs=(x,),
            outputs=(SymbolicTensor("mem_1", ("T", 16), "bf16"),),
            state_name="global_engram",
        )
    )[0]
    g.outputs = (y,)
    dummy_spec = ModelSpec(
        model_type="engram_test",
        hidden_size=16,
        vocab_size=32,
        num_layers=1,
        states=(StateSpec(name="global_engram", manager_kind="global_engram"),),
    )
    custom_art = generate_code(
        spec=dummy_spec,
        phase_graphs={"prefill": g, "decode": g.clone(), "verify": g.clone()},
        workspace_bytes=1024,
    )
    assert "_rt.bind_state(" in custom_art.forward_source
    assert "states['global_engram'], 'engram_lookup', ctx, layer=None" in custom_art.forward_source
    assert "state=global_mem_read_state_view" in custom_art.forward_source
    engram_mgr = _GlobalEngramState()
    bound_val = engram_mgr.bind("engram_lookup", ctx, layer=None, phase="decode")
    assert int(bound_val[0].item()) == 42

    # 5. RequestPageTable + Scheduler propagate arbitrary RadixCache state handles (zero "dsa_kv" hardcoding)
    from lightinfer.config import SchedulerConfig
    from lightinfer.memory.radix_cache import RadixCache
    from lightinfer.runtime.request import Request
    from lightinfer.runtime.scheduler import Scheduler

    rc = RadixCache(state_managers={}, chunk_size=4)
    rc.insert_chunk(rc.root, [10, 20, 30, 40], {"kv_cache": [3, 4], "global_engram": [99]})
    sched = Scheduler(SchedulerConfig(enable_radix_cache=True), radix_cache=rc)
    req = Request(req_id="r-generic", prompt_token_ids=[10, 20, 30, 40, 50])
    sched.add_request(req)
    assert req.page_table.get_handles("kv_cache") == [3, 4]
    assert req.page_table.get_handles("global_engram") == [99]
    assert req.page_table.num_cached_tokens == 4

    # 6. ModelRunner derives RoPE/KV dims purely from StateSpec.meta (never inspects compiled IR nodes)
    import inspect
    from lightinfer.runtime.model_runner import ModelRunner as _MR

    assert "phase_graphs" not in inspect.getsource(_MR._infer_rope_dim)
    assert "phase_graphs" not in inspect.getsource(_MR.init_states)
    assert "gqa_attention" not in inspect.getsource(_MR)


def test_lightcompiler_and_models_have_zero_lightinfer_imports(tmp_path: Path) -> None:
    """Enforce strict unidirectional DAG: lightinfer -> lightcompiler -> lightops, models -> lightcompiler,
    and verify `lightcompiler/config.py` stays model-agnostic (zero GLM-5.3-Flash hardcoding)."""
    repo_root = Path(__file__).resolve().parent.parent
    offenders: list[str] = []
    for pkg_dir in (repo_root / "lightcompiler", repo_root / "models"):
        for py_file in sorted(pkg_dir.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "lightinfer" or alias.name.startswith("lightinfer."):
                            offenders.append(f"{py_file.relative_to(repo_root)}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "lightinfer" or mod.startswith("lightinfer."):
                        offenders.append(f"{py_file.relative_to(repo_root)}:{node.lineno}: from {mod} import ...")
    assert not offenders, "Reverse imports into lightinfer found:\n  " + "\n  ".join(offenders)

    # `lightcompiler/config.py` must be strictly model-agnostic (zero GLM-5.3-Flash fields/paths)
    lc_cfg_src = (repo_root / "lightcompiler" / "config.py").read_text(encoding="utf-8")
    for forbidden in (
        "GLM-5.3-Flash",
        "dsa_layer_indices",
        "num_mhc_streams",
        "kda_head_dim",
        "q_lora_rank",
        "kv_lora_rank",
        "index_topk",
        "is_dsa_layer",
    ):
        assert forbidden not in lc_cfg_src, f"Model-specific symbol {forbidden!r} leaked into lightcompiler/config.py"

    # Backwards-compatible re-exports in lightinfer.config point to the exact compiler-owned classes
    from lightcompiler import config as lc_cfg
    from lightinfer import config as li_cfg

    for cls_name in ("ModelConfig", "ParallelConfig", "FusionConfig", "ForceFuseSpec", "CompileConfig"):
        assert getattr(li_cfg, cls_name) is getattr(lc_cfg, cls_name)

    # HF config.json auto-dispatch: glm5_next -> GLM5NextConfig; generic model -> ModelConfig
    import json

    glm_dir = tmp_path / "hf_glm"
    glm_dir.mkdir()
    (glm_dir / "config.json").write_text(json.dumps({"model_type": "glm5_next", "hidden_size": 4096}), encoding="utf-8")
    loaded_glm = lc_cfg.ModelConfig.from_hf_config(glm_dir)
    assert isinstance(loaded_glm, GLM5NextConfig)
    assert loaded_glm.num_hidden_layers == 45

    gen_dir = tmp_path / "hf_llama"
    gen_dir.mkdir()
    (gen_dir / "config.json").write_text(
        json.dumps({"model_type": "custom_llama", "hidden_size": 2048, "num_hidden_layers": 16, "vocab_size": 32000}),
        encoding="utf-8",
    )
    loaded_gen = lc_cfg.ModelConfig.from_hf_config(gen_dir)
    assert type(loaded_gen) is lc_cfg.ModelConfig
    assert loaded_gen.model_type == "custom_llama" and loaded_gen.num_hidden_layers == 16

    # Standalone CompileConfig compiles glm5_next without touching EngineConfig or lightinfer runtime
    standalone_cfg = lc_cfg.CompileConfig(
        model=GLM5NextConfig(
            num_hidden_layers=4,
            dsa_layer_indices=(1, 3),
            num_dense_layers=1,
            hidden_size=256,
            vocab_size=512,
            intermediate_size=256,
            moe_intermediate_size=128,
            n_routed_experts=8,
            num_experts_per_tok=2,
            num_attention_heads=4,
            q_lora_rank=128,
            kv_lora_rank=128,
            qk_nope_head_dim=128,
            v_head_dim=128,
            index_n_heads=4,
            index_head_dim=128,
            index_topk=8,
            kda_head_dim=64,
        ),
        parallel=lc_cfg.ParallelConfig(tp_size=1),
        workspace_bytes=16 * 1024 * 1024,
        max_prefill_tokens=1024,
    )
    spec = build_model_spec(standalone_cfg)
    art = compile_model_spec(spec, standalone_cfg, runtime_import="import custom_rt as _rt")
    assert "import custom_rt as _rt" in art.forward_source
    assert "lightinfer" not in art.forward_source
    assert art.workspace_bytes >= 16 * 1024 * 1024
    tree = ast.parse(art.forward_source)
    fn_defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for phase_fn in ("forward_prefill", "forward_decode", "forward_verify"):
        assert any(isinstance(n, ast.For) for n in ast.walk(fn_defs[phase_fn]))


def test_colocated_glm5_next_mtp_draft_model_compiles_and_runs_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Draft model (`glm5_next_mtp`) co-located in `models/glm5_next.py`:
    1. Auto-linked from main spec via `draft_model_type` & `build_draft_model_spec`.
    2. Combined 0-GPU verification validates backbone + MTP (1760 Layer-45 keys, deduplicating shared weights).
    3. Automatically inherits TP=4 AllReduce, SymmOutput, DualStream, FP8 Norm, and MoE combine fusions.
    4. Multi-input `(input_ids, hidden_states)` -> multi-output `(logits, next_hidden)` executes prefill + 3-step rollout."""
    from lightcompiler import build_draft_model_spec
    from lightinfer.memory import DSAKVStateManager
    from lightinfer.runtime.context import BatchMeta, ExecContext
    from lightinfer.weights.loader import load_dummy_weights

    monkeypatch.setenv("LIGHTOPS_FORCE_BACKEND", "reference")

    # 1. Full GLM-5.3-Flash TP=4: combined verification & automatic compiler pass inheritance
    full_cfg = EngineConfig(model=GLM5NextConfig(), parallel=ParallelConfig(tp_size=4))
    main_spec = build_model_spec(full_cfg)
    draft_spec = build_draft_model_spec(full_cfg, main_spec)
    assert main_spec.draft_model_type == "glm5_next_mtp"
    assert draft_spec is not None and draft_spec.model_type == "glm5_next_mtp"

    # Count Layer-45 exclusive keys (weight + fp8 scale_inv): exact 1760 keys matching real checkpoint
    l45_keys = {w.key for w in draft_spec.weights if ".layers.45." in w.key} | {
        w.scale_key for w in draft_spec.weights if w.scale_key and ".layers.45." in w.scale_key
    }
    assert len(l45_keys) == 1760

    combined_rep = verify_model_spec(main_spec, full_cfg, companion_specs=(draft_spec,))
    assert combined_rep.ok, combined_rep.errors

    draft_tp4 = compile_model_spec(draft_spec, full_cfg)
    assert set(draft_tp4.phase_graphs.keys()) == {"prefill", "decode"}
    src = draft_tp4.forward_source
    assert "def forward_decode(input_ids, hidden_states, weights, states, ctx):" in src
    assert "def forward_prefill(input_ids, hidden_states, weights, states, ctx):" in src
    assert "def forward_verify(" not in src
    assert "_rt.concat_last(" in src
    assert "fused_rms_norm_fp8_quant" in src
    assert "moe_fp8_w2_combine" in src
    assert "shared_out=" in src
    assert "enter_aux_stream" in src
    assert "symmetric_output_view" in src
    assert "tp_allreduce" in src
    assert "states['mtp_dsa_kv']" in src

    # 2. Tiny TP=1 end-to-end execution sharing ONE WeightStore with main backbone
    tiny_cfg = _tiny_glm_config(tp_size=1)
    tiny_main = build_model_spec(tiny_cfg)
    tiny_draft = build_draft_model_spec(tiny_cfg, tiny_main)
    assert tiny_draft is not None

    # Load main + draft weights into one deduplicated shared WeightStore
    weights = load_dummy_weights(tiny_main, tiny_cfg, companion_specs=(tiny_draft,), device="cpu")

    draft_art = compile_model_spec(tiny_draft, tiny_cfg)
    draft_mod = draft_art.compile_module()

    mtp_st = tiny_draft.states[0]
    mtp_kv = DSAKVStateManager(
        num_dsa_layers=len(mtp_st.layer_indices),
        num_pages=16,
        page_size=tiny_cfg.memory.page_size,
        kv_lora_rank=int(mtp_st.meta["kv_lora_rank"]),
        qk_rope_head_dim=int(mtp_st.meta["qk_rope_head_dim"]),
        index_head_dim=int(mtp_st.meta["index_head_dim"]),
        kv_dtype=torch.bfloat16,
        indexer_dtype=torch.bfloat16,
        layer_indices=mtp_st.layer_indices,
        device="cpu",
        allocate_tensors=True,
    )
    states = {"mtp_dsa_kv": mtp_kv}
    rope_dim = int(mtp_st.meta["rope_dim"])
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))
    pos_all = torch.arange(16, dtype=torch.float32)
    freqs = torch.outer(pos_all, inv_freq)
    cos_table, sin_table = freqs.cos().to(torch.bfloat16), freqs.sin().to(torch.bfloat16)

    # Prefill step: returns sliced logits [1, V] while preserving full [T, H] next_hidden!
    T = 4
    H = tiny_cfg.model.hidden_size
    V = tiny_cfg.model.vocab_size
    pages = mtp_kv.ensure_req("r0", T)
    page_size = tiny_cfg.memory.page_size
    slots_p = torch.tensor(
        [pages[p // page_size] * page_size + (p % page_size) for p in range(T)],
        dtype=torch.int64,
    )
    ctx = ExecContext.create(device="cpu", workspace_bytes=2 * 1024 * 1024)
    ctx.rope_cos = cos_table
    ctx.rope_sin = sin_table
    ctx.batch_meta = BatchMeta(
        positions=torch.arange(T, dtype=torch.int64),
        slot_mapping=slots_p,
        block_table=torch.tensor([pages], dtype=torch.int32),
        seq_lens=torch.tensor([T], dtype=torch.int32),
        kda_cache_indices=torch.zeros((1,), dtype=torch.int32),
        cu_seqlens=torch.tensor([0, T], dtype=torch.int32),
        is_prefill=True,
    )
    mtp_kv.prepare_step("prefill", ctx)
    prompt_ids = torch.tensor([1, 5, 9, 17], dtype=torch.long)
    target_h = torch.randn((T, H), dtype=torch.bfloat16) * 0.1
    logits_p, hidden_p = draft_mod.forward_prefill(prompt_ids, target_h, weights, states, ctx)
    assert logits_p.shape == (1, V)
    assert hidden_p.shape == (T, H)
    assert torch.isfinite(logits_p).all() and torch.isfinite(hidden_p).all()

    # 3-step autoregressive MTP draft rollout feeding `next_hidden` from step k to step k+1
    cur_tok = torch.argmax(logits_p, dim=-1).to(torch.long)
    cur_h = hidden_p[-1:]
    for step in range(3):
        pos = T + step
        pages = mtp_kv.ensure_req("r0", pos + 1)
        slot = pages[pos // page_size] * page_size + (pos % page_size)
        ctx.batch_meta = BatchMeta(
            positions=torch.tensor([pos], dtype=torch.int64),
            slot_mapping=torch.tensor([slot], dtype=torch.int64),
            block_table=torch.tensor([pages], dtype=torch.int32),
            seq_lens=torch.tensor([pos + 1], dtype=torch.int32),
            kda_cache_indices=torch.zeros((1,), dtype=torch.int32),
            is_prefill=False,
        )
        mtp_kv.prepare_step("decode", ctx)
        logits_d, cur_h = draft_mod.forward_decode(cur_tok, cur_h, weights, states, ctx)
        assert logits_d.shape == (1, V) and cur_h.shape == (1, H)
        assert torch.isfinite(logits_d).all() and torch.isfinite(cur_h).all()
        cur_tok = torch.argmax(logits_d, dim=-1).to(torch.long)


def test_mtp_speculative_decoding_exact_greedy_parity_and_replayssm_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EXT-1 + EXT-2 end-to-end verification:
    1. ModelRunner.generate() with MTP enabled matches pure target greedy decode 100% token-for-token.
    2. Explicit 0-match / partial-match / full-match verify rounds prove KDA SSM & conv1d ReplaySSM
       rollback produces bit-exact states matching sequential target decode.
    3. ReplicaDriver streams speculative multi-token deltas matching pure target 100% with zero leaks."""
    from lightinfer.config import SpecConfig
    from lightinfer.runtime.speculator import DraftPacket
    from lightinfer.server import DeltaEvent, EndEvent, ReplicaDriver, SamplingConfig, SubmitRequest

    monkeypatch.setenv("LIGHTOPS_FORCE_BACKEND", "reference")

    base_cfg = _tiny_glm_config(tp_size=1)
    base_cfg.spec = SpecConfig(enabled=False)
    spec_cfg = _tiny_glm_config(tp_size=1)
    spec_cfg.spec = SpecConfig(enabled=True, algorithm="mtp_eagle", num_steps=3, num_draft_tokens=4)

    base_runner = ModelRunner(base_cfg, device="cpu", workspace_bytes=4 * 1024 * 1024)
    spec_runner = ModelRunner(spec_cfg, device="cpu", workspace_bytes=4 * 1024 * 1024)
    assert spec_runner.draft_spec is not None and spec_runner.draft_spec.model_type == "glm5_next_mtp"

    # Share exact same weights (spec_runner loads backbone + MTP into one deduplicated WeightStore)
    shared_weights = spec_runner.load_weights(dummy=True)
    base_runner.weights = shared_weights
    base_runner.init_states(num_kda_slots=4, num_dsa_pages=32, kv_dtype=torch.bfloat16)
    spec_runner.init_states(num_kda_slots=4, num_dsa_pages=32, kv_dtype=torch.bfloat16)
    assert spec_runner.spec_decode_active
    assert "mtp_dsa_kv" in spec_runner.draft_states

    prompt = [1, 7, 13, 42, 99]

    # 1. End-to-end ModelRunner.generate() 100% exact greedy parity
    base_tokens = base_runner.generate(prompt, max_new_tokens=10, temperature=0.0, req_id="base")
    spec_tokens = spec_runner.generate(prompt, max_new_tokens=10, temperature=0.0, req_id="spec")
    assert spec_tokens == base_tokens, f"Speculative mismatch: {spec_tokens} != {base_tokens}"
    assert base_runner.active_request_handles() == {}
    assert spec_runner.active_request_handles() == {}

    # 2. Verify KDA SSM + conv1d bit-exact rollback across 0-match, partial-match (2/3), and full-match (3/3)
    p_tensor = torch.tensor(prompt, dtype=torch.long)
    base_logits = base_runner.prefill(p_tensor, req_id="rb_base")
    t0 = int(torch.argmax(base_logits[-1]).item())
    target_seq = [t0]
    kda_snapshots: dict[int, tuple[torch.Tensor, ...]] = {}
    for step in range(1, 9):
        lg = base_runner.decode_step(torch.tensor([target_seq[-1]], dtype=torch.long), req_id="rb_base")
        target_seq.append(int(torch.argmax(lg[-1]).item()))
        kda_b = base_runner.states["kda_state"]
        slot_b = kda_b._req_handles["rb_base"][0]
        kda_snapshots[step] = (
            kda_b.ssm_buffer[:, slot_b].clone(),
            kda_b.conv_q_buffer[:, slot_b].clone(),
            kda_b.conv_k_buffer[:, slot_b].clone(),
            kda_b.conv_v_buffer[:, slot_b].clone(),
        )
    base_runner.release_req("rb_base")

    # Run spec_runner with controlled drafts to hit all 3 rollback regimes deterministically
    spec_logits = spec_runner.prefill(p_tensor, req_id="rb_spec")
    assert int(torch.argmax(spec_logits[-1]).item()) == t0
    spec_runner.prime_spec_after_prefill("rb_spec", t0, temperature=0.0)

    def _wrong_tok(tok: int) -> int:
        return (tok + 1) % spec_cfg.model.vocab_size

    planned_drafts = [
        [_wrong_tok(target_seq[1]), _wrong_tok(target_seq[2]), _wrong_tok(target_seq[3])],  # 0/3 match -> acc=1 (step 1)
        [target_seq[2], target_seq[3], _wrong_tok(target_seq[4])],                          # 2/3 match -> acc=3 (step 4)
        [target_seq[5], target_seq[6], target_seq[7]],                                      # 3/3 match -> acc=4 (step 8)
    ]
    expected_steps = [(0, 1, target_seq[1:2], 1), (2, 3, target_seq[2:5], 4), (3, 4, target_seq[5:9], 8)]

    orig_propose = spec_runner.speculator.propose
    plan_iter = iter(planned_drafts)

    def _forced_propose(batch: Any, runner: Any, ctx: Any) -> DraftPacket:
        # Still exercise real propose() to verify draft rollout runs cleanly, then substitute planned drafts
        pkt = orig_propose(batch, runner, ctx)
        assert pkt.draft_token_ids.shape == (1, 3)
        forced = next(plan_iter)
        return DraftPacket(
            draft_token_ids=torch.tensor([forced], dtype=torch.long, device=runner.device),
            extra={"req_id": batch["req_id"], "draft_tokens": forced},
        )

    monkeypatch.setattr(spec_runner.speculator, "propose", _forced_propose)
    cur_last = t0
    for exp_matched, exp_acc, exp_toks, target_step_idx in expected_steps:
        res = spec_runner.spec_decode_step(cur_last, req_id="rb_spec", temperature=0.0, num_draft_steps=3)
        assert res.num_matched == exp_matched
        assert res.accept_len == exp_acc
        assert res.accepted_tokens == exp_toks
        cur_last = res.accepted_tokens[-1]

        # KDA SSM + Q/K/V conv1d states must match sequential target decode BIT-FOR-BIT!
        kda_s = spec_runner.states["kda_state"]
        slot_s = kda_s._req_handles["rb_spec"][0]
        exp_ssm, exp_cq, exp_ck, exp_cv = kda_snapshots[target_step_idx]
        torch.testing.assert_close(kda_s.ssm_buffer[:, slot_s], exp_ssm, rtol=0, atol=0)
        torch.testing.assert_close(kda_s.conv_q_buffer[:, slot_s], exp_cq, rtol=0, atol=0)
        torch.testing.assert_close(kda_s.conv_k_buffer[:, slot_s], exp_ck, rtol=0, atol=0)
        torch.testing.assert_close(kda_s.conv_v_buffer[:, slot_s], exp_cv, rtol=0, atol=0)

    monkeypatch.setattr(spec_runner.speculator, "propose", orig_propose)
    spec_runner.release_req("rb_spec")
    assert spec_runner.active_request_handles() == {}

    # 3. ReplicaDriver speculative streaming parity + zero leak
    driver = ReplicaDriver(spec_runner)
    events: list[Any] = []
    driver.submit(
        SubmitRequest(
            req_id="drv_spec",
            prompt_token_ids=prompt,
            sampling=SamplingConfig(temperature=0.0, max_new_tokens=10),
        ),
        events.append,
    )
    while driver.step():
        pass
    streamed = [tok for ev in events if isinstance(ev, DeltaEvent) for tok in ev.token_ids]
    assert streamed == base_tokens
    assert isinstance(events[-1], EndEvent) and events[-1].finish_reason == "length"
    assert driver.spec_steps >= 1
    assert driver.spec_total_draft_tokens > 0
    assert spec_runner.active_request_handles() == {}



