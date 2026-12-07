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


def _tiny_glm_config(*, tp_size: int = 1, disable_fusions: list[str] | None = None) -> EngineConfig:
    return EngineConfig(
        model=ModelConfig(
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
    on_cfg = EngineConfig(parallel=ParallelConfig(tp_size=4))
    off_cfg = EngineConfig(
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
