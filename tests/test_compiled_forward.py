from __future__ import annotations

import ast
import re
import sys
from types import SimpleNamespace

import pytest
import torch

from lightinfer.config import EngineConfig, ModelConfig, ParallelConfig
from lightinfer.runtime.model_runner import ModelRunner
from models.glm5_next import GLM5NextConfig


def _tiny_glm_config() -> EngineConfig:
    return EngineConfig(
        model=GLM5NextConfig(
            model_type="glm5_next",
            num_hidden_layers=6,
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
            dsa_layer_indices=(1, 4),
            vocab_size=512,
        ),
        parallel=ParallelConfig(tp_size=1),
    )


def test_compiled_glm5_next_end_to_end_prefill_and_decode() -> None:
    """Verify lightcompiler-generated forward_prefill and forward_decode execute end-to-end."""
    cfg = _tiny_glm_config()
    runner = ModelRunner(cfg, device="cpu", workspace_bytes=4 * 1024 * 1024)
    runner.load_weights(dummy=True)
    runner.init_states(num_kda_slots=4, num_dsa_pages=16, kv_dtype=torch.bfloat16)

    assert "lightops.ops.mhc4_pre_norm_fp8_quant" in runner.artifact.forward_source
    assert "lightops.ops.kda_chunk_prefill" in runner.artifact.forward_source
    assert "lightops.ops.dsa_sparse_mla_decode" in runner.artifact.forward_source

    prompt = [1, 7, 13, 42, 99]
    out_tokens = runner.generate(prompt, max_new_tokens=4, temperature=0.0)
    assert len(out_tokens) == 4
    assert all(0 <= t < 512 for t in out_tokens)


def test_glm_layer_loop_matches_unrolled_logits_and_state(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightcompiler import compile_model_spec

    monkeypatch.setenv("LIGHTOPS_FORCE_BACKEND", "reference")
    cfg = _tiny_glm_config()
    loop = ModelRunner(cfg, device="cpu", workspace_bytes=4 * 1024 * 1024)
    reference = ModelRunner(cfg, device="cpu", workspace_bytes=4 * 1024 * 1024)
    unrolled = compile_model_spec(reference.spec, cfg, unroll_layers=True).compile_module()
    reference.forward_prefill = unrolled.forward_prefill
    reference.forward_decode = unrolled.forward_decode
    reference.forward_verify = unrolled.forward_verify
    assert any(isinstance(node, ast.For) for node in ast.walk(ast.parse(loop.artifact.forward_source)))
    reference.weights = loop.load_weights(dummy=True)
    for runner in (loop, reference):
        runner.init_states(num_kda_slots=2, num_dsa_pages=2, kv_dtype=torch.bfloat16)

    def steps(runner):
        yield runner.prefill(torch.tensor([1, 7, 13, 42, 99]))
        for token in (19, 203):
            yield runner.decode_step(torch.tensor([token]))
        # A single verification token uses the same positions, slots and page-table layout as decode.
        runner.forward_decode = runner.forward_verify
        yield runner.decode_step(torch.tensor([61]))

    state_fields = {
        "kda_state": ("ssm_buffer", "conv_q_buffer", "conv_k_buffer", "conv_v_buffer", "replay_ring"),
        "dsa_kv": ("kv_buffer", "indexer_buffer"),
    }
    for logits, expected in zip(steps(loop), steps(reference), strict=True):
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        for state, fields in state_fields.items():
            for field in fields:
                actual = getattr(loop.states[state], field)
                baseline = getattr(reference.states[state], field)
                torch.testing.assert_close(actual, baseline, atol=0, rtol=0)


def test_compact_forward_loops_over_custom_mixer_layers() -> None:
    from lightcompiler import compile_model_spec
    from lightcompiler.ir import MacroGraph
    from lightcompiler.frontend import ModelSpec, WeightSpec

    graph = MacroGraph("tiny_mixer", hidden_size=2, vocab_size=2)
    ids = graph.add_input("input_ids", ("T",), "int64")
    weights = {
        "table": torch.tensor([[1, 2], [-2, 3]], dtype=torch.bfloat16),
        "head": torch.tensor([[1, -1], [2, 1]], dtype=torch.bfloat16),
    }
    mixers = torch.tensor(
        [[[1, 1], [0, 1]], [[2, 0], [1, 1]], [[0, 1], [1, -1]]], dtype=torch.bfloat16
    )
    with graph.scope("embedding"):
        x = graph.embedding(ids, "table")
    for i, weight in enumerate(mixers):
        key = f"layers.{i}.mixer.weight"
        weights[key] = weight
        with graph.scope(f"layers.{i}.mixer"):
            x = graph.linear(x, key, out_dim=2, name=f"l{i}_mix", result_name="hidden")
    with graph.scope("output"):
        graph.outputs = (graph.linear(x, "head", out_dim=2, name="head"),)

    model = ModelConfig(model_type="tiny_mixer", num_hidden_layers=3, hidden_size=2, vocab_size=2)
    cfg = EngineConfig(model=model, parallel=ParallelConfig(tp_size=1))
    spec = ModelSpec(
        graph.model_type, 3, 2, 2, build_graph=lambda _: graph,
        weights=[WeightSpec(k, tuple(v.shape), "bf16") for k, v in weights.items()],
    )
    artifact = compile_model_spec(spec, cfg)
    fn = next(n for n in ast.parse(artifact.forward_source).body
              if isinstance(n, ast.FunctionDef) and n.name == "forward_decode")
    assert any(isinstance(n, ast.For) for n in ast.walk(fn))
    tokens = torch.tensor([1, 0])
    expected = weights["table"][tokens]
    for weight in (*mixers, weights["head"]):
        expected = expected @ weight.T
    torch.testing.assert_close(artifact.get_phase_fn("decode")(tokens, weights, {}, None), expected)


def test_runtime_symmetric_output_view_contract() -> None:
    import lightops
    from lightinfer.runtime.execution import symmetric_output_view

    x = torch.tensor([[1.0], [-2.0]], dtype=torch.bfloat16).expand(-1, 128)
    fp8, scale = lightops.ops.fp8_dynamic_quant(x)
    torch.testing.assert_close(fp8.float() * scale, x.float())
    ctx = SimpleNamespace(symm_buf=torch.zeros(8, dtype=x.dtype))
    view = symmetric_output_view(ctx, 2, 3, x.dtype)
    assert view is not None
    view.fill_(1)
    assert ctx.symm_buf.tolist() == [1] * 6 + [0] * 2


def test_colliding_model_names_keep_distinct_values_and_original_probe_labels() -> None:
    from lightcompiler import compile_model_spec
    from lightcompiler.ir import MacroGraph
    from lightcompiler.frontend import ModelSpec, WeightSpec

    graph = MacroGraph("colliding_names", hidden_size=2, vocab_size=3)
    tokens = graph.add_input("input_ids", ("T",), "int64")
    hidden = graph.embedding(tokens, "table")
    left = graph.linear(hidden, "identity", out_dim=2, name="branch.proj")
    right = graph.linear(hidden, "swap", out_dim=2, name="branch-proj")
    last = graph.linear(left, "negative", out_dim=2, name="branch.proj")
    graph.outputs = (left, right, last)

    ident = torch.eye(2, dtype=torch.bfloat16)
    table = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.bfloat16)
    weights = {"table": table, "identity": ident, "swap": ident.flip(0), "negative": -ident}
    spec = ModelSpec(
        model_type=graph.model_type,
        num_layers=0,
        hidden_size=graph.hidden_size,
        vocab_size=graph.vocab_size,
        weights=[WeightSpec(k, tuple(v.shape), "bf16") for k, v in weights.items()],
        build_graph=lambda _: graph,
    )
    cfg = EngineConfig(parallel=ParallelConfig(tp_size=1))
    artifact = compile_model_spec(spec, cfg, emit_probes=True)
    probes = []
    ctx = SimpleNamespace(record_probe=lambda label, value: probes.append((label, value)))
    ids = torch.tensor([2, 0])
    outputs = artifact.get_phase_fn("decode")(ids, weights, {}, ctx)

    logical_names = ["embed", "branch.proj", "branch-proj", "branch.proj"]
    assert [node.name for node in artifact.phase_graphs["decode"].nodes] == logical_names
    assert [name for name, _ in probes] == logical_names
    expected = (table[ids], table[ids].flip(-1), -table[ids])
    torch.testing.assert_close(outputs, expected)
    torch.testing.assert_close(tuple(value for _, value in probes), (table[ids], *expected))


def test_wrapped_single_output_keeps_the_batch_dimension() -> None:
    from lightcompiler import compile_model_spec
    from lightcompiler.ir import MacroGraph
    from lightcompiler.frontend import ModelSpec

    graph = MacroGraph("sampling", hidden_size=2, vocab_size=2)
    logits = graph.add_input("input_ids", ("B", 2), "fp32")
    with graph.scope("replica.target_model.output.token_processor"):
        tokens = graph.op(
            "sample_tokens", logits, name="sample", out_shape=("B",), out_dtype="int32",
            result_name="sampled_token_for_each_sequence_in_the_current_decode_batch",
        )
    graph.outputs = (tokens,)
    spec = ModelSpec("sampling", 0, 2, 2, build_graph=lambda _: graph)
    artifact = compile_model_spec(spec, EngineConfig(parallel=ParallelConfig(tp_size=1)))

    # Each row has exactly one possible token, even with nonzero sampling temperature.
    scores = torch.tensor([[float("-inf"), 0.0], [0.0, float("-inf")]])
    sampled = artifact.get_phase_fn("decode")(scores, {}, {}, None)
    torch.testing.assert_close(sampled, torch.tensor([1, 0], dtype=torch.int32))


def test_tp_allreduce_rebinds_only_when_ir_reuses_the_input(monkeypatch: pytest.MonkeyPatch) -> None:
    import lightops

    from lightcompiler import compile_model_spec
    from lightcompiler.ir import MacroGraph
    from lightcompiler.frontend import ModelSpec, WeightSpec

    graph = MacroGraph("reductions", hidden_size=2, vocab_size=2)
    x = graph.add_input("input_ids", ("T", 1), "bf16")
    # The TP pass reduces the projection in place in the IR; the next reduction is a new value.
    projection = graph.linear(x, "proj", out_dim=2, role="dense_row", name="projection")
    other = graph.op("tp_allreduce", projection, name="other")
    graph.outputs = (projection, other)
    spec = ModelSpec("reductions", 1, 2, 2, weights=[WeightSpec("proj", (2, 2), "bf16", "dense_row")],
                     build_graph=lambda _: graph)
    artifact = compile_model_spec(spec, EngineConfig(parallel=ParallelConfig(tp_size=2)))
    assert re.search(r"\bprojection = lightops\.ops\.tp_allreduce\(\s*projection,", artifact.forward_source)
    assert not re.search(r"\bdel projection\b", artifact.forward_source)

    # Return a new tensor so accidental reuse of a rank-local or overwritten value is observable.
    monkeypatch.setattr(lightops.ops, "tp_allreduce", lambda tensor, **_: tensor * 2)
    ctx = SimpleNamespace(tp_group=None, symm_buf=None, symm_group_name=None, symm_hdl=None)
    weights = {"proj": torch.tensor([[2], [3]], dtype=torch.bfloat16)}
    forward = artifact.get_phase_fn("decode")
    reduced, reduced_again = forward(torch.tensor([[1], [2]], dtype=torch.bfloat16), weights, {}, ctx)
    expected = torch.tensor([[4, 6], [8, 12]], dtype=torch.bfloat16)
    torch.testing.assert_close((reduced, reduced_again), (expected, 2 * expected))
