from __future__ import annotations

from pathlib import Path

import lightops

from lightinfer import EngineConfig, LightEngine
from lightinfer.compiler import compile_model_spec, verify_model_spec
from lightinfer.config import MemoryConfig, SchedulerConfig
from lightinfer.ipc.protocol import (
    GenerateRequestMsg,
    StreamTokenMsg,
    decode_message,
    encode_message,
)
from lightinfer.memory.radix_cache import RadixCache
from lightinfer.plugins import get_ir_passes, load_plugin_file
from lightinfer.plugins.builtin.dsa_kv_state import DSAKVStateManager
from lightinfer.plugins.builtin.kda_state import KDAStateManager
from lightinfer.runtime.request import Request, RequestStatus, SamplingParams
from lightinfer.runtime.scheduler import Scheduler
from lightinfer.specs import build_model_spec


def test_glm5_next_spec_0gpu_static_verification() -> None:
    cfg = EngineConfig()
    spec = build_model_spec(cfg)
    assert spec.num_layers == 45
    assert len(spec.states) == 2

    # 1. Pure symbolic + TP=4 + FP8 block-128 static verification passes with 0 GPUs
    report = verify_model_spec(spec, cfg)
    assert report.ok, report.errors
    assert report.num_expected_keys > 70000
    assert report.num_graph_nodes > 200

    # 2. Catches missing or extra unmapped weights in safetensors index immediately
    all_keys = {w.key for w in spec.weights} | {w.scale_key for w in spec.weights if w.scale_key}
    bad_keys = set(all_keys)
    bad_keys.remove("lm_head.weight")
    bad_keys.add("model.language_model.unexpected_rogue_tensor")
    bad_report = verify_model_spec(spec, cfg, checkpoint_weight_keys=bad_keys)
    assert not bad_report.ok
    assert any("Missing 1 expected weights" in e for e in bad_report.errors)
    assert any("unmapped checkpoint weights" in e for e in bad_report.errors)


def test_compiler_two_level_lowering_and_codegen(tmp_path: Path) -> None:
    cfg = EngineConfig()
    spec = build_model_spec(cfg)
    artifact = compile_model_spec(spec, cfg, emit_probes=True)

    isa = set(lightops.ops.list_isa().keys())
    for phase in ("prefill", "decode", "verify"):
        g = artifact.phase_graphs[phase]
        # Every lowered node strictly targets LightOps ISA
        for node in g.nodes:
            assert node.target_lightop in isa, f"Non-LightOps target: {node.target_lightop}"

    # Verify phase specialization & fusion
    prefill_ops = {n.target_lightop for n in artifact.phase_graphs["prefill"].nodes}
    decode_ops = {n.target_lightop for n in artifact.phase_graphs["decode"].nodes}
    verify_ops = {n.target_lightop for n in artifact.phase_graphs["verify"].nodes}

    assert "kda_chunk_prefill" in prefill_ops
    assert "fp8_grouped_gemm_contiguous" in prefill_ops
    assert "kda_recurrent_decode" in decode_ops
    assert "fp8_grouped_gemm_masked" in decode_ops
    assert "kda_replayssm_verify" in verify_ops
    assert "mhc4_pre_norm_fp8_quant" in decode_ops
    assert "silu_and_mul_fp8_quant" in decode_ops
    assert "tp_allreduce" in decode_ops

    # Verify readable escape-hatch codegen dump
    dumped = artifact.dump(tmp_path)
    src = dumped.read_text(encoding="utf-8")
    assert "def forward_prefill(" in src
    assert "def forward_decode(" in src
    assert "def forward_verify(" in src
    assert "lightops.ops.kda_replayssm_verify" in src
    assert "ctx.record_probe(" in src


def test_dynamic_user_py_plugin_loader(tmp_path: Path) -> None:
    plugin_code = """
from lightinfer.plugins.protocols import register_ir_pass

class DummyHiSparsePass:
    name = "test_hisparse_prefetch_pass"
    stage = "post_lower"
    def run(self, graph, cfg):
        return graph

register_ir_pass(DummyHiSparsePass())
"""
    plugin_file = tmp_path / "my_hisparse_plugin.py"
    plugin_file.write_text(plugin_code, encoding="utf-8")
    load_plugin_file(plugin_file)
    names = [p.name for p in get_ir_passes("post_lower")]
    assert "test_hisparse_prefetch_pass" in names


def test_generic_radix_cache_with_state_managers() -> None:
    dsa = DSAKVStateManager(num_dsa_layers=11, num_pages=16, page_size=4, allocate_tensors=False)
    kda = KDAStateManager(num_kda_layers=34, num_slots=8, allocate_tensors=False)
    cache = RadixCache({"dsa_kv": dsa, "kda_state": kda}, chunk_size=8)

    n1 = cache.insert_chunk(cache.root, list(range(8)), {"dsa_kv": dsa.alloc("r", 2), "kda_state": kda.alloc("r", 1)})
    n2 = cache.insert_chunk(n1, list(range(8, 16)), {"dsa_kv": dsa.alloc("r", 2), "kda_state": kda.alloc("r", 1)})
    assert dsa.num_used == 4 and kda.num_used == 2

    m = cache.match_prefix(list(range(20)))
    assert m.matched_tokens == 16
    assert len(m.accumulated_handles["dsa_kv"]) == 4
    assert len(m.terminal_handles["kda_state"]) == 1

    cache.lock(n2)
    assert cache.evict({"dsa_kv": 2, "kda_state": 1}) == {"dsa_kv": 0, "kda_state": 0}
    cache.unlock(n2)
    assert cache.evict({"dsa_kv": 4, "kda_state": 2}) == {"dsa_kv": 4, "kda_state": 2}
    assert dsa.num_used == 0 and kda.num_used == 0


def test_scheduler_chunked_prefill_and_decode_interleaving() -> None:
    sched = Scheduler(
        SchedulerConfig(
            max_running_requests=2,
            chunked_prefill_size=16,
            prefill_decode_interval=1,
            enable_radix_cache=False,
        )
    )
    r1 = Request("r1", list(range(24)), SamplingParams(max_new_tokens=2))
    r2 = Request("r2", list(range(10)), SamplingParams(max_new_tokens=2))
    sched.add_request(r1)
    sched.add_request(r2)

    b1 = sched.schedule_next()
    assert b1.phase == "prefill" and b1.total_tokens == 16
    sched.commit_prefill(b1)

    b2 = sched.schedule_next()
    assert b2.phase == "prefill" and b2.token_chunks == [(16, 8), (0, 8)]
    sched.commit_prefill(b2)
    assert r1.status == RequestStatus.DECODING

    b3 = sched.schedule_next()
    assert b3.phase == "decode" and [r.req_id for r in b3.requests] == ["r1"]
    finished = sched.commit_decode({"r1": [101, 102]})
    assert [r.req_id for r in finished] == ["r1"]


def test_ipc_and_engine_bootstrap(tmp_path: Path) -> None:
    req = GenerateRequestMsg(req_id="req-1", prompt_token_ids=[1, 2, 3], max_new_tokens=64)
    assert decode_message(encode_message(req)) == req
    tok = StreamTokenMsg(req_id="req-1", token_ids=[42], finished=True, finish_reason="eos")
    assert decode_message(encode_message(tok)) == tok

    cfg = EngineConfig(
        memory=MemoryConfig(page_size=64, kda_checkpoint_chunk_size=128),
        dump_generated_dir=str(tmp_path),
    )
    engine = LightEngine(cfg, num_dsa_pages=64, num_kda_slots=16, allocate_kv_tensors=False)
    submitted = engine.submit("req-0", list(range(300)))
    assert submitted.prompt_len == 300
    assert (tmp_path / "generated_glm5_next_forward.py").exists()
    assert engine.worker.runner.speculator is not None
    assert engine.worker.runner.speculator.num_verify_tokens == 6
