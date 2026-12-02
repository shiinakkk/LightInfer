from __future__ import annotations

import pytest

from lightinfer import EngineConfig, LightEngine
from lightinfer.config import MemoryConfig, SchedulerConfig
from lightinfer.ipc.protocol import (
    GenerateRequestMsg,
    StreamTokenMsg,
    decode_message,
    encode_message,
)
from lightinfer.memory.dsa_kv_pool import DSAKVPool
from lightinfer.memory.hybrid_radix import HybridRadixCache
from lightinfer.memory.kda_state_pool import KDAStatePool
from lightinfer.model.glm5_next import GLM5NextForCausalLM
from lightinfer.runtime.request import Request, RequestStatus, SamplingParams
from lightinfer.runtime.scheduler import Scheduler


def test_glm5_next_hybrid_layer_topology() -> None:
    cfg = EngineConfig()
    model = GLM5NextForCausalLM(cfg)
    summary = model.summary()
    assert summary == {
        "total_layers": 45,
        "kda_layers": 34,
        "dsa_layers": 11,
        "dense_layers": 3,
        "moe_layers": 42,
    }
    assert model.mtp_head is not None


def test_hybrid_radix_match_lock_and_atomic_evict() -> None:
    dsa_pool = DSAKVPool(
        num_dsa_layers=11,
        num_pages=16,
        page_size=4,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        index_head_dim=128,
        allocate_tensors=False,
    )
    kda_pool = KDAStatePool(
        num_kda_layers=34,
        num_slots=8,
        num_heads_per_rank=16,
        head_dim=128,
        allocate_tensors=False,
    )
    cache = HybridRadixCache(dsa_pool, kda_pool, chunk_size=8)  # 2 DSA pages + 1 KDA slot per chunk

    # Insert two chunks forming a 16-token prefix
    c1 = list(range(8))
    c2 = list(range(8, 16))
    n1 = cache.insert_chunk(cache.root, c1, dsa_pool.alloc(2), kda_pool.alloc_slot())
    n2 = cache.insert_chunk(n1, c2, dsa_pool.alloc(2), kda_pool.alloc_slot())
    assert dsa_pool.num_used_pages == 4
    assert kda_pool.num_used_slots == 2

    # Match 20-token prompt -> aligns cleanly to 16-token KDA checkpoint
    m = cache.match_prefix(list(range(20)))
    assert m.matched_tokens == 16
    assert len(m.dsa_pages) == 4
    assert m.kda_checkpoint_slot == n2.kda_checkpoint_slot

    # Lock n2 -> eviction must skip locked path
    cache.lock(n2)
    freed_p, freed_s = cache.evict(min_dsa_pages=2, min_kda_slots=1)
    assert (freed_p, freed_s) == (0, 0)

    # Unlock -> atomic LRU eviction frees both DSA pages and KDA slots
    cache.unlock(n2)
    freed_p, freed_s = cache.evict(min_dsa_pages=4, min_kda_slots=2)
    assert (freed_p, freed_s) == (4, 2)
    assert dsa_pool.num_used_pages == 0
    assert kda_pool.num_used_slots == 0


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

    # Step 1: prefill budget=16 -> takes 16 tokens from r1
    b1 = sched.schedule_next()
    assert b1.phase == "prefill"
    assert b1.total_tokens == 16
    assert b1.token_chunks == [(0, 16)]
    sched.commit_prefill(b1)
    assert r1.status == RequestStatus.PREFILLING

    # Step 2: prefill budget=16 -> finishes remaining 8 tokens of r1 + 8 tokens of r2
    b2 = sched.schedule_next()
    assert b2.phase == "prefill"
    assert b2.total_tokens == 16
    assert b2.token_chunks == [(16, 8), (0, 8)]
    sched.commit_prefill(b2)
    assert r1.status == RequestStatus.DECODING
    assert r2.status == RequestStatus.PREFILLING

    # Step 3: prefill_decode_interval=1 -> runs decode for r1 before finishing r2's prefill
    b3 = sched.schedule_next()
    assert b3.phase == "decode"
    assert [r.req_id for r in b3.requests] == ["r1"]
    finished = sched.commit_decode({"r1": [101, 102]})
    assert [r.req_id for r in finished] == ["r1"]
    assert r1.status == RequestStatus.FINISHED


def test_ipc_protocol_roundtrip() -> None:
    req = GenerateRequestMsg(req_id="req-1", prompt_token_ids=[1, 2, 3], max_new_tokens=64)
    assert decode_message(encode_message(req)) == req

    tok = StreamTokenMsg(req_id="req-1", token_ids=[42, 43], finished=True, finish_reason="eos")
    assert decode_message(encode_message(tok)) == tok


def test_engine_bootstrap_and_cuda_graph_bucket() -> None:
    cfg = EngineConfig(memory=MemoryConfig(page_size=64, kda_checkpoint_chunk_size=128))
    engine = LightEngine(cfg, num_dsa_pages=64, num_kda_slots=16, allocate_kv_tensors=False)
    req = engine.submit("req-0", list(range(300)))
    assert req.prompt_len == 300
    assert engine.worker.runner.cuda_graph.select_decode_bucket(1) == 1
    assert engine.worker.runner.cuda_graph.select_decode_bucket(10) == 12
    assert engine.worker.runner.cuda_graph.select_decode_bucket(33) is None
    assert engine.worker.runner.spec_runner.num_verify_tokens == 6
