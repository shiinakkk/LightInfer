from __future__ import annotations

import torch

from lightinfer.config import EngineConfig, ModelConfig, ParallelConfig
from lightinfer.runtime.model_runner import ModelRunner


def test_compiled_glm5_next_end_to_end_prefill_and_decode() -> None:
    """Verify lightcompiler-generated forward_prefill and forward_decode execute end-to-end."""
    cfg = EngineConfig(
        model=ModelConfig(
            model_type="glm5_next",
            num_hidden_layers=4,
            hidden_size=256,
            intermediate_size=512,
            moe_intermediate_size=256,
            num_attention_heads=4,
            q_lora_rank=256,
            kv_lora_rank=128,
            qk_nope_head_dim=64,
            v_head_dim=64,
            kda_head_dim=64,
            index_n_heads=4,
            index_head_dim=32,
            index_topk=16,
            n_routed_experts=4,
            num_experts_per_tok=2,
            num_dense_layers=1,
            dsa_layer_indices=(3,),
            vocab_size=512,
        ),
        parallel=ParallelConfig(tp_size=1),
    )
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
