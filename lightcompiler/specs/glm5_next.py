"""Level-1 Declarative Model Spec for GLM-5.3-Flash (glm5_next, 320B-A18B FP8).

Verified against /mnt/develop/models/GLM-5.3-Flash/{config.json, model.safetensors.index.json}:
- 45 backbone layers: 34x KDA (BF16 projections + k=4 conv1d) + 11x DSA (FP8 MLA + BF16 Indexer)
- Layer 0-2 Dense FFN (FP8 12288) + Layer 3-44 MoE (FP8 288 routed + 1 shared, moe_inter=2048, top-8)
- 4-stream mHC on all 45 layers (FP32 hc_{attn,ffn}_{base,fn,scale})
- Layer 45 MTP draft head (DSA + MoE 288+1, no mHC)
"""

from __future__ import annotations

from lightcompiler.ir import MacroGraph, SymbolicTensor
from lightinfer.config import EngineConfig
from lightcompiler.specs.base import ModelSpec, StateSpec, WeightSpec, register_model_spec


def _fp8(key: str, shape: tuple[int, ...], role: str = "replicated", pack_group: str | None = None) -> WeightSpec:
    return WeightSpec(
        key=key,
        shape=shape,
        dtype="fp8_e4m3",
        role=role,  # type: ignore[arg-type]
        has_fp8_scale=True,
        scale_key=f"{key}_scale_inv",
        pack_group=pack_group,
    )


def _bf16(key: str, shape: tuple[int, ...], role: str = "replicated") -> WeightSpec:
    return WeightSpec(key=key, shape=shape, dtype="bf16", role=role)  # type: ignore[arg-type]


def _fp32(key: str, shape: tuple[int, ...]) -> WeightSpec:
    return WeightSpec(key=key, shape=shape, dtype="fp32", role="replicated")


def _build_glm5_next_graph(cfg: EngineConfig) -> MacroGraph:
    m = cfg.model
    g = MacroGraph(model_type=m.model_type, hidden_size=m.hidden_size, vocab_size=m.vocab_size)
    tokens = g.add_input("input_ids", ("T",), "int64")
    h = g.embedding(tokens, "model.language_model.embed_tokens.weight")

    def _layer(i: int, x: SymbolicTensor) -> SymbolicTensor:
        p = f"model.language_model.layers.{i}"
        h_pre = g.mhc4_pre(x, (f"{p}.hc_attn_base", f"{p}.hc_attn_fn", f"{p}.hc_attn_scale"), layer=i, sinkhorn_iters=m.hc_sinkhorn_iters, name=f"l{i}_mhc_attn_pre")
        h_norm = g.rms_norm(h_pre, f"{p}.input_layernorm.weight", eps=m.rms_norm_eps, name=f"l{i}_input_norm")

        if m.is_dsa_layer(i):
            attn = g.attention_dsa(
                h_norm,
                (f"{p}.self_attn.q_a_proj.weight", f"{p}.self_attn.q_b_proj.weight", f"{p}.self_attn.kv_a_proj_with_mqa.weight", f"{p}.self_attn.kv_b_proj.weight", f"{p}.self_attn.o_proj.weight"),
                name=f"l{i}_dsa_attn", layer=i, index_topk=m.index_topk, kv_lora_rank=m.kv_lora_rank, mla_nope=m.mla_nope,
            )
        else:
            attn = g.attention_kda(
                h_norm,
                (f"{p}.self_attn.q_proj.weight", f"{p}.self_attn.k_proj.weight", f"{p}.self_attn.v_proj.weight", f"{p}.self_attn.o_proj.weight"),
                name=f"l{i}_kda_attn", layer=i, short_conv_k=m.short_conv_kernel_size,
            )

        h_mid = g.mhc4_post(x, attn, layer=i, name=f"l{i}_mhc_attn_post")
        f_pre = g.mhc4_pre(h_mid, (f"{p}.hc_ffn_base", f"{p}.hc_ffn_fn", f"{p}.hc_ffn_scale"), layer=i, sinkhorn_iters=m.hc_sinkhorn_iters, name=f"l{i}_mhc_ffn_pre")
        f_norm = g.rms_norm(f_pre, f"{p}.post_attention_layernorm.weight", eps=m.rms_norm_eps, name=f"l{i}_post_attn_norm")

        if m.is_moe_layer(i):
            ffn = g.moe_ffn(
                f_norm,
                (f"{p}.mlp.gate.weight", f"{p}.mlp.shared_experts.gate_proj.weight", f"{p}.mlp.experts.0.gate_proj.weight"),
                name=f"l{i}_moe", layer=i, n_experts=m.n_routed_experts, topk=m.num_experts_per_tok, swiglu_limit=m.swiglu_limit, routed_scaling_factor=m.routed_scaling_factor,
            )
        else:
            gu = g.linear(f_norm, (f"{p}.mlp.gate_proj.weight", f"{p}.mlp.up_proj.weight"), out_dim=2 * m.intermediate_size, role="dense_col", weight_quant="fp8_e4m3", name=f"l{i}_dense_w13")
            act = g.silu_and_mul(gu, swiglu_limit=m.swiglu_limit, next_is_fp8=True, name=f"l{i}_dense_act")
            ffn = g.linear(act, f"{p}.mlp.down_proj.weight", out_dim=m.hidden_size, role="dense_row", weight_quant="fp8_e4m3", name=f"l{i}_dense_w2")

        return g.mhc4_post(h_mid, ffn, layer=i, name=f"l{i}_mhc_ffn_post")

    h = g.repeat_layers(m.num_hidden_layers, h, _layer)
    h_final = g.rms_norm(h, "model.language_model.norm.weight", eps=m.rms_norm_eps, name="final_norm")
    logits = g.linear(h_final, "lm_head.weight", out_dim=m.vocab_size, role="replicated", weight_quant="bf16", name="lm_head")
    g.outputs = (logits,)
    return g


@register_model_spec("glm5_next")
def build_glm5_next_spec(cfg: EngineConfig) -> ModelSpec:
    m = cfg.model
    weights: list[WeightSpec] = [
        _bf16("model.language_model.embed_tokens.weight", (m.vocab_size, m.hidden_size)),
        _bf16("model.language_model.norm.weight", (m.hidden_size,)),
        _bf16("lm_head.weight", (m.vocab_size, m.hidden_size)),
    ]

    for layer in range(m.num_hidden_layers):
        p = f"model.language_model.layers.{layer}"
        # 4-stream mHC parameters (hc_base/hc_scale FP32, hc_fn [24, 4*H] BF16)
        for sub in ("attn", "ffn"):
            weights.append(_fp32(f"{p}.hc_{sub}_base", (24,)))
            weights.append(_bf16(f"{p}.hc_{sub}_fn", (24, m.num_mhc_streams * m.hidden_size)))
            weights.append(_fp32(f"{p}.hc_{sub}_scale", (3,)))
        weights.append(_bf16(f"{p}.input_layernorm.weight", (m.hidden_size,)))
        weights.append(_bf16(f"{p}.post_attention_layernorm.weight", (m.hidden_size,)))

        if m.is_dsa_layer(layer):
            weights.extend(
                [
                    _fp8(f"{p}.self_attn.q_a_proj.weight", (m.q_lora_rank, m.hidden_size)),
                    _bf16(f"{p}.self_attn.q_a_layernorm.weight", (m.q_lora_rank,)),
                    _fp8(f"{p}.self_attn.q_b_proj.weight", (m.num_attention_heads * m.qk_nope_head_dim, m.q_lora_rank), role="attn_col"),
                    _fp8(f"{p}.self_attn.kv_a_proj_with_mqa.weight", (m.kv_lora_rank, m.hidden_size)),
                    _bf16(f"{p}.self_attn.kv_a_layernorm.weight", (m.kv_lora_rank,)),
                    _bf16(f"{p}.self_attn.kv_b_proj.weight", (m.num_attention_heads * (m.qk_nope_head_dim + m.v_head_dim), m.kv_lora_rank), role="attn_col"),
                    _fp8(f"{p}.self_attn.o_proj.weight", (m.hidden_size, m.num_attention_heads * m.v_head_dim), role="attn_row"),
                    # DSA Indexer (BF16)
                    _bf16(f"{p}.self_attn.indexer.wq_b.weight", (m.index_n_heads * m.index_head_dim, m.q_lora_rank)),
                    _bf16(f"{p}.self_attn.indexer.wk.weight", (m.index_head_dim, m.hidden_size)),
                    _bf16(f"{p}.self_attn.indexer.k_norm.weight", (m.index_head_dim,)),
                    _bf16(f"{p}.self_attn.indexer.k_norm.bias", (m.index_head_dim,)),
                    _bf16(f"{p}.self_attn.indexer.weights_proj.weight", (m.index_n_heads, m.hidden_size)),
                    _bf16(f"{p}.self_attn.indexer.index_kpool_compress_ape", (m.index_kpool, m.index_head_dim)),
                    _bf16(f"{p}.self_attn.indexer.index_kpool_compress_gate", (m.index_head_dim, m.hidden_size)),
                ]
            )
        else:
            # KDA (34 layers, all projections BF16)
            kda_dim = m.num_attention_heads * m.kda_head_dim
            weights.extend(
                [
                    _bf16(f"{p}.self_attn.q_proj.weight", (kda_dim, m.hidden_size), role="attn_col"),
                    _bf16(f"{p}.self_attn.k_proj.weight", (kda_dim, m.hidden_size), role="attn_col"),
                    _bf16(f"{p}.self_attn.v_proj.weight", (kda_dim, m.hidden_size), role="attn_col"),
                    _bf16(f"{p}.self_attn.o_proj.weight", (m.hidden_size, kda_dim), role="attn_row"),
                    _bf16(f"{p}.self_attn.o_norm.weight", (m.kda_head_dim,)),
                    _bf16(f"{p}.self_attn.q_conv1d.weight", (kda_dim, m.short_conv_kernel_size), role="attn_col"),
                    _bf16(f"{p}.self_attn.k_conv1d.weight", (kda_dim, m.short_conv_kernel_size), role="attn_col"),
                    _bf16(f"{p}.self_attn.v_conv1d.weight", (kda_dim, m.short_conv_kernel_size), role="attn_col"),
                    _bf16(f"{p}.self_attn.b_proj.weight", (m.num_attention_heads, m.hidden_size), role="attn_col"),
                    _fp32(f"{p}.self_attn.A_log", (m.num_attention_heads,)),
                    _fp32(f"{p}.self_attn.dt_bias", (kda_dim,)),
                    _bf16(f"{p}.self_attn.f_a_proj.weight", (m.kda_head_dim, m.hidden_size)),
                    _bf16(f"{p}.self_attn.f_b_proj.weight", (kda_dim, m.kda_head_dim), role="attn_col"),
                    _bf16(f"{p}.self_attn.g_a_proj.weight", (m.kda_head_dim, m.hidden_size)),
                    _bf16(f"{p}.self_attn.g_b_proj.weight", (kda_dim, m.kda_head_dim), role="attn_col"),
                ]
            )

        if m.is_moe_layer(layer):
            weights.extend(
                [
                    _bf16(f"{p}.mlp.gate.weight", (m.n_routed_experts, m.hidden_size)),
                    _fp32(f"{p}.mlp.gate.e_score_correction_bias", (m.n_routed_experts,)),
                    _fp8(f"{p}.mlp.shared_experts.gate_proj.weight", (m.moe_intermediate_size, m.hidden_size), role="dense_col", pack_group="shared_w13"),
                    _fp8(f"{p}.mlp.shared_experts.up_proj.weight", (m.moe_intermediate_size, m.hidden_size), role="dense_col", pack_group="shared_w13"),
                    _fp8(f"{p}.mlp.shared_experts.down_proj.weight", (m.hidden_size, m.moe_intermediate_size), role="dense_row"),
                ]
            )
            for e in range(m.n_routed_experts):
                weights.extend(
                    [
                        _fp8(f"{p}.mlp.experts.{e}.gate_proj.weight", (m.moe_intermediate_size, m.hidden_size), role="moe_expert_col", pack_group=f"l{layer}_w13"),
                        _fp8(f"{p}.mlp.experts.{e}.up_proj.weight", (m.moe_intermediate_size, m.hidden_size), role="moe_expert_col", pack_group=f"l{layer}_w13"),
                        _fp8(f"{p}.mlp.experts.{e}.down_proj.weight", (m.hidden_size, m.moe_intermediate_size), role="moe_expert_row"),
                    ]
                )
        else:
            weights.extend(
                [
                    _fp8(f"{p}.mlp.gate_proj.weight", (m.intermediate_size, m.hidden_size), role="dense_col", pack_group=f"l{layer}_w13"),
                    _fp8(f"{p}.mlp.up_proj.weight", (m.intermediate_size, m.hidden_size), role="dense_col", pack_group=f"l{layer}_w13"),
                    _fp8(f"{p}.mlp.down_proj.weight", (m.hidden_size, m.intermediate_size), role="dense_row"),
                ]
            )

    states = [
        StateSpec(
            name="dsa_kv",
            manager_kind="dsa_kv",
            layer_indices=m.dsa_layer_indices,
            supports_prefix_cache=True,
            supports_spec_rollback=True,
        ),
        StateSpec(
            name="kda_state",
            manager_kind="kda_state",
            layer_indices=tuple(i for i in range(m.num_hidden_layers) if not m.is_dsa_layer(i)),
            supports_prefix_cache=True,
            supports_spec_rollback=True,
        ),
    ]

    return ModelSpec(
        model_type=m.model_type,
        num_layers=m.num_hidden_layers,
        hidden_size=m.hidden_size,
        vocab_size=m.vocab_size,
        weights=weights,
        states=states,
        build_graph=_build_glm5_next_graph,
    )
