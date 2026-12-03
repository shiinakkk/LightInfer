"""Level-1 Declarative Model Spec for GLM-5.3-Flash (glm5_next, 320B-A18B FP8).

Verified against /mnt/develop/models/GLM-5.3-Flash/{config.json, model.safetensors.index.json}:
- 45 backbone layers: 34x KDA (BF16 projections + k=4 conv1d) + 11x DSA (FP8 MLA + BF16 Indexer)
- Layer 0-2 Dense FFN (FP8 12288) + Layer 3-44 MoE (FP8 288 routed + 1 shared, moe_inter=2048, top-8)
- 4-stream mHC on all 45 layers (FP32 hc_{attn,ffn}_{base,fn,scale})
- Layer 45 MTP draft head (DSA + MoE 288+1, no mHC)
"""

from __future__ import annotations

from lightinfer.compiler.ir import IRNode, MacroGraph, SymbolicTensor
from lightinfer.config import EngineConfig
from lightinfer.specs.base import ModelSpec, StateSpec, WeightSpec, register_model_spec


def _fp8(key: str, shape: tuple[int, ...], shard: str = "replicated", pack_group: str | None = None) -> WeightSpec:
    return WeightSpec(
        key=key,
        shape=shape,
        dtype="fp8_e4m3",
        shard=shard,  # type: ignore[arg-type]
        has_fp8_scale=True,
        scale_key=f"{key}_scale_inv",
        pack_group=pack_group,
    )


def _bf16(key: str, shape: tuple[int, ...], shard: str = "replicated") -> WeightSpec:
    return WeightSpec(key=key, shape=shape, dtype="bf16", shard=shard)  # type: ignore[arg-type]


def _fp32(key: str, shape: tuple[int, ...]) -> WeightSpec:
    return WeightSpec(key=key, shape=shape, dtype="fp32", shard="replicated")


def _build_glm5_next_graph(cfg: EngineConfig) -> MacroGraph:
    m = cfg.model
    g = MacroGraph(model_type=m.model_type, hidden_size=m.hidden_size, vocab_size=m.vocab_size)
    tokens = g.add_input("input_ids", ("T",), "int64")
    h = g.add_node(
        IRNode(
            name="embed",
            semantic_op="embedding",
            inputs=(tokens,),
            outputs=(SymbolicTensor("h_0", ("T", m.hidden_size), "bf16"),),
            weights=("model.language_model.embed_tokens.weight",),
        )
    )[0]

    for layer in range(m.num_hidden_layers):
        p = f"model.language_model.layers.{layer}"
        is_dsa = m.is_dsa_layer(layer)
        is_moe = m.is_moe_layer(layer)

        # 4-stream mHC pre-combine + RMSNorm (compiler lowers + fuses FP8 quant when followed by FP8 GEMM)
        h_pre = g.add_node(
            IRNode(
                name=f"l{layer}_mhc_attn_pre",
                semantic_op="mhc4_pre",
                inputs=(h,),
                outputs=(SymbolicTensor(f"l{layer}_pre_attn", ("T", m.hidden_size), "bf16"),),
                weights=(f"{p}.hc_attn_base", f"{p}.hc_attn_fn", f"{p}.hc_attn_scale"),
                attrs={"layer": layer, "sinkhorn_iters": m.hc_sinkhorn_iters},
            )
        )[0]
        h_norm = g.add_node(
            IRNode(
                name=f"l{layer}_input_norm",
                semantic_op="rms_norm",
                inputs=(h_pre,),
                outputs=(SymbolicTensor(f"l{layer}_attn_in", ("T", m.hidden_size), "bf16"),),
                weights=(f"{p}.input_layernorm.weight",),
                attrs={"eps": m.rms_norm_eps},
            )
        )[0]

        if is_dsa:
            attn_out = g.add_node(
                IRNode(
                    name=f"l{layer}_dsa_attn",
                    semantic_op="attention_dsa",
                    inputs=(h_norm,),
                    outputs=(SymbolicTensor(f"l{layer}_attn_out", ("T", m.hidden_size), "bf16"),),
                    weights=(
                        f"{p}.self_attn.q_a_proj.weight",
                        f"{p}.self_attn.q_b_proj.weight",
                        f"{p}.self_attn.kv_a_proj_with_mqa.weight",
                        f"{p}.self_attn.kv_b_proj.weight",
                        f"{p}.self_attn.o_proj.weight",
                    ),
                    state_name="dsa_kv",
                    attrs={
                        "layer": layer,
                        "index_topk": m.index_topk,
                        "kv_lora_rank": m.kv_lora_rank,
                        "mla_nope": m.mla_nope,
                        "tp_reduce": True,
                    },
                )
            )[0]
        else:
            attn_out = g.add_node(
                IRNode(
                    name=f"l{layer}_kda_attn",
                    semantic_op="attention_kda",
                    inputs=(h_norm,),
                    outputs=(SymbolicTensor(f"l{layer}_attn_out", ("T", m.hidden_size), "bf16"),),
                    weights=(
                        f"{p}.self_attn.q_proj.weight",
                        f"{p}.self_attn.k_proj.weight",
                        f"{p}.self_attn.v_proj.weight",
                        f"{p}.self_attn.o_proj.weight",
                    ),
                    state_name="kda_state",
                    attrs={
                        "layer": layer,
                        "short_conv_k": m.short_conv_kernel_size,
                        "tp_reduce": True,
                    },
                )
            )[0]

        h_after_attn = g.add_node(
            IRNode(
                name=f"l{layer}_mhc_attn_post",
                semantic_op="mhc4_post",
                inputs=(h, attn_out),
                outputs=(SymbolicTensor(f"l{layer}_post_attn", ("T", m.hidden_size), "bf16"),),
                attrs={"layer": layer},
            )
        )[0]

        h_ffn_pre = g.add_node(
            IRNode(
                name=f"l{layer}_mhc_ffn_pre",
                semantic_op="mhc4_pre",
                inputs=(h_after_attn,),
                outputs=(SymbolicTensor(f"l{layer}_pre_ffn", ("T", m.hidden_size), "bf16"),),
                weights=(f"{p}.hc_ffn_base", f"{p}.hc_ffn_fn", f"{p}.hc_ffn_scale"),
                attrs={"layer": layer, "sinkhorn_iters": m.hc_sinkhorn_iters},
            )
        )[0]
        h_ffn_norm = g.add_node(
            IRNode(
                name=f"l{layer}_post_attn_norm",
                semantic_op="rms_norm",
                inputs=(h_ffn_pre,),
                outputs=(SymbolicTensor(f"l{layer}_ffn_in", ("T", m.hidden_size), "bf16"),),
                weights=(f"{p}.post_attention_layernorm.weight",),
                attrs={"eps": m.rms_norm_eps},
            )
        )[0]

        if is_moe:
            ffn_out = g.add_node(
                IRNode(
                    name=f"l{layer}_moe",
                    semantic_op="moe_ffn",
                    inputs=(h_ffn_norm,),
                    outputs=(SymbolicTensor(f"l{layer}_ffn_out", ("T", m.hidden_size), "bf16"),),
                    weights=(
                        f"{p}.mlp.gate.weight",
                        f"{p}.mlp.shared_experts.gate_proj.weight",
                        f"{p}.mlp.experts.0.gate_proj.weight",
                    ),
                    attrs={
                        "layer": layer,
                        "n_experts": m.n_routed_experts,
                        "topk": m.num_experts_per_tok,
                        "swiglu_limit": m.swiglu_limit,
                        "routed_scaling_factor": m.routed_scaling_factor,
                        "tp_reduce": True,
                    },
                )
            )[0]
        else:
            gate_up = g.add_node(
                IRNode(
                    name=f"l{layer}_dense_w13",
                    semantic_op="linear",
                    inputs=(h_ffn_norm,),
                    outputs=(SymbolicTensor(f"l{layer}_gate_up", ("T", 2 * m.intermediate_size), "bf16"),),
                    weights=(f"{p}.mlp.gate_proj.weight", f"{p}.mlp.up_proj.weight"),
                    attrs={"parallel": "col", "weight_quant": "fp8_e4m3"},
                )
            )[0]
            act = g.add_node(
                IRNode(
                    name=f"l{layer}_dense_act",
                    semantic_op="silu_and_mul",
                    inputs=(gate_up,),
                    outputs=(SymbolicTensor(f"l{layer}_act", ("T", m.intermediate_size), "bf16"),),
                    attrs={"swiglu_limit": m.swiglu_limit},
                )
            )[0]
            ffn_out = g.add_node(
                IRNode(
                    name=f"l{layer}_dense_w2",
                    semantic_op="linear",
                    inputs=(act,),
                    outputs=(SymbolicTensor(f"l{layer}_ffn_out", ("T", m.hidden_size), "bf16"),),
                    weights=(f"{p}.mlp.down_proj.weight",),
                    attrs={"parallel": "row", "weight_quant": "fp8_e4m3", "tp_reduce": True},
                )
            )[0]

        h = g.add_node(
            IRNode(
                name=f"l{layer}_mhc_ffn_post",
                semantic_op="mhc4_post",
                inputs=(h_after_attn, ffn_out),
                outputs=(SymbolicTensor(f"h_{layer + 1}", ("T", m.hidden_size), "bf16"),),
                attrs={"layer": layer},
            )
        )[0]

    h_final = g.add_node(
        IRNode(
            name="final_norm",
            semantic_op="rms_norm",
            inputs=(h,),
            outputs=(SymbolicTensor("h_final", ("T", m.hidden_size), "bf16"),),
            weights=("model.language_model.norm.weight",),
            attrs={"eps": m.rms_norm_eps},
        )
    )[0]
    logits = g.add_node(
        IRNode(
            name="lm_head",
            semantic_op="linear",
            inputs=(h_final,),
            outputs=(SymbolicTensor("logits", ("T", m.vocab_size), "bf16"),),
            weights=("lm_head.weight",),
            attrs={"parallel": "replicated", "weight_quant": "bf16"},
        )
    )[0]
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
        # 4-stream mHC parameters (FP32)
        for sub in ("attn", "ffn"):
            weights.append(_fp32(f"{p}.hc_{sub}_base", (24,)))
            weights.append(_fp32(f"{p}.hc_{sub}_fn", (24, m.hidden_size)))
            weights.append(_fp32(f"{p}.hc_{sub}_scale", (3,)))
        weights.append(_bf16(f"{p}.input_layernorm.weight", (m.hidden_size,)))
        weights.append(_bf16(f"{p}.post_attention_layernorm.weight", (m.hidden_size,)))

        if m.is_dsa_layer(layer):
            weights.extend(
                [
                    _fp8(f"{p}.self_attn.q_a_proj.weight", (m.q_lora_rank, m.hidden_size)),
                    _bf16(f"{p}.self_attn.q_a_layernorm.weight", (m.q_lora_rank,)),
                    _fp8(f"{p}.self_attn.q_b_proj.weight", (m.num_attention_heads * m.qk_nope_head_dim, m.q_lora_rank), shard="col"),
                    _fp8(f"{p}.self_attn.kv_a_proj_with_mqa.weight", (m.kv_lora_rank, m.hidden_size)),
                    _bf16(f"{p}.self_attn.kv_a_layernorm.weight", (m.kv_lora_rank,)),
                    _bf16(f"{p}.self_attn.kv_b_proj.weight", (m.num_attention_heads * (m.qk_nope_head_dim + m.v_head_dim), m.kv_lora_rank), shard="col"),
                    _fp8(f"{p}.self_attn.o_proj.weight", (m.hidden_size, m.num_attention_heads * m.v_head_dim), shard="row"),
                    # DSA Indexer (BF16)
                    _bf16(f"{p}.self_attn.indexer.wq_b.weight", (m.index_n_heads * m.index_head_dim, m.q_lora_rank)),
                    _bf16(f"{p}.self_attn.indexer.wk.weight", (m.index_head_dim, m.hidden_size)),
                    _bf16(f"{p}.self_attn.indexer.k_norm.weight", (m.index_head_dim,)),
                    _bf16(f"{p}.self_attn.indexer.k_norm.bias", (m.index_head_dim,)),
                    _bf16(f"{p}.self_attn.indexer.weights_proj.weight", (m.index_n_heads, m.hidden_size)),
                    _bf16(f"{p}.self_attn.indexer.index_kpool_compress_ape", (m.index_kpool, m.index_head_dim)),
                    _bf16(f"{p}.self_attn.indexer.index_kpool_compress_gate", (m.index_head_dim,)),
                ]
            )
        else:
            # KDA (34 layers, all projections BF16)
            kda_dim = m.num_attention_heads * m.kda_head_dim
            weights.extend(
                [
                    _bf16(f"{p}.self_attn.q_proj.weight", (kda_dim, m.hidden_size), shard="col"),
                    _bf16(f"{p}.self_attn.k_proj.weight", (kda_dim, m.hidden_size), shard="col"),
                    _bf16(f"{p}.self_attn.v_proj.weight", (kda_dim, m.hidden_size), shard="col"),
                    _bf16(f"{p}.self_attn.o_proj.weight", (m.hidden_size, kda_dim), shard="row"),
                    _bf16(f"{p}.self_attn.o_norm.weight", (m.kda_head_dim,)),
                    _bf16(f"{p}.self_attn.q_conv1d.weight", (kda_dim, m.short_conv_kernel_size), shard="col"),
                    _bf16(f"{p}.self_attn.k_conv1d.weight", (kda_dim, m.short_conv_kernel_size), shard="col"),
                    _bf16(f"{p}.self_attn.v_conv1d.weight", (kda_dim, m.short_conv_kernel_size), shard="col"),
                    _bf16(f"{p}.self_attn.b_proj.weight", (m.num_attention_heads, m.hidden_size), shard="col"),
                    _fp32(f"{p}.self_attn.A_log", (m.num_attention_heads,)),
                    _fp32(f"{p}.self_attn.dt_bias", (kda_dim,)),
                    _bf16(f"{p}.self_attn.f_a_proj.weight", (m.kda_head_dim, m.hidden_size)),
                    _bf16(f"{p}.self_attn.f_b_proj.weight", (kda_dim, m.kda_head_dim), shard="col"),
                    _bf16(f"{p}.self_attn.g_a_proj.weight", (m.kda_head_dim, m.hidden_size)),
                    _bf16(f"{p}.self_attn.g_b_proj.weight", (kda_dim, m.kda_head_dim), shard="col"),
                ]
            )

        if m.is_moe_layer(layer):
            weights.extend(
                [
                    _bf16(f"{p}.mlp.gate.weight", (m.n_routed_experts, m.hidden_size)),
                    _fp32(f"{p}.mlp.gate.e_score_correction_bias", (m.n_routed_experts,)),
                    _fp8(f"{p}.mlp.shared_experts.gate_proj.weight", (m.moe_intermediate_size, m.hidden_size), shard="col", pack_group="shared_w13"),
                    _fp8(f"{p}.mlp.shared_experts.up_proj.weight", (m.moe_intermediate_size, m.hidden_size), shard="col", pack_group="shared_w13"),
                    _fp8(f"{p}.mlp.shared_experts.down_proj.weight", (m.hidden_size, m.moe_intermediate_size), shard="row"),
                ]
            )
            for e in range(m.n_routed_experts):
                weights.extend(
                    [
                        _fp8(f"{p}.mlp.experts.{e}.gate_proj.weight", (m.moe_intermediate_size, m.hidden_size), shard="col", pack_group=f"l{layer}_w13"),
                        _fp8(f"{p}.mlp.experts.{e}.up_proj.weight", (m.moe_intermediate_size, m.hidden_size), shard="col", pack_group=f"l{layer}_w13"),
                        _fp8(f"{p}.mlp.experts.{e}.down_proj.weight", (m.hidden_size, m.moe_intermediate_size), shard="row"),
                    ]
                )
        else:
            weights.extend(
                [
                    _fp8(f"{p}.mlp.gate_proj.weight", (m.intermediate_size, m.hidden_size), shard="col", pack_group=f"l{layer}_w13"),
                    _fp8(f"{p}.mlp.up_proj.weight", (m.intermediate_size, m.hidden_size), shard="col", pack_group=f"l{layer}_w13"),
                    _fp8(f"{p}.mlp.down_proj.weight", (m.hidden_size, m.intermediate_size), shard="row"),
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
