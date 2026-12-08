"""Level-1 Declarative Model Spec for GLM-5.3-Flash (glm5_next, 320B-A18B FP8).

Verified against /mnt/develop/models/GLM-5.3-Flash/{config.json, model.safetensors.index.json}:
- 45 backbone layers: 34x KDA (BF16 projections + k=4 conv1d) + 11x DSA (FP8 MLA + BF16 Indexer)
- Layer 0-2 Dense FFN (FP8 12288) + Layer 3-44 MoE (FP8 288 routed + 1 shared, moe_inter=2048, top-8)
- 4-stream mHC on all 45 layers (FP32 hc_{attn,ffn}_{base,fn,scale})
- Layer 45 MTP draft head (DSA + MoE 288+1, no mHC)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from lightcompiler.composites import dense_swiglu_block, dsa_block, kda_block, moe_block
from lightcompiler.config import CompileConfig, ModelConfig, _extract_hf_sections, register_model_config
from lightcompiler.frontend import ModelSpec, StateSpec, WeightSpec, register_model_spec
from lightcompiler.ir import MacroGraph, SymbolicTensor


@register_model_config("glm5_next")
@register_model_config("glm5_next_mtp")
@dataclass
class GLM5NextConfig(ModelConfig):
    """Architecture config for GLM-5.3-Flash (glm5_next, 320B-A18B FP8)."""

    model_type: str = "glm5_next"
    model_path: str = "/mnt/develop/models/GLM-5.3-Flash"
    vocab_size: int = 154880
    hidden_size: int = 4096
    num_hidden_layers: int = 45
    num_attention_heads: int = 64
    # 3:1 hybrid layout: [3x KDA + 1x DSA] repeated + final KDA => 34 KDA + 11 DSA
    dsa_layer_indices: tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43)
    num_dense_layers: int = 3
    intermediate_size: int = 12288
    n_routed_experts: int = 288
    n_shared_experts: int = 1
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 2048
    routed_scaling_factor: float = 2.5
    swiglu_limit: float = 10.0
    rms_norm_eps: float = 1e-5
    num_mhc_streams: int = 4
    hc_sinkhorn_iters: int = 20
    num_nextn_predict_layers: int = 1
    max_position_embeddings: int = 1048576
    eos_token_ids: tuple[int, ...] = (154820, 154827, 154829)
    quant_method: str = "fp8"
    fp8_block_size: tuple[int, int] = (128, 128)
    # MLA / DSA & KDA dims (verified from /mnt/develop/models/GLM-5.3-Flash/config.json)
    mla_nope: bool = True
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 256
    qk_rope_head_dim: int = 0
    v_head_dim: int = 256
    index_topk: int = 2048
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_kpool: int = 4
    kda_head_dim: int = 128
    short_conv_kernel_size: int = 4

    @property
    def num_dsa_layers(self) -> int:
        return len(self.dsa_layer_indices)

    @property
    def num_kda_layers(self) -> int:
        return self.num_hidden_layers - self.num_dsa_layers

    def is_dsa_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.dsa_layer_indices

    def is_moe_layer(self, layer_idx: int) -> bool:
        return layer_idx >= self.num_dense_layers

    @classmethod
    def from_hf_config(cls, model_path: str | Path) -> GLM5NextConfig:
        raw, tc, qcfg = _extract_hf_sections(model_path)
        block = tuple(qcfg.get("weight_block_size", [128, 128]))
        return cls(
            model_type=str(raw.get("model_type", "glm5_next")),
            model_path=str(model_path),
            vocab_size=int(tc.get("vocab_size", raw.get("vocab_size", 154880))),
            hidden_size=int(tc.get("hidden_size", 4096)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 45)),
            num_attention_heads=int(tc.get("num_attention_heads", 64)),
            n_routed_experts=int(tc.get("n_routed_experts", 288)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            num_nextn_predict_layers=int(tc.get("num_nextn_predict_layers", 1)),
            quant_method=str(qcfg.get("quant_method", "fp8")),
            fp8_block_size=(int(block[0]), int(block[1])),
        )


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


def _require_glm5_config(cfg: CompileConfig) -> GLM5NextConfig:
    if isinstance(cfg.model, GLM5NextConfig):
        return cfg.model
    raise TypeError(
        "glm5_next spec requires `GLM5NextConfig` (from `models.glm5_next`), "
        f"got {type(cfg.model).__name__}"
    )


def _build_glm5_next_graph(cfg: CompileConfig) -> MacroGraph:
    m = _require_glm5_config(cfg)
    g = MacroGraph(model_type=m.model_type, hidden_size=m.hidden_size, vocab_size=m.vocab_size)
    tokens = g.add_input("input_ids", ("T",), "int64")
    with g.scope("embedding"):
        h = g.embedding(tokens, "model.language_model.embed_tokens.weight", result_name="token_embeddings")

    def _layer(i: int, x: SymbolicTensor) -> SymbolicTensor:
        p = f"model.language_model.layers.{i}"
        with g.scope(f"layers.{i}.self_attn"):
            h_pre = g.mhc4_pre(
                x,
                (f"{p}.hc_attn_base", f"{p}.hc_attn_fn", f"{p}.hc_attn_scale"),
                layer=i,
                sinkhorn_iters=m.hc_sinkhorn_iters,
                name=f"l{i}_mhc_attn_pre",
                result_name="mhc_input",
            )
            h_norm = g.rms_norm(
                h_pre,
                f"{p}.input_layernorm.weight",
                eps=m.rms_norm_eps,
                name=f"l{i}_input_norm",
                result_name="norm",
            )

            if m.is_dsa_layer(i):
                attn = dsa_block(
                    g,
                    h_norm,
                    prefix=f"{p}.self_attn",
                    layer=i,
                    num_heads=m.num_attention_heads,
                    q_lora_rank=m.q_lora_rank,
                    kv_lora_rank=m.kv_lora_rank,
                    qk_nope_head_dim=m.qk_nope_head_dim,
                    v_head_dim=m.v_head_dim,
                    index_n_heads=m.index_n_heads,
                    index_head_dim=m.index_head_dim,
                    index_topk=m.index_topk,
                    mla_nope=m.mla_nope,
                    weight_quant="fp8_e4m3",
                    eps=m.rms_norm_eps,
                    name_prefix=f"l{i}_dsa",
                )
            else:
                attn = kda_block(
                    g,
                    h_norm,
                    prefix=f"{p}.self_attn",
                    layer=i,
                    num_heads=m.num_attention_heads,
                    head_dim=m.kda_head_dim,
                    short_conv_k=m.short_conv_kernel_size,
                    weight_quant="bf16",
                    eps=m.rms_norm_eps,
                    name_prefix=f"l{i}_kda",
                )

            h_mid = g.mhc4_post(x, attn, layer=i, name=f"l{i}_mhc_attn_post", result_name="residual")

        with g.scope(f"layers.{i}.mlp"):
            f_pre = g.mhc4_pre(
                h_mid,
                (f"{p}.hc_ffn_base", f"{p}.hc_ffn_fn", f"{p}.hc_ffn_scale"),
                layer=i,
                sinkhorn_iters=m.hc_sinkhorn_iters,
                name=f"l{i}_mhc_ffn_pre",
                result_name="mhc_input",
            )
            f_norm = g.rms_norm(
                f_pre,
                f"{p}.post_attention_layernorm.weight",
                eps=m.rms_norm_eps,
                name=f"l{i}_post_attn_norm",
                result_name="norm",
            )

            if m.is_moe_layer(i):
                ffn = moe_block(
                    g,
                    f_norm,
                    prefix=f"{p}.mlp",
                    layer=i,
                    n_experts=m.n_routed_experts,
                    topk=m.num_experts_per_tok,
                    moe_intermediate_size=m.moe_intermediate_size,
                    n_shared_experts=m.n_shared_experts,
                    swiglu_limit=m.swiglu_limit,
                    routed_scaling_factor=m.routed_scaling_factor,
                    has_e_score_bias=True,
                    expand_expert_weights=True,
                    weight_quant="fp8_e4m3",
                    name_prefix=f"l{i}_moe",
                )
            else:
                ffn = dense_swiglu_block(
                    g,
                    f_norm,
                    prefix=f"{p}.mlp",
                    layer=i,
                    intermediate_size=m.intermediate_size,
                    swiglu_limit=m.swiglu_limit,
                    weight_quant="fp8_e4m3",
                    name_prefix=f"l{i}_dense",
                )

            return g.mhc4_post(h_mid, ffn, layer=i, name=f"l{i}_mhc_ffn_post", result_name="residual")

    h = g.repeat_layers(m.num_hidden_layers, h, _layer)
    with g.scope("output"):
        h_final = g.rms_norm(h, "model.language_model.norm.weight", eps=m.rms_norm_eps, name="final_norm")
        logits = g.linear(h_final, "lm_head.weight", out_dim=m.vocab_size, role="replicated", weight_quant="bf16", name="lm_head", result_name="logits")
    g.outputs = (logits,)
    return g


def _append_dsa_weights(weights: list[WeightSpec], p: str, m: GLM5NextConfig) -> None:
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


def _append_moe_weights(weights: list[WeightSpec], p: str, layer: int, m: GLM5NextConfig) -> None:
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


@register_model_spec("glm5_next")
def build_glm5_next_spec(cfg: CompileConfig) -> ModelSpec:
    m = _require_glm5_config(cfg)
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
            _append_dsa_weights(weights, p, m)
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
            _append_moe_weights(weights, p, layer, m)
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
            meta={
                "rope_dim": m.index_head_dim,
                "kv_lora_rank": m.kv_lora_rank,
                "qk_rope_head_dim": m.qk_rope_head_dim,
                "index_head_dim": m.index_head_dim,
            },
        ),
        StateSpec(
            name="kda_state",
            manager_kind="kda_state",
            layer_indices=tuple(i for i in range(m.num_hidden_layers) if not m.is_dsa_layer(i)),
            supports_prefix_cache=True,
            supports_spec_rollback=True,
            meta={
                "num_heads": m.num_attention_heads,
                "head_dim": m.kda_head_dim,
                "short_conv_k": m.short_conv_kernel_size,
            },
        ),
    ]

    return ModelSpec(
        model_type=m.model_type,
        num_layers=m.num_hidden_layers,
        hidden_size=m.hidden_size,
        vocab_size=m.vocab_size,
        weights=weights,
        states=states,
        draft_model_type="glm5_next_mtp" if m.num_nextn_predict_layers > 0 else None,
        build_graph=_build_glm5_next_graph,
    )


# ==============================================================================
# Co-located Companion Draft Model: GLM-5.3-Flash MTP (Layer 45)
# ==============================================================================


def _build_glm5_next_mtp_graph(cfg: CompileConfig) -> MacroGraph:
    """Declarative MacroGraph for GLM-5.3-Flash MTP draft head (layers.{num_hidden_layers}).

    Inputs:  (input_ids: [T], hidden_states: [T, H])
    Outputs: (logits: [T, V], next_hidden: [T, H]) — fed back across multi-step MTP rollouts.
    """
    m = _require_glm5_config(cfg)
    mtp_layer = m.num_hidden_layers
    p = f"model.language_model.layers.{mtp_layer}"

    g = MacroGraph(model_type="glm5_next_mtp", hidden_size=m.hidden_size, vocab_size=m.vocab_size)
    tokens = g.add_input("input_ids", ("T",), "int64")
    hidden_states = g.add_input("hidden_states", ("T", m.hidden_size), "bf16")

    with g.scope("mtp_embed"):
        e = g.embedding(tokens, "model.language_model.embed_tokens.weight", result_name="token_embeddings")
        e_norm = g.rms_norm(e, f"{p}.enorm.weight", eps=m.rms_norm_eps, name="mtp_enorm", result_name="e_norm")
        h_norm = g.rms_norm(
            hidden_states, f"{p}.hnorm.weight", eps=m.rms_norm_eps, name="mtp_hnorm", result_name="h_norm"
        )
        eh = g.op(
            "concat_last",
            e_norm,
            h_norm,
            name="mtp_eh_concat",
            out_shape=("T", 2 * m.hidden_size),
            out_dtype="bf16",
            result_name="eh_concat",
        )
        x = g.linear(
            eh,
            f"{p}.eh_proj.weight",
            out_dim=m.hidden_size,
            role="replicated",
            weight_quant="bf16",
            name="mtp_eh_proj",
            result_name="hidden",
        )

    with g.scope(f"layers.{mtp_layer}.self_attn"):
        attn_norm = g.rms_norm(
            x,
            f"{p}.input_layernorm.weight",
            eps=m.rms_norm_eps,
            name=f"l{mtp_layer}_input_norm",
            result_name="attn_norm",
        )
        attn_out = dsa_block(
            g,
            attn_norm,
            prefix=f"{p}.self_attn",
            layer=mtp_layer,
            num_heads=m.num_attention_heads,
            q_lora_rank=m.q_lora_rank,
            kv_lora_rank=m.kv_lora_rank,
            qk_nope_head_dim=m.qk_nope_head_dim,
            v_head_dim=m.v_head_dim,
            index_n_heads=m.index_n_heads,
            index_head_dim=m.index_head_dim,
            index_topk=m.index_topk,
            mla_nope=m.mla_nope,
            weight_quant="fp8_e4m3",
            eps=m.rms_norm_eps,
            state_name="mtp_dsa_kv",
            name_prefix=f"l{mtp_layer}_dsa",
        )
        h_mid = g.residual_add(x, attn_out, name=f"l{mtp_layer}_attn_res", result_name="hidden_mid")

    with g.scope(f"layers.{mtp_layer}.mlp"):
        ffn_norm = g.rms_norm(
            h_mid,
            f"{p}.post_attention_layernorm.weight",
            eps=m.rms_norm_eps,
            name=f"l{mtp_layer}_post_attn_norm",
            result_name="ffn_norm",
        )
        ffn_out = moe_block(
            g,
            ffn_norm,
            prefix=f"{p}.mlp",
            layer=mtp_layer,
            n_experts=m.n_routed_experts,
            topk=m.num_experts_per_tok,
            moe_intermediate_size=m.moe_intermediate_size,
            n_shared_experts=m.n_shared_experts,
            swiglu_limit=m.swiglu_limit,
            routed_scaling_factor=m.routed_scaling_factor,
            has_e_score_bias=True,
            expand_expert_weights=True,
            weight_quant="fp8_e4m3",
            name_prefix=f"l{mtp_layer}_moe",
        )
        next_hidden = g.residual_add(h_mid, ffn_out, name=f"l{mtp_layer}_ffn_res", result_name="next_hidden")

    with g.scope("mtp_output"):
        h_out = g.rms_norm(
            next_hidden,
            f"{p}.shared_head.norm.weight",
            eps=m.rms_norm_eps,
            name="final_norm",
            result_name="mtp_norm",
        )
        logits = g.linear(
            h_out,
            "lm_head.weight",
            out_dim=m.vocab_size,
            role="replicated",
            weight_quant="bf16",
            name="lm_head",
            result_name="logits",
        )

    g.outputs = (logits, next_hidden)
    return g


@register_model_spec("glm5_next_mtp")
def build_glm5_next_mtp_spec(cfg: CompileConfig) -> ModelSpec:
    """Co-located MTP draft ModelSpec sharing `GLM5NextConfig`, `embed_tokens`, and `lm_head`."""
    m = _require_glm5_config(cfg)
    mtp_layer = m.num_hidden_layers
    p = f"model.language_model.layers.{mtp_layer}"

    weights: list[WeightSpec] = [
        # Shared with main backbone (deduplicated automatically in verifier & WeightStore)
        _bf16("model.language_model.embed_tokens.weight", (m.vocab_size, m.hidden_size)),
        _bf16("lm_head.weight", (m.vocab_size, m.hidden_size)),
        # MTP Layer 45 dedicated projection & norms
        _bf16(f"{p}.enorm.weight", (m.hidden_size,)),
        _bf16(f"{p}.hnorm.weight", (m.hidden_size,)),
        _bf16(f"{p}.eh_proj.weight", (m.hidden_size, 2 * m.hidden_size)),
        _bf16(f"{p}.input_layernorm.weight", (m.hidden_size,)),
        _bf16(f"{p}.post_attention_layernorm.weight", (m.hidden_size,)),
        _bf16(f"{p}.shared_head.norm.weight", (m.hidden_size,)),
    ]
    _append_dsa_weights(weights, p, m)
    _append_moe_weights(weights, p, mtp_layer, m)

    states = [
        StateSpec(
            name="mtp_dsa_kv",
            manager_kind="dsa_kv",
            layer_indices=(mtp_layer,),
            supports_prefix_cache=True,
            supports_spec_rollback=True,
            meta={
                "rope_dim": m.index_head_dim,
                "kv_lora_rank": m.kv_lora_rank,
                "qk_rope_head_dim": m.qk_rope_head_dim,
                "index_head_dim": m.index_head_dim,
            },
        ),
    ]

    return ModelSpec(
        model_type="glm5_next_mtp",
        num_layers=1,
        hidden_size=m.hidden_size,
        vocab_size=m.vocab_size,
        weights=weights,
        states=states,
        phases=("prefill", "decode"),
        build_graph=_build_glm5_next_mtp_graph,
    )
