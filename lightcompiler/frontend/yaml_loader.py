"""YAML/JSON Declarative ModelSpec Frontend.

Supports both compact homogeneous models (~15 lines) and complex hybrid models
like GLM-5.3-Flash (34x KDA + 11x DSA + 4-stream mHC + Dense/MoE hybrid, ~45 lines),
compiling into the exact same `ModelSpec` -> `verify_model_spec` -> `compile_model_spec` pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from lightcompiler.composites import dense_swiglu_block, dsa_block, gqa_block, kda_block, moe_block
from lightcompiler.ir import MacroGraph, SymbolicTensor
from lightcompiler.config import CompileConfig
from lightcompiler.frontend.spec import ModelSpec, StateSpec, WeightSpec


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


def _bf16(key: str, shape: tuple[int, ...], role: str = "replicated", pack_group: str | None = None) -> WeightSpec:
    return WeightSpec(key=key, shape=shape, dtype="bf16", role=role, pack_group=pack_group)  # type: ignore[arg-type]


def _fp32(key: str, shape: tuple[int, ...]) -> WeightSpec:
    return WeightSpec(key=key, shape=shape, dtype="fp32", role="replicated")


def _proj(key: str, shape: tuple[int, ...], quant: str, role: str = "replicated", pack_group: str | None = None) -> WeightSpec:
    if quant == "fp8_e4m3":
        return _fp8(key, shape, role=role, pack_group=pack_group)
    return _bf16(key, shape, role=role, pack_group=pack_group)


def load_model_spec_from_yaml(
    source: str | Path | dict[str, Any],
    cfg: CompileConfig | None = None,
) -> ModelSpec:
    """Parse a declarative YAML/JSON file (or dict) into a verifiable, compilable `ModelSpec`."""
    if isinstance(source, dict):
        raw = source
    else:
        with Path(source).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

    model_type = str(raw["model_type"])
    num_layers = int(raw["num_layers"])
    hidden_size = int(raw["hidden_size"])
    vocab_size = int(raw["vocab_size"])
    weight_quant = str(raw.get("weight_quant", "bf16"))
    eps = float(raw.get("rms_norm_eps", 1e-5))
    layer_prefix = str(raw.get("layer_prefix", "model.layers.{i}"))
    embed_key = str(raw.get("embed_weight", "model.embed_tokens.weight"))
    final_norm_key = str(raw.get("final_norm_weight", "model.norm.weight"))
    lm_head_key = str(raw.get("lm_head_weight", "lm_head.weight"))

    # Residual config: "standard" (default) or "mhc4"
    res_cfg = raw.get("residual", {})
    residual_kind = str(res_cfg.get("kind", "standard"))
    sinkhorn_iters = int(res_cfg.get("sinkhorn_iters", 20))

    # Attention config: supports both flat `attention_kind` and nested hybrid `attention: {...}`
    attn_cfg = raw.get("attention")
    if isinstance(attn_cfg, dict):
        default_attn = str(attn_cfg.get("default", "dsa"))
        dsa_layers = set(int(x) for x in attn_cfg.get("dsa_layers", []))
        kda_layers = set(int(x) for x in attn_cfg.get("kda_layers", []))
        gqa_layers = set(int(x) for x in attn_cfg.get("gqa_layers", []))
        dsa_cfg = attn_cfg.get("dsa", {})
        kda_cfg = attn_cfg.get("kda", {})
        gqa_cfg = attn_cfg.get("gqa", {})
    else:
        default_attn = str(raw.get("attention_kind", "dsa"))
        dsa_layers = set(range(num_layers)) if default_attn == "dsa" else set()
        kda_layers = set(range(num_layers)) if default_attn == "kda" else set()
        gqa_layers = set(range(num_layers)) if default_attn == "gqa" else set()
        dsa_cfg = {}
        kda_cfg = {}
        gqa_cfg = {}

    def _attn_kind(i: int) -> str:
        if i in dsa_layers:
            return "dsa"
        if i in kda_layers:
            return "kda"
        if i in gqa_layers:
            return "gqa"
        return default_attn

    def _is_dsa(i: int) -> bool:
        return _attn_kind(i) == "dsa"

    # FFN config: supports both flat `ffn_kind`/`intermediate_size` and nested hybrid `ffn: {...}`
    ffn_cfg = raw.get("ffn")
    if isinstance(ffn_cfg, dict):
        first_k_dense = int(ffn_cfg.get("first_k_dense_replace", num_layers))
        dense_cfg = ffn_cfg.get("dense", {})
        moe_cfg = ffn_cfg.get("moe", {})
        dense_inter = int(dense_cfg.get("intermediate_size", raw.get("intermediate_size", hidden_size * 4)))
        dense_swiglu_limit = dense_cfg.get("swiglu_limit")
        n_routed_experts = int(moe_cfg.get("n_routed_experts", raw.get("n_routed_experts", 8)))
        n_shared_experts = int(moe_cfg.get("n_shared_experts", 0))
        moe_topk = int(moe_cfg.get("topk", 2))
        moe_inter = int(moe_cfg.get("moe_intermediate_size", dense_inter))
        routed_scaling = float(moe_cfg.get("routed_scaling_factor", 1.0))
        moe_swiglu_limit = moe_cfg.get("swiglu_limit")
        has_e_score_bias = bool(moe_cfg.get("e_score_correction_bias", True))
        expand_expert_weights = bool(moe_cfg.get("expand_expert_weights", True))
    else:
        ffn_kind = str(raw.get("ffn_kind", "dense"))
        first_k_dense = num_layers if ffn_kind == "dense" else 0
        dense_inter = int(raw.get("intermediate_size", hidden_size * 4))
        dense_swiglu_limit = None
        n_routed_experts = int(raw.get("n_routed_experts", 8))
        n_shared_experts = 0
        moe_topk = int(raw.get("topk", 2))
        moe_inter = int(raw.get("moe_intermediate_size", dense_inter))
        routed_scaling = 1.0
        moe_swiglu_limit = None
        has_e_score_bias = False
        expand_expert_weights = False

    def _is_moe(i: int) -> bool:
        return i >= first_k_dense

    # DSA / KDA detailed dimensions (optional for minimal homogeneous specs)
    detailed_dsa = bool(dsa_cfg)
    detailed_kda = bool(kda_cfg)
    dsa_heads = int(dsa_cfg.get("num_heads", 64))
    q_lora = int(dsa_cfg.get("q_lora_rank", 1536))
    kv_lora = int(dsa_cfg.get("kv_lora_rank", 512))
    qk_nope = int(dsa_cfg.get("qk_nope_head_dim", 256))
    v_dim = int(dsa_cfg.get("v_head_dim", 256))
    mla_nope = bool(dsa_cfg.get("mla_nope", True))
    index_topk = int(dsa_cfg.get("index_topk", 2048))
    index_heads = int(dsa_cfg.get("index_n_heads", 32))
    index_dim = int(dsa_cfg.get("index_head_dim", 128))
    index_kpool = int(dsa_cfg.get("index_kpool", 4))
    dsa_quant = str(dsa_cfg.get("weight_quant", weight_quant))

    kda_heads = int(kda_cfg.get("num_heads", 64))
    kda_head_dim = int(kda_cfg.get("head_dim", 128))
    kda_conv_k = int(kda_cfg.get("short_conv_k", 4))
    kda_quant = str(kda_cfg.get("weight_quant", "bf16"))

    gqa_q_heads = int(gqa_cfg.get("num_heads", raw.get("num_attention_heads", 8)))
    gqa_kv_heads = int(gqa_cfg.get("num_kv_heads", raw.get("num_key_value_heads", gqa_q_heads)))
    gqa_head_dim = int(gqa_cfg.get("head_dim", hidden_size // gqa_q_heads))
    gqa_quant = str(gqa_cfg.get("weight_quant", weight_quant))

    weights: list[WeightSpec] = [
        _bf16(embed_key, (vocab_size, hidden_size)),
        _bf16(final_norm_key, (hidden_size,)),
        _bf16(lm_head_key, (vocab_size, hidden_size)),
    ]

    dsa_layer_list: list[int] = []
    kda_layer_list: list[int] = []
    gqa_layer_list: list[int] = []

    for i in range(num_layers):
        p = layer_prefix.format(i=i)
        if residual_kind == "mhc4":
            for sub in ("attn", "ffn"):
                weights.append(_fp32(f"{p}.hc_{sub}_base", (24,)))
                weights.append(_bf16(f"{p}.hc_{sub}_fn", (24, 4 * hidden_size)))
                weights.append(_fp32(f"{p}.hc_{sub}_scale", (3,)))
        weights.append(_bf16(f"{p}.input_layernorm.weight", (hidden_size,)))
        weights.append(_bf16(f"{p}.post_attention_layernorm.weight", (hidden_size,)))

        if _attn_kind(i) == "gqa":
            gqa_layer_list.append(i)
            q_dim = gqa_q_heads * gqa_head_dim
            kv_dim = gqa_kv_heads * gqa_head_dim
            weights.extend(
                [
                    _proj(f"{p}.self_attn.q_proj.weight", (q_dim, hidden_size), gqa_quant, role="attn_col"),
                    _proj(f"{p}.self_attn.k_proj.weight", (kv_dim, hidden_size), gqa_quant, role="attn_col"),
                    _proj(f"{p}.self_attn.v_proj.weight", (kv_dim, hidden_size), gqa_quant, role="attn_col"),
                    _proj(f"{p}.self_attn.o_proj.weight", (hidden_size, q_dim), gqa_quant, role="attn_row"),
                ]
            )
        elif _is_dsa(i):
            dsa_layer_list.append(i)
            if detailed_dsa:
                weights.extend(
                    [
                        _proj(f"{p}.self_attn.q_a_proj.weight", (q_lora, hidden_size), dsa_quant),
                        _bf16(f"{p}.self_attn.q_a_layernorm.weight", (q_lora,)),
                        _proj(f"{p}.self_attn.q_b_proj.weight", (dsa_heads * qk_nope, q_lora), dsa_quant, role="attn_col"),
                        _proj(f"{p}.self_attn.kv_a_proj_with_mqa.weight", (kv_lora, hidden_size), dsa_quant),
                        _bf16(f"{p}.self_attn.kv_a_layernorm.weight", (kv_lora,)),
                        _bf16(f"{p}.self_attn.kv_b_proj.weight", (dsa_heads * (qk_nope + v_dim), kv_lora), role="attn_col"),
                        _proj(f"{p}.self_attn.o_proj.weight", (hidden_size, dsa_heads * v_dim), dsa_quant, role="attn_row"),
                        _bf16(f"{p}.self_attn.indexer.wq_b.weight", (index_heads * index_dim, q_lora)),
                        _bf16(f"{p}.self_attn.indexer.wk.weight", (index_dim, hidden_size)),
                        _bf16(f"{p}.self_attn.indexer.k_norm.weight", (index_dim,)),
                        _bf16(f"{p}.self_attn.indexer.k_norm.bias", (index_dim,)),
                        _bf16(f"{p}.self_attn.indexer.weights_proj.weight", (index_heads, hidden_size)),
                        _bf16(f"{p}.self_attn.indexer.index_kpool_compress_ape", (index_kpool, index_dim)),
                        _bf16(f"{p}.self_attn.indexer.index_kpool_compress_gate", (index_dim, hidden_size)),
                    ]
                )
            else:
                weights.append(_proj(f"{p}.self_attn.o_proj.weight", (hidden_size, hidden_size), dsa_quant, role="attn_row"))
        else:
            kda_layer_list.append(i)
            if detailed_kda:
                kda_dim = kda_heads * kda_head_dim
                weights.extend(
                    [
                        _proj(f"{p}.self_attn.q_proj.weight", (kda_dim, hidden_size), kda_quant, role="attn_col"),
                        _proj(f"{p}.self_attn.k_proj.weight", (kda_dim, hidden_size), kda_quant, role="attn_col"),
                        _proj(f"{p}.self_attn.v_proj.weight", (kda_dim, hidden_size), kda_quant, role="attn_col"),
                        _proj(f"{p}.self_attn.o_proj.weight", (hidden_size, kda_dim), kda_quant, role="attn_row"),
                        _bf16(f"{p}.self_attn.o_norm.weight", (kda_head_dim,)),
                        _bf16(f"{p}.self_attn.q_conv1d.weight", (kda_dim, kda_conv_k), role="attn_col"),
                        _bf16(f"{p}.self_attn.k_conv1d.weight", (kda_dim, kda_conv_k), role="attn_col"),
                        _bf16(f"{p}.self_attn.v_conv1d.weight", (kda_dim, kda_conv_k), role="attn_col"),
                        _bf16(f"{p}.self_attn.b_proj.weight", (kda_heads, hidden_size), role="attn_col"),
                        _fp32(f"{p}.self_attn.A_log", (kda_heads,)),
                        _fp32(f"{p}.self_attn.dt_bias", (kda_dim,)),
                        _bf16(f"{p}.self_attn.f_a_proj.weight", (kda_head_dim, hidden_size)),
                        _bf16(f"{p}.self_attn.f_b_proj.weight", (kda_dim, kda_head_dim), role="attn_col"),
                        _bf16(f"{p}.self_attn.g_a_proj.weight", (kda_head_dim, hidden_size)),
                        _bf16(f"{p}.self_attn.g_b_proj.weight", (kda_dim, kda_head_dim), role="attn_col"),
                    ]
                )
            else:
                weights.append(_proj(f"{p}.self_attn.o_proj.weight", (hidden_size, hidden_size), kda_quant, role="attn_row"))

        if _is_moe(i):
            weights.append(_bf16(f"{p}.mlp.gate.weight", (n_routed_experts, hidden_size)))
            if has_e_score_bias:
                weights.append(_fp32(f"{p}.mlp.gate.e_score_correction_bias", (n_routed_experts,)))
            if n_shared_experts > 0:
                shared_inter = moe_inter * n_shared_experts
                weights.extend(
                    [
                        _proj(f"{p}.mlp.shared_experts.gate_proj.weight", (shared_inter, hidden_size), weight_quant, role="dense_col", pack_group="shared_w13"),
                        _proj(f"{p}.mlp.shared_experts.up_proj.weight", (shared_inter, hidden_size), weight_quant, role="dense_col", pack_group="shared_w13"),
                        _proj(f"{p}.mlp.shared_experts.down_proj.weight", (hidden_size, shared_inter), weight_quant, role="dense_row"),
                    ]
                )
            if expand_expert_weights:
                for e in range(n_routed_experts):
                    weights.extend(
                        [
                            _proj(f"{p}.mlp.experts.{e}.gate_proj.weight", (moe_inter, hidden_size), weight_quant, role="moe_expert_col", pack_group=f"l{i}_w13"),
                            _proj(f"{p}.mlp.experts.{e}.up_proj.weight", (moe_inter, hidden_size), weight_quant, role="moe_expert_col", pack_group=f"l{i}_w13"),
                            _proj(f"{p}.mlp.experts.{e}.down_proj.weight", (hidden_size, moe_inter), weight_quant, role="moe_expert_row"),
                        ]
                    )
        else:
            weights.extend(
                [
                    _proj(f"{p}.mlp.gate_proj.weight", (dense_inter, hidden_size), weight_quant, role="dense_col", pack_group=f"l{i}_w13"),
                    _proj(f"{p}.mlp.up_proj.weight", (dense_inter, hidden_size), weight_quant, role="dense_col", pack_group=f"l{i}_w13"),
                    _proj(f"{p}.mlp.down_proj.weight", (hidden_size, dense_inter), weight_quant, role="dense_row"),
                ]
            )

    states: list[StateSpec] = []
    if dsa_layer_list:
        states.append(
            StateSpec(
                name="dsa_kv",
                manager_kind="dsa_kv",
                layer_indices=tuple(dsa_layer_list),
                supports_prefix_cache=True,
                supports_spec_rollback=True,
                meta={
                    "rope_dim": index_dim,
                    "kv_lora_rank": kv_lora,
                    "qk_rope_head_dim": 0 if mla_nope else 64,
                    "index_head_dim": index_dim,
                },
            )
        )
    if kda_layer_list:
        states.append(
            StateSpec(
                name="kda_state",
                manager_kind="kda_state",
                layer_indices=tuple(kda_layer_list),
                supports_prefix_cache=True,
                supports_spec_rollback=True,
                meta={
                    "num_heads": kda_heads,
                    "head_dim": kda_head_dim,
                    "short_conv_k": kda_conv_k,
                },
            )
        )
    if gqa_layer_list:
        states.append(
            StateSpec(
                name="kv_cache",
                manager_kind="kv_cache",
                layer_indices=tuple(gqa_layer_list),
                supports_prefix_cache=True,
                supports_spec_rollback=True,
                meta={
                    "num_kv_heads": gqa_kv_heads,
                    "head_dim": gqa_head_dim,
                    "rope_dim": gqa_head_dim,
                },
            )
        )

    def _build_graph(_cfg: CompileConfig) -> MacroGraph:
        g = MacroGraph(model_type=model_type, hidden_size=hidden_size, vocab_size=vocab_size)
        tokens = g.add_input("input_ids", ("T",), "int64")
        with g.scope("embedding"):
            h = g.embedding(tokens, embed_key, result_name="token_embeddings")

        def _layer(i: int, x: SymbolicTensor) -> SymbolicTensor:
            p = layer_prefix.format(i=i)
            with g.scope(f"layers.{i}.self_attn"):
                attn_in = (
                    g.mhc4_pre(
                        x,
                        (f"{p}.hc_attn_base", f"{p}.hc_attn_fn", f"{p}.hc_attn_scale"),
                        layer=i,
                        sinkhorn_iters=sinkhorn_iters,
                        name=f"l{i}_mhc_attn_pre",
                        result_name="mhc_input",
                    )
                    if residual_kind == "mhc4"
                    else x
                )
                h_norm = g.rms_norm(
                    attn_in,
                    f"{p}.input_layernorm.weight",
                    eps=eps,
                    name=f"l{i}_input_norm",
                    result_name="norm",
                )

                kind = _attn_kind(i)
                if kind == "gqa":
                    attn = gqa_block(
                        g,
                        h_norm,
                        prefix=f"{p}.self_attn",
                        layer=i,
                        num_q_heads=gqa_q_heads,
                        num_kv_heads=gqa_kv_heads,
                        head_dim=gqa_head_dim,
                        weight_quant=gqa_quant,
                        name_prefix=f"l{i}_gqa",
                    )
                elif kind == "dsa":
                    attn = dsa_block(
                        g,
                        h_norm,
                        prefix=f"{p}.self_attn",
                        layer=i,
                        num_heads=dsa_heads,
                        q_lora_rank=q_lora,
                        kv_lora_rank=kv_lora,
                        qk_nope_head_dim=qk_nope,
                        v_head_dim=v_dim,
                        index_n_heads=index_heads,
                        index_head_dim=index_dim,
                        index_topk=index_topk,
                        mla_nope=mla_nope,
                        weight_quant=dsa_quant,
                        eps=eps,
                        name_prefix=f"l{i}_dsa",
                        detailed=detailed_dsa,
                    )
                else:
                    attn = kda_block(
                        g,
                        h_norm,
                        prefix=f"{p}.self_attn",
                        layer=i,
                        num_heads=kda_heads,
                        head_dim=kda_head_dim,
                        short_conv_k=kda_conv_k,
                        weight_quant=kda_quant,
                        eps=eps,
                        name_prefix=f"l{i}_kda",
                        detailed=detailed_kda,
                    )

                h_mid = (
                    g.mhc4_post(x, attn, layer=i, name=f"l{i}_mhc_attn_post", result_name="residual")
                    if residual_kind == "mhc4"
                    else g.residual_add(x, attn, name=f"l{i}_attn_residual", layer=i, result_name="residual")
                )

            with g.scope(f"layers.{i}.mlp"):
                ffn_in = (
                    g.mhc4_pre(
                        h_mid,
                        (f"{p}.hc_ffn_base", f"{p}.hc_ffn_fn", f"{p}.hc_ffn_scale"),
                        layer=i,
                        sinkhorn_iters=sinkhorn_iters,
                        name=f"l{i}_mhc_ffn_pre",
                        result_name="mhc_input",
                    )
                    if residual_kind == "mhc4"
                    else h_mid
                )
                f_norm = g.rms_norm(
                    ffn_in,
                    f"{p}.post_attention_layernorm.weight",
                    eps=eps,
                    name=f"l{i}_post_attn_norm",
                    result_name="norm",
                )

                if _is_moe(i):
                    ffn = moe_block(
                        g,
                        f_norm,
                        prefix=f"{p}.mlp",
                        layer=i,
                        n_experts=n_routed_experts,
                        topk=moe_topk,
                        moe_intermediate_size=moe_inter,
                        n_shared_experts=n_shared_experts,
                        swiglu_limit=moe_swiglu_limit,
                        routed_scaling_factor=routed_scaling,
                        has_e_score_bias=has_e_score_bias,
                        expand_expert_weights=expand_expert_weights,
                        weight_quant=weight_quant,
                        name_prefix=f"l{i}_moe",
                    )
                else:
                    ffn = dense_swiglu_block(
                        g,
                        f_norm,
                        prefix=f"{p}.mlp",
                        layer=i,
                        intermediate_size=dense_inter,
                        swiglu_limit=dense_swiglu_limit,
                        weight_quant=weight_quant,
                        name_prefix=f"l{i}_dense",
                    )

                return (
                    g.mhc4_post(h_mid, ffn, layer=i, name=f"l{i}_mhc_ffn_post", result_name="residual")
                    if residual_kind == "mhc4"
                    else g.residual_add(h_mid, ffn, name=f"l{i}_mlp_residual", layer=i, result_name="residual")
                )

        h = g.repeat_layers(num_layers, h, _layer)
        with g.scope("output"):
            h_f = g.rms_norm(h, final_norm_key, eps=eps, name="final_norm")
            logits = g.linear(h_f, lm_head_key, out_dim=vocab_size, role="replicated", weight_quant="bf16", name="lm_head", result_name="logits")
        g.outputs = (logits,)
        return g

    return ModelSpec(
        model_type=model_type,
        num_layers=num_layers,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        weights=weights,
        states=states,
        build_graph=_build_graph,
    )
