"""FP8 E4M3 (128x128 block-wise) & BF16 safetensors weight loader with TP/EP sharding.

Strictly driven by `ModelSpec.weights` + `lightcompiler.parallelism.resolve_weight_shard`.
Also pre-packs fused `w13` (gate+up) and stacked MoE expert tensors for LightOps GEMMs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightops
import torch

from lightcompiler.passes.core.parallelism import resolve_weight_shard
from lightcompiler.frontend import ModelSpec, WeightSpec
from lightinfer.config import EngineConfig


class WeightStore(dict[str, torch.Tensor]):
    """Dictionary of GPU-resident, TP-sharded and pre-packed weights."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.meta: dict[str, Any] = {}


def _shard_slice(
    tensor: torch.Tensor,
    shard_mode: str,
    rank: int,
    world_size: int,
) -> torch.Tensor:
    if world_size <= 1 or shard_mode == "replicated":
        return tensor
    if shard_mode == "col":
        dim0 = tensor.shape[0]
        assert dim0 % world_size == 0, f"col-shard dim0={dim0} not divisible by tp={world_size}"
        chunk = dim0 // world_size
        return tensor[rank * chunk : (rank + 1) * chunk].contiguous()
    if shard_mode == "row":
        if tensor.ndim < 2:
            return tensor
        dim1 = tensor.shape[1]
        assert dim1 % world_size == 0, f"row-shard dim1={dim1} not divisible by tp={world_size}"
        chunk = dim1 // world_size
        return tensor[:, rank * chunk : (rank + 1) * chunk].contiguous()
    return tensor


def _infer_extra_shard_mode(key: str, tp_size: int) -> str | None:
    """Handle non-WeightSpec or per-head 1D KDA vectors that must shard across TP."""
    if tp_size <= 1:
        return "replicated"
    if key.endswith((".self_attn.A_log", ".self_attn.dt_bias")):
        return "col"
    return None


def _pack_concat_with_views(
    store: WeightStore,
    source_keys: tuple[str, ...],
    packed_key: str,
    *,
    splits_meta_key: str | None = None,
) -> bool:
    """Concatenate sibling weights along dim=0 and preserve zero-copy slice views for original keys.

    Keeping zero-copy views allows disabling `horizontal_gemm_fusion` for A/B testing or
    hot-reloading unfused forwards against the exact same GPU-resident WeightStore with zero extra VRAM.
    """
    if not all(k in store for k in source_keys):
        return False
    tensors = [store[k] for k in source_keys]
    splits = tuple(t.shape[0] for t in tensors)
    fused = torch.cat(tensors, dim=0).contiguous()
    store[packed_key] = fused
    if splits_meta_key is not None:
        store.meta[splits_meta_key] = splits
    offset = 0
    for k, sz in zip(source_keys, splits, strict=True):
        store[k] = fused[offset : offset + sz]
        offset += sz

    scale_keys = tuple(f"{k}_scale_inv" for k in source_keys)
    if all(sk in store for sk in scale_keys):
        s_tensors = [store[sk] for sk in scale_keys]
        s_splits = tuple(t.shape[0] for t in s_tensors)
        s_fused = torch.cat(s_tensors, dim=0).contiguous()
        store[f"{packed_key}_scale_inv"] = s_fused
        s_off = 0
        for sk, sz in zip(scale_keys, s_splits, strict=True):
            store[sk] = s_fused[s_off : s_off + sz]
            s_off += sz
    return True


def _pack_fused_weights(store: WeightStore, cfg: EngineConfig, num_layers: int) -> None:
    """Pre-fuse sibling weights (w13, qkvfgb, qkv) with zero-copy slice views + stack MoE experts."""
    m = cfg.model

    # Discover all layer prefixes present in the WeightStore (model-agnostic!)
    layer_prefixes: list[str] = []
    seen_prefixes: set[str] = set()
    for k in store:
        if ".layers." in k:
            head, rest = k.split(".layers.", 1)
            layer_str = rest.split(".", 1)[0]
            pfx = f"{head}.layers.{layer_str}"
            if pfx not in seen_prefixes:
                seen_prefixes.add(pfx)
                layer_prefixes.append(pfx)
    # Fallback to canonical GLM prefix if needed
    for layer in range(num_layers):
        pfx = f"model.language_model.layers.{layer}"
        if pfx not in seen_prefixes:
            seen_prefixes.add(pfx)
            layer_prefixes.append(pfx)

    for p in layer_prefixes:
        # 1. Dense FFN: gate_proj + up_proj -> w13 (preserving zero-copy views)
        _pack_concat_with_views(
            store,
            (f"{p}.mlp.gate_proj.weight", f"{p}.mlp.up_proj.weight"),
            f"{p}.mlp.w13.weight",
        )

        # 2. MoE Shared Expert: gate_proj + up_proj -> w13 (preserving zero-copy views)
        _pack_concat_with_views(
            store,
            (f"{p}.mlp.shared_experts.gate_proj.weight", f"{p}.mlp.shared_experts.up_proj.weight"),
            f"{p}.mlp.shared_experts.w13.weight",
        )

        # 3. MoE Routed Experts: stack [E_local, 2*inter, H] and [E_local, H, inter]
        w13_list: list[torch.Tensor] = []
        w13_s_list: list[torch.Tensor] = []
        w2_list: list[torch.Tensor] = []
        w2_s_list: list[torch.Tensor] = []
        for e in range(m.n_routed_experts):
            egk = f"{p}.mlp.experts.{e}.gate_proj.weight"
            euk = f"{p}.mlp.experts.{e}.up_proj.weight"
            edk = f"{p}.mlp.experts.{e}.down_proj.weight"
            if egk not in store:
                continue
            w13_list.append(torch.cat([store.pop(egk), store.pop(euk)], dim=0))
            w2_list.append(store.pop(edk))
            egsk, eusk, edsk = f"{egk}_scale_inv", f"{euk}_scale_inv", f"{edk}_scale_inv"
            if egsk in store and eusk in store:
                w13_s_list.append(torch.cat([store.pop(egsk), store.pop(eusk)], dim=0))
            if edsk in store:
                w2_s_list.append(store.pop(edsk))

        if w13_list:
            store[f"{p}.mlp.experts.w13.weight"] = torch.stack(w13_list, dim=0).contiguous()
            store[f"{p}.mlp.experts.w2.weight"] = torch.stack(w2_list, dim=0).contiguous()
            for projection, scales in (("w13", w13_s_list), ("w2", w2_s_list)):
                if not scales:
                    continue
                prefix = f"{p}.mlp.experts.{projection}"
                scale = torch.stack(scales, dim=0).contiguous()
                store[f"{prefix}.weight_scale_inv"] = scale
                groups, n, k_dim = store[f"{prefix}.weight"].shape
                if (
                    not scale.is_cuda or n % 128 or k_dim % 128
                    or scale.shape != (groups, n // 128, k_dim // 128)
                ):
                    continue
                try:
                    store[f"{prefix}.sfb_packed"] = lightops.ops.pack_sf_ue8m0(scale)
                except (ImportError, AttributeError, ValueError, RuntimeError):
                    continue

        # 4. Pre-split DSA kv_b_proj into w_uk & w_uv
        kv_bk = f"{p}.self_attn.kv_b_proj.weight"
        if kv_bk in store:
            kv_b = store[kv_bk]
            qk_nope_dim = int(getattr(m, "qk_nope_head_dim", 256))
            v_head_dim = int(getattr(m, "v_head_dim", qk_nope_dim))
            kv_lora_rank = int(getattr(m, "kv_lora_rank", kv_b.shape[1]))
            h_local = kv_b.shape[0] // (qk_nope_dim + v_head_dim)
            kv_b_3d = kv_b.view(h_local, qk_nope_dim + v_head_dim, kv_lora_rank)
            store[f"{p}.self_attn.w_uk"] = kv_b_3d[:, :qk_nope_dim, :].contiguous()
            store[f"{p}.self_attn.w_uk_t"] = kv_b_3d[:, :qk_nope_dim, :].transpose(1, 2).contiguous()
            store[f"{p}.self_attn.w_uv"] = kv_b_3d[:, qk_nope_dim:, :].contiguous()

        # 5. Squeeze KDA conv1d weights [D_local, 1, 4] -> [D_local, 4]
        for ck in (
            f"{p}.self_attn.q_conv1d.weight",
            f"{p}.self_attn.k_conv1d.weight",
            f"{p}.self_attn.v_conv1d.weight",
        ):
            if ck in store and store[ck].ndim == 3:
                store[ck] = store[ck].squeeze(1).contiguous()

        # 6. Horizontal projection packing (KDA 6-way qkvfgb or standard GQA 3-way qkv), keeping slice views
        kda_keys = (
            f"{p}.self_attn.q_proj.weight",
            f"{p}.self_attn.k_proj.weight",
            f"{p}.self_attn.v_proj.weight",
            f"{p}.self_attn.f_a_proj.weight",
            f"{p}.self_attn.g_a_proj.weight",
            f"{p}.self_attn.b_proj.weight",
        )
        if not _pack_concat_with_views(
            store,
            kda_keys,
            f"{p}.self_attn.qkvfgb_proj.weight",
            splits_meta_key=f"{p}.self_attn.qkvfgb_splits",
        ):
            gqa_keys = (
                f"{p}.self_attn.q_proj.weight",
                f"{p}.self_attn.k_proj.weight",
                f"{p}.self_attn.v_proj.weight",
            )
            _pack_concat_with_views(
                store,
                gqa_keys,
                f"{p}.self_attn.qkv_proj.weight",
                splits_meta_key=f"{p}.self_attn.qkv_splits",
            )


def _iter_dedup_weights(
    spec: ModelSpec,
    companion_specs: tuple[ModelSpec, ...] = (),
) -> list[Any]:
    out: list[Any] = []
    seen: set[str] = set()
    for cur in (spec, *companion_specs):
        for ws in cur.weights:
            if ws.key not in seen:
                seen.add(ws.key)
                out.append(ws)
    return out


def load_safetensors_weights(
    model_dir: str | Path,
    spec: ModelSpec,
    cfg: EngineConfig,
    *,
    companion_specs: tuple[ModelSpec, ...] = (),
    device: torch.device | str = "cuda:0",
    tp_rank: int = 0,
    tp_size: int | None = None,
    max_layers: int | None = None,
) -> WeightStore:
    """Load real HuggingFace FP8/BF16 safetensors shards with TP sharding & fused packing."""
    from safetensors import safe_open

    model_path = Path(model_dir)
    dev = torch.device(device)
    tp = tp_size if tp_size is not None else cfg.parallel.tp_size
    num_layers = min(max_layers, cfg.model.num_hidden_layers) if max_layers is not None else cfg.model.num_hidden_layers

    index_path = model_path / "model.safetensors.index.json"
    if index_path.exists():
        with index_path.open("r", encoding="utf-8") as f:
            weight_map: dict[str, str] = json.load(f)["weight_map"]
    else:
        single = model_path / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"No safetensors index or file in {model_path}")
        with safe_open(str(single), framework="pt", device="cpu") as f:
            weight_map = {k: single.name for k in f.keys()}

    # Build lookup from WeightSpec -> shard mode
    shard_by_key: dict[str, str] = {}
    needed_keys: set[str] = set()
    for ws in _iter_dedup_weights(spec, companion_specs):
        # Filter layers beyond explicit max_layers only (preserve MTP layers like layers.45)
        if max_layers is not None and ".layers." in ws.key:
            layer_idx = int(ws.key.split(".layers.")[1].split(".")[0])
            if layer_idx >= max_layers:
                continue
        mode = _infer_extra_shard_mode(ws.key, tp) or resolve_weight_shard(ws.role, cfg)
        shard_by_key[ws.key] = mode
        needed_keys.add(ws.key)
        if ws.has_fp8_scale and ws.scale_key:
            shard_by_key[ws.scale_key] = mode
            needed_keys.add(ws.scale_key)

    # Group needed keys by shard file so each safetensors file is opened once
    by_shard: dict[str, list[str]] = {}
    for k in needed_keys:
        if k in weight_map:
            by_shard.setdefault(weight_map[k], []).append(k)

    store = WeightStore()
    for shard_name, keys in sorted(by_shard.items()):
        shard_file = model_path / shard_name
        with safe_open(str(shard_file), framework="pt", device="cpu") as f:
            for k in keys:
                mode = shard_by_key[k]
                if tp > 1 and mode in ("col", "row"):
                    # Slice directly via safetensors slice to avoid reading unused TP shards!
                    sl = f.get_slice(k)
                    shape = sl.get_shape()
                    if mode == "col":
                        chunk = shape[0] // tp
                        t = sl[tp_rank * chunk : (tp_rank + 1) * chunk]
                    else:
                        chunk = shape[1] // tp
                        t = sl[:, tp_rank * chunk : (tp_rank + 1) * chunk]
                    store[k] = t.contiguous().to(dev)
                else:
                    store[k] = f.get_tensor(k).to(dev)

    _pack_fused_weights(store, cfg, num_layers)
    store.meta["num_layers_loaded"] = num_layers
    store.meta["tp_rank"] = tp_rank
    store.meta["tp_size"] = tp
    return store


def load_dummy_weights(
    spec: ModelSpec,
    cfg: EngineConfig,
    *,
    companion_specs: tuple[ModelSpec, ...] = (),
    device: torch.device | str = "cpu",
    tp_rank: int = 0,
    tp_size: int | None = None,
    max_layers: int | None = None,
    seed: int = 42,
) -> WeightStore:
    """Create small-magnitude synthetic weights matching ModelSpec + TP sharding for testing."""
    dev = torch.device(device)
    tp = tp_size if tp_size is not None else cfg.parallel.tp_size
    num_layers = min(max_layers, cfg.model.num_hidden_layers) if max_layers is not None else cfg.model.num_hidden_layers
    gen = torch.Generator(device="cpu").manual_seed(seed + tp_rank)

    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
        "fp8_e4m3": torch.float8_e4m3fn,
    }
    store = WeightStore()
    for ws in _iter_dedup_weights(spec, companion_specs):
        if max_layers is not None and ".layers." in ws.key:
            layer_idx = int(ws.key.split(".layers.")[1].split(".")[0])
            if layer_idx >= max_layers:
                continue
        mode = _infer_extra_shard_mode(ws.key, tp) or resolve_weight_shard(ws.role, cfg)
        shape = list(ws.shape)
        if tp > 1 and mode == "col":
            shape[0] //= tp
        elif tp > 1 and mode == "row" and len(shape) >= 2:
            shape[1] //= tp

        dt = dtype_map.get(ws.dtype, torch.bfloat16)
        if ws.key.endswith(("layernorm.weight", "norm.weight", "o_norm.weight")):
            t = torch.ones(shape, dtype=dt)
        elif ws.key.endswith(("hc_attn_scale", "hc_ffn_scale")):
            t = torch.full(shape, 0.05, dtype=dt)
        elif ws.key.endswith(("hc_attn_base", "hc_ffn_base", "A_log", "dt_bias", "e_score_correction_bias", "k_norm.bias")):
            t = torch.zeros(shape, dtype=dt)
        elif dt == torch.float8_e4m3fn:
            t = (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.02).clamp(-448, 448).to(dt)
        else:
            t = (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.02).to(dt)
        store[ws.key] = t.to(dev)

        if ws.has_fp8_scale and ws.scale_key:
            s_shape = [max(1, (d + 127) // 128) for d in shape]
            store[ws.scale_key] = torch.ones(s_shape, dtype=torch.float32, device=dev)

    _pack_fused_weights(store, cfg, num_layers)
    store.meta["num_layers_loaded"] = num_layers
    store.meta["tp_rank"] = tp_rank
    store.meta["tp_size"] = tp
    return store
