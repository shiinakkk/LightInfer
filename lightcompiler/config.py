"""Model-agnostic compiler configuration types (zero dependency on `lightinfer` or specific models).

`ModelConfig`, `ParallelConfig`, `FusionConfig`, `ForceFuseSpec`, and `CompileConfig`
define everything `lightcompiler` needs to lower and emit code. Model-specific config
subclasses (e.g. `GLM5NextConfig` in `models/glm5_next.py`) register themselves via
`@register_model_config("<model_type>")` so `ModelConfig.from_hf_config()` dispatches
cleanly without hardcoding any model architecture in the compiler.

`lightinfer.config.EngineConfig` composes these alongside runtime-only settings
(`MemoryConfig`, `SchedulerConfig`, `SpecConfig`, `CudaGraphConfig`).
"""

from __future__ import annotations

import importlib
import json
import pkgutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

TModelConfig = TypeVar("TModelConfig", bound="ModelConfig")

_MODEL_CONFIG_REGISTRY: dict[str, type[ModelConfig]] = {}
_MODELS_DISCOVERED = False


def _discover_model_configs() -> None:
    """Lazily import all modules under `models/` so `@register_model_config` runs."""
    global _MODELS_DISCOVERED
    if _MODELS_DISCOVERED:
        return
    _MODELS_DISCOVERED = True
    try:
        import models as models_pkg
    except ImportError:
        return
    for info in pkgutil.iter_modules(models_pkg.__path__, prefix=f"{models_pkg.__name__}."):
        importlib.import_module(info.name)


def register_model_config(model_type: str):
    """Register a model-specific `ModelConfig` subclass for HF `config.json` dispatch."""

    def decorator(cls: type[TModelConfig]) -> type[TModelConfig]:
        _MODEL_CONFIG_REGISTRY[model_type] = cls
        return cls

    return decorator


def get_model_config_cls(model_type: str) -> type[ModelConfig]:
    """Resolve a registered `ModelConfig` subclass by `model_type`, falling back to `ModelConfig`."""
    if model_type and model_type not in _MODEL_CONFIG_REGISTRY:
        _discover_model_configs()
    return _MODEL_CONFIG_REGISTRY.get(model_type, ModelConfig)


def _extract_hf_sections(model_path: str | Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    cfg_path = Path(model_path) / "config.json"
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    tc = raw.get("text_config", raw)
    qcfg = raw.get("quantization_config", tc.get("quantization_config", {}))
    return raw, tc, qcfg


@dataclass
class ModelConfig:
    """Model-agnostic base configuration shared across compilers, specs, and runtimes."""

    model_type: str = ""
    model_path: str = ""
    vocab_size: int = 32000
    hidden_size: int = 4096
    num_hidden_layers: int = 1
    num_attention_heads: int = 32
    intermediate_size: int = 11008
    n_routed_experts: int = 0
    n_shared_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 32768
    eos_token_ids: tuple[int, ...] = ()
    quant_method: str = "bf16"
    fp8_block_size: tuple[int, int] = (128, 128)
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_hf_config(cls, model_path: str | Path) -> ModelConfig:
        raw, tc, qcfg = _extract_hf_sections(model_path)
        model_type = str(raw.get("model_type", tc.get("model_type", "")))
        if cls is ModelConfig and model_type:
            target_cls = get_model_config_cls(model_type)
            if target_cls is not ModelConfig:
                return target_cls.from_hf_config(model_path)

        block = tuple(qcfg.get("weight_block_size", [128, 128]))
        eos_raw = tc.get("eos_token_id", raw.get("eos_token_id", ()))
        if isinstance(eos_raw, int):
            eos_ids: tuple[int, ...] = (eos_raw,)
        elif isinstance(eos_raw, (list, tuple)):
            eos_ids = tuple(int(x) for x in eos_raw)
        else:
            eos_ids = ()

        known_keys = {
            "model_type",
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "intermediate_size",
            "n_routed_experts",
            "n_shared_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "rms_norm_eps",
            "max_position_embeddings",
            "eos_token_id",
            "quantization_config",
            "text_config",
        }
        extra = {k: v for k, v in tc.items() if k not in known_keys}
        return cls(
            model_type=model_type,
            model_path=str(model_path),
            vocab_size=int(tc.get("vocab_size", raw.get("vocab_size", 32000))),
            hidden_size=int(tc.get("hidden_size", 4096)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 1)),
            num_attention_heads=int(tc.get("num_attention_heads", 32)),
            intermediate_size=int(tc.get("intermediate_size", 11008)),
            n_routed_experts=int(tc.get("n_routed_experts", tc.get("num_local_experts", 0))),
            n_shared_experts=int(tc.get("n_shared_experts", 0)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 0)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 0)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-5)),
            max_position_embeddings=int(tc.get("max_position_embeddings", 32768)),
            eos_token_ids=eos_ids,
            quant_method=str(qcfg.get("quant_method", "bf16")),
            fp8_block_size=(int(block[0]), int(block[1])),
            extra=extra,
        )


@dataclass
class ParallelConfig:
    tp_size: int = 4
    dp_size: int = 1
    ep_size: int = 1
    use_symm_mem_allreduce: bool = True


@dataclass(frozen=True)
class ForceFuseSpec:
    """Explicitly force a contiguous sequence of IR node names into a target LightOps fused op."""

    nodes: tuple[str, ...]
    target: str


@dataclass
class FusionConfig:
    """User-controlled fusion overrides for accuracy bisection, A/B profiling, and layer pinning."""

    disable_fusions: list[str] = field(default_factory=list)  # ["*"] disables all auto fusions
    only_fusions: list[str] | None = None                     # Whitelist mode when not None
    no_fuse_nodes: list[str] = field(default_factory=list)    # fnmatch globs, e.g. ["l0_*", "l44_*"]
    force_fusions: list[ForceFuseSpec] = field(default_factory=list)


@dataclass
class CompileConfig:
    """Standalone compiler configuration accepted by all `lightcompiler` passes & frontends."""

    model: ModelConfig = field(default_factory=ModelConfig)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    workspace_bytes: int = 256 * 1024 * 1024
    max_prefill_tokens: int = 16384
