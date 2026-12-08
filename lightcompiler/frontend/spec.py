from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from lightcompiler.config import CompileConfig

WeightRole = Literal[
    "replicated",
    "attn_col",
    "attn_row",
    "dense_col",
    "dense_row",
    "moe_expert_col",
    "moe_expert_row",
]


@dataclass(frozen=True)
class WeightSpec:
    """Declarative mapping from safetensors weight key(s) to logical role & packing rules.

    Sharding ('col' | 'row' | 'expert' | 'replicated') is NOT hardcoded here; it is derived
    dynamically by `ParallelismPass` from `role` + `ParallelConfig` (TP / TP+EP / DEP).
    """

    key: str
    shape: tuple[int, ...]
    dtype: str  # "fp8_e4m3" | "bf16" | "fp32"
    role: WeightRole = "replicated"
    has_fp8_scale: bool = False
    scale_key: str | None = None
    pack_group: str | None = None  # e.g. "w13" to fuse gate_proj + up_proj on load


@dataclass(frozen=True)
class StateSpec:
    """Declarative state requirement bound to a registered StateManager plugin."""

    name: str
    manager_kind: str  # e.g. "dsa_kv" | "kda_state" | custom plugin name
    layer_indices: tuple[int, ...] = ()
    supports_prefix_cache: bool = True
    supports_spec_rollback: bool = True
    meta: dict[str, Any] = field(default_factory=dict, hash=False)


@dataclass
class ModelSpec:
    """Level-1 declarative model description compiled by lightcompiler."""

    model_type: str
    num_layers: int
    hidden_size: int
    vocab_size: int
    weights: list[WeightSpec] = field(default_factory=list)
    states: list[StateSpec] = field(default_factory=list)
    # Optional companion draft model_type (e.g. "glm5_next_mtp" for co-located MTP / EAGLE draft)
    draft_model_type: str | None = None
    # Execution phases compiled for this model (e.g. ("prefill", "decode") for MTP draft heads)
    phases: tuple[str, ...] = ("prefill", "decode", "verify")
    # Builder callback emitting the MacroGraph for compiler lowering & codegen
    build_graph: Callable[[CompileConfig], object] | None = None


_SPEC_REGISTRY: dict[str, Callable[[CompileConfig], ModelSpec]] = {}
_MODELS_DISCOVERED: bool = False


def discover_builtin_models(*, force: bool = False) -> None:
    """Auto-discover and import declarative model specs from the top-level `models` package."""
    global _MODELS_DISCOVERED
    if _MODELS_DISCOVERED and not force:
        return
    _MODELS_DISCOVERED = True
    try:
        import models as models_pkg
    except ImportError:
        return
    pkg_path = getattr(models_pkg, "__path__", None)
    if pkg_path is None:
        return
    for mod_info in pkgutil.iter_modules(pkg_path):
        if mod_info.name.startswith("_"):
            continue
        importlib.import_module(f"models.{mod_info.name}")


def register_model_spec(
    model_type: str,
) -> Callable[[Callable[[CompileConfig], ModelSpec]], Callable[[CompileConfig], ModelSpec]]:
    def decorator(fn: Callable[[CompileConfig], ModelSpec]) -> Callable[[CompileConfig], ModelSpec]:
        _SPEC_REGISTRY[model_type] = fn
        return fn

    return decorator


def build_model_spec(cfg: CompileConfig, *, model_type: str | None = None) -> ModelSpec:
    resolved_type = model_type or cfg.model.model_type
    if resolved_type not in _SPEC_REGISTRY:
        discover_builtin_models()
    if resolved_type not in _SPEC_REGISTRY:
        raise KeyError(
            f"ModelSpec '{resolved_type}' is not registered (available: {sorted(_SPEC_REGISTRY)})"
        )
    return _SPEC_REGISTRY[resolved_type](cfg)


def build_draft_model_spec(
    cfg: CompileConfig,
    main_spec: ModelSpec | None = None,
) -> ModelSpec | None:
    """Build the companion draft ModelSpec declared by `main_spec.draft_model_type`, if any."""
    spec = main_spec or build_model_spec(cfg)
    if not spec.draft_model_type:
        return None
    return build_model_spec(cfg, model_type=spec.draft_model_type)


def list_model_specs() -> list[str]:
    discover_builtin_models()
    return sorted(_SPEC_REGISTRY.keys())
