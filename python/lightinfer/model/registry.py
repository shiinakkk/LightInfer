from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch.nn as nn

from lightinfer.config import EngineConfig

_MODEL_REGISTRY: dict[str, type[nn.Module]] = {}


def register_model(model_type: str) -> Callable[[type[nn.Module]], type[nn.Module]]:
    def decorator(cls: type[nn.Module]) -> type[nn.Module]:
        _MODEL_REGISTRY[model_type] = cls
        return cls

    return decorator


def build_model(cfg: EngineConfig, **kwargs: Any) -> nn.Module:
    model_type = cfg.model.model_type
    if model_type not in _MODEL_REGISTRY:
        raise KeyError(
            f"Model type '{model_type}' is not registered (available: {sorted(_MODEL_REGISTRY)})"
        )
    return _MODEL_REGISTRY[model_type](cfg, **kwargs)
