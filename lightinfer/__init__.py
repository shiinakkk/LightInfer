from typing import Any

from lightinfer.config import (
    EngineConfig,
    ForceFuseSpec,
    FusionConfig,
    MemoryConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpecConfig,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "EngineConfig",
    "ForceFuseSpec",
    "FusionConfig",
    "LightEngine",
    "MemoryConfig",
    "ModelConfig",
    "ParallelConfig",
    "SchedulerConfig",
    "SpecConfig",
]


def __getattr__(name: str) -> Any:
    if name == "LightEngine":
        from lightinfer.engine import LightEngine

        return LightEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
