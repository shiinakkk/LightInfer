"""Runtime configuration composing compiler-owned configs from `lightcompiler.config`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from lightcompiler.config import (
    CompileConfig,
    ForceFuseSpec,
    FusionConfig,
    ModelConfig,
    ParallelConfig,
)


@dataclass
class MemoryConfig:
    mem_fraction_static: float = 0.90
    kv_cache_dtype: Literal["fp8_e4m3", "bf16"] = "fp8_e4m3"
    page_size: int = 64
    kda_checkpoint_chunk_size: int = 4096
    mamba_full_memory_ratio: float = 0.50
    mamba_max_states_per_path: int = 2
    enable_hicache: bool = False
    hicache_host_memory_fraction: float = 0.76
    workspace_bytes: int = 256 * 1024 * 1024  # 256 MiB static LightOps workspace


@dataclass
class SchedulerConfig:
    max_running_requests: int = 32
    chunked_prefill_size: int = 16384
    prefill_decode_interval: int = 1
    enable_overlap: bool = True
    enable_radix_cache: bool = True


@dataclass
class SpecConfig:
    enabled: bool = True
    algorithm: Literal["mtp_eagle", "none"] = "mtp_eagle"
    num_steps: int = 5
    topk: int = 1
    num_draft_tokens: int = 6
    enable_replayssm: bool = True


@dataclass
class CudaGraphConfig:
    enable_decode_graph: bool = True
    decode_capture_sizes: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24, 32)
    enable_prefill_graph: bool = True
    prefill_graph_mode: Literal["breakable", "none"] = "breakable"
    prefill_max_tokens: int = 8192


@dataclass
class EngineConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    spec: SpecConfig = field(default_factory=SpecConfig)
    cuda_graph: CudaGraphConfig = field(default_factory=CudaGraphConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    dump_generated_dir: str | None = None
    use_dummy_weights: bool = False


__all__ = [
    "CompileConfig",
    "CudaGraphConfig",
    "EngineConfig",
    "ForceFuseSpec",
    "FusionConfig",
    "MemoryConfig",
    "ModelConfig",
    "ParallelConfig",
    "SchedulerConfig",
    "SpecConfig",
]
