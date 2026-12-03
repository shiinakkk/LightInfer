from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass
class ModelConfig:
    """Architecture spec for GLM-5.3-Flash (glm5_next) and future hybrid models."""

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
    def from_hf_config(cls, model_path: str | Path) -> ModelConfig:
        cfg_path = Path(model_path) / "config.json"
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        tc = raw.get("text_config", raw)
        qcfg = raw.get("quantization_config", tc.get("quantization_config", {}))
        block = tuple(qcfg.get("weight_block_size", [128, 128]))
        return cls(
            model_type=raw.get("model_type", "glm5_next"),
            model_path=str(model_path),
            vocab_size=tc.get("vocab_size", raw.get("vocab_size", 154880)),
            hidden_size=tc.get("hidden_size", 4096),
            num_hidden_layers=tc.get("num_hidden_layers", 45),
            num_attention_heads=tc.get("num_attention_heads", 64),
            n_routed_experts=tc.get("n_routed_experts", 288),
            num_experts_per_tok=tc.get("num_experts_per_tok", 8),
            num_nextn_predict_layers=tc.get("num_nextn_predict_layers", 1),
            quant_method=qcfg.get("quant_method", "fp8"),
            fp8_block_size=(int(block[0]), int(block[1])),
        )


@dataclass
class ParallelConfig:
    tp_size: int = 4
    dp_size: int = 1
    ep_size: int = 1
    use_symm_mem_allreduce: bool = True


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
class EngineConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    spec: SpecConfig = field(default_factory=SpecConfig)
    cuda_graph: CudaGraphConfig = field(default_factory=CudaGraphConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    plugins: list[str] = field(default_factory=list)
    scheduling_policy: str = "default"
    dump_generated_dir: str | None = None
    use_dummy_weights: bool = False
