from __future__ import annotations

from lightinfer.config import MemoryConfig


class HiCacheManager:
    """Milestone 5: Host DRAM tiered cache (Pinned DRAM + coalesced async DMA via LightOps).

    Offloads evicted HybridRadixCache nodes (both 11-layer DSA FP8 KV pages and 34-layer
    KDA state checkpoints) to host DRAM and asynchronously prefetches on prefix hit.
    """

    def __init__(self, mem_cfg: MemoryConfig) -> None:
        self.enabled = mem_cfg.enable_hicache
        self.host_memory_fraction = mem_cfg.hicache_host_memory_fraction

    def offload_async(self, chunk_id: str) -> None:
        if not self.enabled:
            return
        raise NotImplementedError("HiCache async D2H offload will be implemented in Milestone 5")

    def prefetch_async(self, chunk_id: str) -> None:
        if not self.enabled:
            return
        raise NotImplementedError("HiCache async H2D prefetch will be implemented in Milestone 5")
