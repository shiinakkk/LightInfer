from __future__ import annotations

import torch

from lightinfer.config import EngineConfig
from lightinfer.memory.dsa_kv_pool import DSAKVPool
from lightinfer.memory.hicache import HiCacheManager
from lightinfer.memory.hybrid_radix import HybridRadixCache
from lightinfer.memory.kda_state_pool import KDAStatePool
from lightinfer.runtime.overlap import OverlapExecutor
from lightinfer.runtime.request import Request, SamplingParams
from lightinfer.runtime.scheduler import Scheduler
from lightinfer.runtime.worker import TPWorker


class LightEngine:
    """Top-level LightInfer engine instance (one TP=4 or TP=8 serving unit)."""

    def __init__(
        self,
        cfg: EngineConfig,
        *,
        device: torch.device | str = "cpu",
        num_dsa_pages: int = 1024,
        num_kda_slots: int = 128,
        allocate_kv_tensors: bool = False,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        mcfg = cfg.model

        self.dsa_pool = DSAKVPool(
            num_dsa_layers=mcfg.num_dsa_layers,
            num_pages=num_dsa_pages,
            page_size=cfg.memory.page_size,
            kv_lora_rank=mcfg.kv_lora_rank,
            qk_rope_head_dim=mcfg.qk_rope_head_dim,
            index_head_dim=mcfg.index_head_dim,
            device=self.device,
            allocate_tensors=allocate_kv_tensors,
        )
        self.kda_pool = KDAStatePool(
            num_kda_layers=mcfg.num_kda_layers,
            num_slots=num_kda_slots,
            num_heads_per_rank=mcfg.num_attention_heads // cfg.parallel.tp_size,
            head_dim=mcfg.kda_head_dim,
            max_reqs=cfg.scheduler.max_running_requests,
            replay_ring_capacity=cfg.spec.num_draft_tokens,
            device=self.device,
            allocate_tensors=allocate_kv_tensors,
        )
        self.radix_cache = HybridRadixCache(
            dsa_pool=self.dsa_pool,
            kda_pool=self.kda_pool,
            chunk_size=cfg.memory.kda_checkpoint_chunk_size,
        )
        self.hicache = HiCacheManager(cfg.memory)
        self.scheduler = Scheduler(cfg.scheduler, radix_cache=self.radix_cache)
        self.overlap = OverlapExecutor(self.scheduler, enabled=cfg.scheduler.enable_overlap)
        self.worker = TPWorker(cfg, device=self.device)

    def submit(
        self,
        req_id: str,
        prompt_token_ids: list[int],
        sampling: SamplingParams | None = None,
    ) -> Request:
        req = Request(
            req_id=req_id,
            prompt_token_ids=prompt_token_ids,
            sampling=sampling or SamplingParams(),
        )
        self.scheduler.add_request(req)
        return req
