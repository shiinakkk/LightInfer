from __future__ import annotations

import torch

from lightcompiler.frontend import ModelSpec, build_model_spec
from lightinfer.config import EngineConfig
from lightinfer.memory.radix_cache import RadixCache
from lightinfer.plugins.builtin.dsa_kv_state import DSAKVStateManager
from lightinfer.plugins.builtin.kda_state import KDAStateManager
from lightinfer.plugins.builtin.kv_state import StandardKVStateManager
from lightinfer.plugins.loader import load_plugins
from lightinfer.plugins.protocols import StateManager, get_scheduling_policy
from lightinfer.runtime.overlap import OverlapExecutor
from lightinfer.runtime.request import Request, SamplingParams
from lightinfer.runtime.scheduler import Scheduler
from lightinfer.runtime.worker import TPWorker


class LightEngine:
    """Top-level LightInfer microkernel engine assembling Compiler + Plugins + Runtime."""

    def __init__(
        self,
        cfg: EngineConfig,
        *,
        spec: ModelSpec | None = None,
        device: torch.device | str = "cpu",
        num_dsa_pages: int = 1024,
        num_kda_slots: int = 128,
        allocate_kv_tensors: bool = False,
        workspace_bytes: int = 1024 * 1024,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)

        # 1. Load any user-supplied standalone `.py` plugins before compiling
        if cfg.plugins:
            load_plugins(cfg.plugins)

        # 2. Build declarative ModelSpec and instantiate its declared StateManagers (model-agnostic)
        self.spec = spec or build_model_spec(cfg)
        mcfg = cfg.model
        self.state_managers: dict[str, StateManager] = {}
        for st in self.spec.states:
            if st.manager_kind == "dsa_kv":
                self.state_managers[st.name] = DSAKVStateManager(
                    num_dsa_layers=len(st.layer_indices),
                    num_pages=num_dsa_pages,
                    page_size=cfg.memory.page_size,
                    kv_lora_rank=mcfg.kv_lora_rank,
                    qk_rope_head_dim=mcfg.qk_rope_head_dim,
                    index_head_dim=mcfg.index_head_dim,
                    layer_indices=st.layer_indices,
                    device=self.device,
                    allocate_tensors=allocate_kv_tensors,
                )
            elif st.manager_kind == "kda_state":
                self.state_managers[st.name] = KDAStateManager(
                    num_kda_layers=len(st.layer_indices),
                    num_slots=num_kda_slots,
                    num_heads_per_rank=mcfg.num_attention_heads // max(1, cfg.parallel.tp_size),
                    head_dim=mcfg.kda_head_dim,
                    short_conv_k=mcfg.short_conv_kernel_size,
                    max_reqs=cfg.scheduler.max_running_requests,
                    replay_ring_capacity=cfg.spec.num_draft_tokens,
                    layer_indices=st.layer_indices,
                    device=self.device,
                    allocate_tensors=allocate_kv_tensors,
                )
            elif st.manager_kind == "kv_cache":
                self.state_managers[st.name] = StandardKVStateManager(
                    num_layers=len(st.layer_indices),
                    num_pages=num_dsa_pages,
                    page_size=cfg.memory.page_size,
                    num_kv_heads_per_rank=max(1, mcfg.num_attention_heads // max(1, cfg.parallel.tp_size)),
                    head_dim=max(2, self.spec.hidden_size // max(1, mcfg.num_attention_heads)),
                    layer_indices=st.layer_indices,
                    device=self.device,
                    allocate_tensors=allocate_kv_tensors,
                )

        self.radix_cache = RadixCache(
            state_managers=self.state_managers,
            chunk_size=cfg.memory.kda_checkpoint_chunk_size,
        )
        policy = get_scheduling_policy(cfg.scheduling_policy)()
        self.scheduler = Scheduler(cfg.scheduler, radix_cache=self.radix_cache, policy=policy)
        self.overlap = OverlapExecutor(self.scheduler, enabled=cfg.scheduler.enable_overlap)
        self.worker = TPWorker(
            cfg,
            device=self.device,
            spec=self.spec,
            workspace_bytes=workspace_bytes,
        )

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
