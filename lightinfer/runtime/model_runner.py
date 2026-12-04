from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import lightops

from lightcompiler.codegen import CompiledModelArtifact
from lightcompiler.passes import compile_model_spec
from lightcompiler.specs.base import ModelSpec, build_model_spec
from lightinfer.config import EngineConfig
from lightinfer.plugins.builtin.dsa_kv_state import DSAKVStateManager
from lightinfer.plugins.builtin.kda_state import KDAStateManager
from lightinfer.plugins.protocols import Speculator, get_speculator
from lightinfer.runtime.context import BatchMeta, ExecContext
from lightinfer.runtime.cuda_graph import CudaGraphRunner
from lightinfer.weights.loader import WeightStore, load_dummy_weights, load_safetensors_weights


class ModelRunner:
    """Compiles a declarative ModelSpec via lightcompiler and executes generated forward_*."""

    def __init__(
        self,
        cfg: EngineConfig,
        *,
        device: torch.device | str = "cpu",
        spec: ModelSpec | None = None,
        workspace_bytes: int = 32 * 1024 * 1024,
        tp_group: Any = None,
        tp_rank: int = 0,
        tp_size: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.tp_rank = tp_rank
        self.tp_size = tp_size if tp_size is not None else cfg.parallel.tp_size
        self.spec = spec or build_model_spec(cfg)
        self.artifact: CompiledModelArtifact = compile_model_spec(self.spec, cfg)
        if cfg.dump_generated_dir:
            self.artifact.dump(cfg.dump_generated_dir)

        self._compiled_mod = self.artifact.compile_module()
        self.forward_prefill = getattr(self._compiled_mod, "forward_prefill")
        self.forward_decode = getattr(self._compiled_mod, "forward_decode")
        self.forward_verify = getattr(self._compiled_mod, "forward_verify")

        self.cuda_graph = CudaGraphRunner(cfg.cuda_graph)
        self.speculator: Speculator | None = (
            get_speculator(cfg.spec.algorithm)(cfg.spec) if cfg.spec.enabled else None
        )
        self.ctx = ExecContext.create(
            self.device,
            workspace_bytes=workspace_bytes,
            tp_group=tp_group,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            rope_dim=self.cfg.model.index_head_dim,
        )
        self.weights: WeightStore | None = None
        self.states: dict[str, Any] = {}
        self._req_kda_slot: dict[str, int] = {}
        self._req_dsa_pages: dict[str, list[int]] = {}
        self._req_seq_len: dict[str, int] = {}
        self._decode_graph_buffers: dict[int, dict[str, Any]] = {}

    def load_weights(
        self,
        model_dir: str | Path | None = None,
        *,
        dummy: bool = False,
        max_layers: int | None = None,
    ) -> WeightStore:
        if dummy or model_dir is None:
            self.weights = load_dummy_weights(
                self.spec,
                self.cfg,
                device=self.device,
                tp_rank=self.tp_rank,
                tp_size=self.tp_size,
                max_layers=max_layers,
            )
        else:
            self.weights = load_safetensors_weights(
                model_dir,
                self.spec,
                self.cfg,
                device=self.device,
                tp_rank=self.tp_rank,
                tp_size=self.tp_size,
                max_layers=max_layers,
            )
        return self.weights

    def init_states(
        self,
        *,
        num_kda_slots: int = 32,
        num_dsa_pages: int = 256,
        kv_dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, Any]:
        m = self.cfg.model
        kda_layers = tuple(i for i in range(m.num_hidden_layers) if not m.is_dsa_layer(i))
        dsa_layers = tuple(i for i in range(m.num_hidden_layers) if m.is_dsa_layer(i))
        heads_per_rank = m.num_attention_heads // max(1, self.tp_size)

        self.states = {
            "kda_state": KDAStateManager(
                num_kda_layers=len(kda_layers),
                num_slots=num_kda_slots,
                num_heads_per_rank=heads_per_rank,
                head_dim=m.kda_head_dim,
                short_conv_k=m.short_conv_kernel_size,
                layer_indices=kda_layers,
                device=self.device,
                allocate_tensors=True,
            ),
            "dsa_kv": DSAKVStateManager(
                num_dsa_layers=len(dsa_layers),
                num_pages=num_dsa_pages,
                page_size=self.cfg.memory.page_size,
                kv_lora_rank=m.kv_lora_rank,
                qk_rope_head_dim=m.qk_rope_head_dim,
                index_head_dim=m.index_head_dim,
                kv_dtype=kv_dtype,
                indexer_dtype=torch.bfloat16,
                layer_indices=dsa_layers,
                device=self.device,
                allocate_tensors=True,
            ),
        }
        return self.states

    def _ensure_req_allocated(self, req_id: str, total_tokens: int) -> tuple[int, list[int]]:
        page_size = self.cfg.memory.page_size
        if req_id not in self._req_kda_slot:
            self._req_kda_slot[req_id] = self.states["kda_state"].alloc(req_id, 1)[0]
            self._req_dsa_pages[req_id] = []
            self._req_seq_len[req_id] = 0
        pages = self._req_dsa_pages[req_id]
        need_pages = (total_tokens + page_size - 1) // page_size
        if need_pages > len(pages):
            pages.extend(self.states["dsa_kv"].alloc(req_id, need_pages - len(pages)))
        return self._req_kda_slot[req_id], pages

    def release_req(self, req_id: str) -> None:
        if req_id in self._req_kda_slot:
            self.states["kda_state"].free([self._req_kda_slot.pop(req_id)])
        if req_id in self._req_dsa_pages:
            self.states["dsa_kv"].free(self._req_dsa_pages.pop(req_id))
        self._req_seq_len.pop(req_id, None)

    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor, req_id: str = "req0") -> torch.Tensor:
        assert self.weights is not None and self.states, "Call load_weights() and init_states() first"
        ids = input_ids.to(self.device, dtype=torch.long).reshape(-1)
        t_len = ids.shape[0]
        page_size = self.cfg.memory.page_size

        kda_slot, pages = self._ensure_req_allocated(req_id, t_len)
        positions = torch.arange(t_len, dtype=torch.int32, device=self.device)
        slots = [pages[p // page_size] * page_size + (p % page_size) for p in range(t_len)]
        slot_mapping = torch.tensor(slots, dtype=torch.int32, device=self.device)
        block_table = torch.tensor([pages], dtype=torch.int32, device=self.device)
        seq_lens = torch.tensor([t_len], dtype=torch.int32, device=self.device)
        kda_idx = torch.tensor([kda_slot], dtype=torch.int32, device=self.device)
        cu_seqlens = torch.tensor([0, t_len], dtype=torch.int32, device=self.device)

        self.ctx.workspace.reset()
        self.ctx.batch_meta = BatchMeta(
            positions=positions,
            slot_mapping=slot_mapping,
            block_table=block_table,
            seq_lens=seq_lens,
            kda_cache_indices=kda_idx,
            cu_seqlens=cu_seqlens,
            is_prefill=True,
        )
        logits = self.forward_prefill(ids, self.weights, self.states, self.ctx)
        self._req_seq_len[req_id] = t_len
        return logits

    @torch.inference_mode()
    def capture_decode_graphs(
        self,
        batch_sizes: tuple[int, ...] = (1,),
        *,
        max_pages: int = 64,
    ) -> list[int]:
        """Capture static CUDA Graphs for decode batch sizes (CUDA-only, zero host sync)."""
        assert self.weights is not None and self.states, "Call load_weights() and init_states() first"
        if self.device.type != "cuda" or not self.cfg.cuda_graph.enable_decode_graph:
            return []

        captured: list[int] = []
        kda_dummy_slot = self.states["kda_state"].num_slots - 1
        dsa_dummy_page = self.states["dsa_kv"].num_pages - 1
        page_size = self.cfg.memory.page_size
        vocab_size = self.cfg.model.vocab_size

        for bs in batch_sizes:
            static_ids = torch.zeros((bs,), dtype=torch.long, device=self.device)
            static_pos = torch.zeros((bs,), dtype=torch.int32, device=self.device)
            static_slot = torch.full((bs,), dsa_dummy_page * page_size, dtype=torch.int32, device=self.device)
            static_bt = torch.full((bs, max_pages), dsa_dummy_page, dtype=torch.int32, device=self.device)
            static_seq = torch.ones((bs,), dtype=torch.int32, device=self.device)
            static_kda = torch.full((bs,), kda_dummy_slot, dtype=torch.int32, device=self.device)
            static_logits = torch.empty((bs, vocab_size), dtype=torch.bfloat16, device=self.device)

            static_meta = BatchMeta(
                positions=static_pos,
                slot_mapping=static_slot,
                block_table=static_bt,
                seq_lens=static_seq,
                kda_cache_indices=static_kda,
                is_prefill=False,
            )

            def _capture_fn(
                _ids=static_ids,
                _meta=static_meta,
                _out=static_logits,
            ) -> None:
                self.ctx.workspace.reset()
                self.ctx.batch_meta = _meta
                logits = self.forward_decode(_ids, self.weights, self.states, self.ctx)
                _out.copy_(logits)

            self.cuda_graph.capture_decode(bs, _capture_fn)
            self._decode_graph_buffers[bs] = {
                "token_ids": static_ids,
                "positions": static_pos,
                "slot_mapping": static_slot,
                "block_table": static_bt,
                "seq_lens": static_seq,
                "kda_cache_indices": static_kda,
                "logits": static_logits,
                "max_pages": max_pages,
            }
            captured.append(bs)
        return captured

    @torch.inference_mode()
    def decode_step(self, token_id: torch.Tensor, req_id: str = "req0") -> torch.Tensor:
        assert self.weights is not None and self.states, "Call load_weights() and init_states() first"
        ids = token_id.to(self.device, dtype=torch.long).reshape(1)
        pos = self._req_seq_len[req_id]
        new_len = pos + 1
        page_size = self.cfg.memory.page_size

        kda_slot, pages = self._ensure_req_allocated(req_id, new_len)
        phys_slot = pages[pos // page_size] * page_size + (pos % page_size)

        if self.cuda_graph.has_decode_graph(1) and len(pages) <= self._decode_graph_buffers[1]["max_pages"]:
            buf = self._decode_graph_buffers[1]
            buf["token_ids"].copy_(ids)
            buf["positions"].fill_(pos)
            buf["slot_mapping"].fill_(phys_slot)
            buf["block_table"][0, : len(pages)].copy_(
                torch.tensor(pages, dtype=torch.int32, device=self.device)
            )
            buf["seq_lens"].fill_(new_len)
            buf["kda_cache_indices"].fill_(kda_slot)
            self.cuda_graph.replay_decode(1)
            self._req_seq_len[req_id] = new_len
            return buf["logits"]

        self.ctx.workspace.reset()
        self.ctx.batch_meta = BatchMeta(
            positions=torch.tensor([pos], dtype=torch.int32, device=self.device),
            slot_mapping=torch.tensor([phys_slot], dtype=torch.int32, device=self.device),
            block_table=torch.tensor([pages], dtype=torch.int32, device=self.device),
            seq_lens=torch.tensor([new_len], dtype=torch.int32, device=self.device),
            kda_cache_indices=torch.tensor([kda_slot], dtype=torch.int32, device=self.device),
            is_prefill=False,
        )
        logits = self.forward_decode(ids, self.weights, self.states, self.ctx)
        self._req_seq_len[req_id] = new_len
        return logits

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: list[int] | torch.Tensor,
        *,
        max_new_tokens: int = 16,
        temperature: float = 0.0,
        req_id: str = "req0",
    ) -> list[int]:
        if isinstance(prompt_ids, list):
            p_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=self.device)
        else:
            p_tensor = prompt_ids.to(self.device, dtype=torch.long)

        logits = self.prefill(p_tensor, req_id=req_id)
        next_tok = lightops.ops.sample_tokens(logits[-1:], temperature=temperature)
        generated = [int(next_tok.item())]

        for _ in range(max_new_tokens - 1):
            logits = self.decode_step(next_tok, req_id=req_id)
            next_tok = lightops.ops.sample_tokens(logits[-1:], temperature=temperature)
            generated.append(int(next_tok.item()))

        self.release_req(req_id)
        return generated
