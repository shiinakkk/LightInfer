from __future__ import annotations

from collections import deque
from typing import Any

import torch

from lightinfer.memory.state import register_state_manager


@register_state_manager("dsa_kv")
class DSAKVStateManager:
    """Built-in StateManager for 11-layer DSA Paged MLA Latent KV + Indexer Key Cache."""

    name = "dsa_kv"
    is_paged: bool = True

    def __init__(
        self,
        num_dsa_layers: int,
        num_pages: int,
        page_size: int = 64,
        kv_lora_rank: int = 512,
        qk_rope_head_dim: int = 0,
        index_head_dim: int = 128,
        kv_dtype: torch.dtype = torch.bfloat16,
        indexer_dtype: torch.dtype = torch.bfloat16,
        layer_indices: tuple[int, ...] | None = None,
        device: torch.device | str = "cpu",
        allocate_tensors: bool = False,
    ) -> None:
        self.num_dsa_layers = num_dsa_layers
        self.num_pages = num_pages
        self.page_size = page_size
        self.kv_dim = kv_lora_rank + qk_rope_head_dim
        self.index_head_dim = index_head_dim
        self.kv_dtype = kv_dtype
        self.indexer_dtype = indexer_dtype
        self.device = torch.device(device)
        if layer_indices is None:
            layer_indices = tuple(range(num_dsa_layers))
        self.layer_indices = tuple(layer_indices)
        self.layer_to_slot: dict[int, int] = {l: i for i, l in enumerate(self.layer_indices)}

        self._free_pages: deque[int] = deque(range(num_pages))
        self._req_handles: dict[str, list[int]] = {}
        self.kv_buffer: torch.Tensor | None = None
        self.indexer_buffer: torch.Tensor | None = None

        if allocate_tensors and num_pages > 0 and num_dsa_layers > 0:
            self.kv_buffer = torch.zeros(
                (num_dsa_layers, num_pages, page_size, self.kv_dim),
                dtype=kv_dtype,
                device=self.device,
            )
            self.indexer_buffer = torch.zeros(
                (num_dsa_layers, num_pages, page_size, index_head_dim),
                dtype=indexer_dtype,
                device=self.device,
            )

    @property
    def num_free(self) -> int:
        return len(self._free_pages)

    @property
    def num_used(self) -> int:
        return self.num_pages - len(self._free_pages)

    def alloc(self, req_id: str, num_units: int) -> list[int]:
        if num_units > len(self._free_pages):
            raise RuntimeError(
                f"DSAKVStateManager OOM: requested {num_units} pages, {len(self._free_pages)} free"
            )
        return [self._free_pages.popleft() for _ in range(num_units)]

    def free(self, handles: list[int] | tuple[int, ...]) -> None:
        self._free_pages.extend(handles)

    def ensure_req(self, req_id: str, total_tokens: int) -> list[int]:
        pages = self._req_handles.setdefault(req_id, [])
        need_pages = (total_tokens + self.page_size - 1) // self.page_size
        if need_pages > len(pages):
            pages.extend(self.alloc(req_id, need_pages - len(pages)))
        return pages

    def release_req(self, req_id: str) -> None:
        pages = self._req_handles.pop(req_id, None)
        if pages:
            self.free(pages)

    def capture_dummy_handle(self) -> int:
        return max(0, self.num_pages - 1)

    def checkpoint(self, req_id: str, token_pos: int) -> list[int]:
        return []

    def restore(self, req_id: str, handles: list[int]) -> None:
        return None

    def snapshot_for_spec(self, batch: Any) -> None:
        return None

    def commit_spec(self, batch: Any, accept_lens: torch.Tensor) -> None:
        return None

    def evict_to_tier(self, handles: list[int], ctx: Any) -> None:
        return None

    def prefetch_from_tier(self, handles: list[int], ctx: Any) -> None:
        return None

    def prepare_step(self, batch: Any, ctx: Any) -> None:
        del batch, ctx
        return None

    def bind(
        self,
        op: str,
        ctx: Any,
        *,
        layer: int | None = None,
        phase: str = "decode",
        t_len: int | None = None,
        **kwargs: Any,
    ) -> Any:
        """Bind layer-local (or custom) DSA paged KV / indexer views + per-step tables for `op`."""
        del kwargs
        meta = getattr(ctx, "batch_meta", None)
        slot = int(self.layer_to_slot[layer]) if layer is not None else 0
        if op == "indexer_rope_write_paged_kv":
            return self.indexer_buffer[slot], meta.slot_mapping, self.kv_buffer[slot]
        if op == "dsa_indexer_topk":
            if phase in ("prefill", "verify"):
                n_tok = int(t_len) if t_len is not None else int(meta.positions.shape[0])
                if phase == "verify" and meta.block_table.shape[0] == n_tok and meta.seq_lens.shape[0] == n_tok:
                    bt, sl = meta.block_table, meta.seq_lens
                else:
                    if meta.block_table.shape[0] == n_tok:
                        bt = meta.block_table
                    elif meta.block_table.shape[0] == 1:
                        bt = meta.block_table[:1].expand(n_tok, -1).contiguous()
                    else:
                        s_len = max(1, n_tok // meta.block_table.shape[0])
                        bt = meta.block_table.repeat_interleave(s_len, dim=0).contiguous()
                    sl = (meta.positions + 1).to(torch.int32).contiguous()
            else:
                bt, sl = meta.block_table, meta.seq_lens
            return self.indexer_buffer[slot], bt, sl
        if op in ("dsa_sparse_mla_prefill", "dsa_sparse_mla_decode"):
            return self.kv_buffer[slot]
        return self.kv_buffer[slot] if (layer is not None and self.kv_buffer is not None) else self
