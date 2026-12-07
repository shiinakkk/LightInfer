"""Built-in StateManager plugin for standard Paged KV Cache (GQA / MHA models)."""

from __future__ import annotations

from typing import Any

import torch


class StandardKVStateManager:
    """Manages standard paged K/V caches [num_layers, num_pages, page_size, num_kv_heads, head_dim]."""

    name: str = "kv_cache"
    supports_prefix_cache: bool = True
    supports_spec_rollback: bool = True

    def __init__(
        self,
        num_layers: int,
        num_pages: int,
        page_size: int = 64,
        num_kv_heads_per_rank: int = 8,
        head_dim: int = 64,
        kv_dtype: torch.dtype = torch.bfloat16,
        layer_indices: tuple[int, ...] | None = None,
        device: torch.device | str = "cpu",
        allocate_tensors: bool = False,
    ) -> None:
        self.num_layers = num_layers
        self.num_pages = num_pages
        self.page_size = page_size
        self.num_kv_heads_per_rank = num_kv_heads_per_rank
        self.head_dim = head_dim
        self.kv_dtype = kv_dtype
        self.layer_indices = layer_indices or tuple(range(num_layers))
        self.layer_to_slot = {layer: idx for idx, layer in enumerate(self.layer_indices)}
        self.device = torch.device(device)
        self._free_pages: list[int] = list(range(num_pages - 1, -1, -1))
        self._checkpoints: dict[int, tuple[str, int]] = {}
        self._next_ckpt_id = 1

        self.k_buffer: torch.Tensor | None = None
        self.v_buffer: torch.Tensor | None = None
        if allocate_tensors:
            shape = (num_layers, num_pages, page_size, num_kv_heads_per_rank, head_dim)
            self.k_buffer = torch.zeros(shape, dtype=kv_dtype, device=self.device)
            self.v_buffer = torch.zeros(shape, dtype=kv_dtype, device=self.device)

    @property
    def num_free(self) -> int:
        return len(self._free_pages)

    @property
    def num_used(self) -> int:
        return self.num_pages - len(self._free_pages)

    def alloc(self, req_id: str, count: int) -> list[int]:
        del req_id
        if count > len(self._free_pages):
            raise RuntimeError(
                f"StandardKVStateManager OOM: requested {count} pages, only {len(self._free_pages)} free"
            )
        return [self._free_pages.pop() for _ in range(count)]

    def free(self, handles: list[int]) -> None:
        self._free_pages.extend(handles)

    def checkpoint(self, req_id: str, token_pos: int) -> int:
        cid = self._next_ckpt_id
        self._next_ckpt_id += 1
        self._checkpoints[cid] = (req_id, token_pos)
        return cid

    def restore(self, req_id: str, checkpoint_id: int) -> None:
        del req_id
        if checkpoint_id not in self._checkpoints:
            raise KeyError(f"Unknown KV checkpoint id {checkpoint_id}")

    def snapshot_for_spec(self, batch: Any) -> None:
        del batch

    def commit_spec(self, batch: Any, accept_lens: Any) -> None:
        del batch, accept_lens

    def evict_to_tier(self, handles: list[int], ctx: Any) -> None:
        del handles, ctx

    def prefetch_from_tier(self, handles: list[int], ctx: Any) -> None:
        del handles, ctx
