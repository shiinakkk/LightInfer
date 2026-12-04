from __future__ import annotations

from collections import deque
from typing import Any

import torch

from lightinfer.plugins.protocols import register_state_manager


@register_state_manager("dsa_kv")
class DSAKVStateManager:
    """Built-in StateManager for 11-layer DSA Paged MLA Latent KV + Indexer Key Cache."""

    name = "dsa_kv"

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
