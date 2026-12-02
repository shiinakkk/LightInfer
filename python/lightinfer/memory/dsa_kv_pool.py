from __future__ import annotations

from collections import deque

import torch


class DSAKVPool:
    """Paged FP8 E4M3 MLA Latent KV + Indexer Key Cache pool for the 11 DSA layers."""

    def __init__(
        self,
        num_dsa_layers: int,
        num_pages: int,
        page_size: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        index_head_dim: int,
        kv_dtype: torch.dtype = torch.float8_e4m3fn,
        device: torch.device | str = "cpu",
        allocate_tensors: bool = True,
    ) -> None:
        self.num_dsa_layers = num_dsa_layers
        self.num_pages = num_pages
        self.page_size = page_size
        self.kv_dim = kv_lora_rank + qk_rope_head_dim
        self.index_head_dim = index_head_dim
        self.kv_dtype = kv_dtype
        self.device = torch.device(device)

        self._free_pages: deque[int] = deque(range(num_pages))
        self.kv_buffer: torch.Tensor | None = None
        self.indexer_buffer: torch.Tensor | None = None

        if allocate_tensors and num_pages > 0:
            self.kv_buffer = torch.empty(
                (num_dsa_layers, num_pages, page_size, self.kv_dim),
                dtype=kv_dtype,
                device=self.device,
            )
            self.indexer_buffer = torch.empty(
                (num_dsa_layers, num_pages, page_size, index_head_dim),
                dtype=kv_dtype,
                device=self.device,
            )

    @property
    def num_free_pages(self) -> int:
        return len(self._free_pages)

    @property
    def num_used_pages(self) -> int:
        return self.num_pages - len(self._free_pages)

    def alloc(self, count: int) -> list[int]:
        if count > len(self._free_pages):
            raise RuntimeError(
                f"DSAKVPool OOM: requested {count} pages, only {len(self._free_pages)} free"
            )
        return [self._free_pages.popleft() for _ in range(count)]

    def free(self, page_ids: list[int] | tuple[int, ...]) -> None:
        self._free_pages.extend(page_ids)
