from __future__ import annotations

from collections import deque
from typing import Any

import torch

from lightinfer.plugins.protocols import register_state_manager


@register_state_manager("kda_state")
class KDAStateManager:
    """Built-in StateManager for 34-layer KDA Recurrent + Conv1d + ReplaySSM Ring Buffer."""

    name = "kda_state"

    def __init__(
        self,
        num_kda_layers: int,
        num_slots: int,
        num_heads_per_rank: int = 16,
        head_dim: int = 128,
        short_conv_k: int = 4,
        max_reqs: int = 32,
        replay_ring_capacity: int = 6,
        state_dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
        allocate_tensors: bool = False,
    ) -> None:
        self.num_kda_layers = num_kda_layers
        self.num_slots = num_slots
        self.num_heads_per_rank = num_heads_per_rank
        self.head_dim = head_dim
        self.short_conv_k = short_conv_k
        self.max_reqs = max_reqs
        self.replay_ring_capacity = replay_ring_capacity
        self.device = torch.device(device)

        self._free_slots: deque[int] = deque(range(num_slots))
        self.ssm_buffer: torch.Tensor | None = None
        self.conv_buffer: torch.Tensor | None = None
        self.replay_ring: torch.Tensor | None = None

        if allocate_tensors and num_slots > 0:
            self.ssm_buffer = torch.zeros(
                (num_kda_layers, num_slots, num_heads_per_rank, head_dim, head_dim),
                dtype=state_dtype,
                device=self.device,
            )
            self.conv_buffer = torch.zeros(
                (num_kda_layers, num_slots, num_heads_per_rank * head_dim, short_conv_k),
                dtype=state_dtype,
                device=self.device,
            )
            self.replay_ring = torch.zeros(
                (num_kda_layers, max_reqs, replay_ring_capacity, num_heads_per_rank, head_dim),
                dtype=state_dtype,
                device=self.device,
            )

    @property
    def num_free(self) -> int:
        return len(self._free_slots)

    @property
    def num_used(self) -> int:
        return self.num_slots - len(self._free_slots)

    def alloc(self, req_id: str, num_units: int = 1) -> list[int]:
        if num_units > len(self._free_slots):
            raise RuntimeError(
                f"KDAStateManager OOM: requested {num_units} slots, {len(self._free_slots)} free"
            )
        return [self._free_slots.popleft() for _ in range(num_units)]

    def free(self, handles: list[int] | tuple[int, ...]) -> None:
        self._free_slots.extend(handles)

    def checkpoint(self, req_id: str, token_pos: int) -> list[int]:
        return self.alloc(req_id, 1)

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
