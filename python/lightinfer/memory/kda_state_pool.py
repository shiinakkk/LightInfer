from __future__ import annotations

from collections import deque

import torch


class KDAStatePool:
    """Fixed-slot recurrent state pool for the 34 KDA layers.

    Holds three logical roles under unified slot management:
    1. Active request working state slots
    2. Chunk-boundary prefix cache checkpoint slots (linked by HybridRadixCache)
    3. ReplaySSM short ring buffers for zero-cost MTP 5-step speculative rollback
    """

    def __init__(
        self,
        num_kda_layers: int,
        num_slots: int,
        num_heads_per_rank: int,
        head_dim: int,
        max_reqs: int = 32,
        replay_ring_capacity: int = 6,
        state_dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
        allocate_tensors: bool = True,
    ) -> None:
        self.num_kda_layers = num_kda_layers
        self.num_slots = num_slots
        self.num_heads_per_rank = num_heads_per_rank
        self.head_dim = head_dim
        self.max_reqs = max_reqs
        self.replay_ring_capacity = replay_ring_capacity
        self.state_dtype = state_dtype
        self.device = torch.device(device)

        self._free_slots: deque[int] = deque(range(num_slots))
        self.state_buffer: torch.Tensor | None = None
        self.replay_ring_buffer: torch.Tensor | None = None

        if allocate_tensors and num_slots > 0:
            self.state_buffer = torch.zeros(
                (num_kda_layers, num_slots, num_heads_per_rank, head_dim, head_dim),
                dtype=state_dtype,
                device=self.device,
            )
            self.replay_ring_buffer = torch.zeros(
                (num_kda_layers, max_reqs, replay_ring_capacity, num_heads_per_rank, head_dim),
                dtype=state_dtype,
                device=self.device,
            )

    @property
    def num_free_slots(self) -> int:
        return len(self._free_slots)

    @property
    def num_used_slots(self) -> int:
        return self.num_slots - len(self._free_slots)

    def alloc_slot(self) -> int:
        if not self._free_slots:
            raise RuntimeError("KDAStatePool OOM: no free state slots")
        return self._free_slots.popleft()

    def free_slot(self, slot_id: int) -> None:
        self._free_slots.append(slot_id)

    def copy_state(self, src_slot: int, dst_slot: int) -> None:
        if self.state_buffer is not None:
            self.state_buffer[:, dst_slot].copy_(self.state_buffer[:, src_slot])

    def zero_state(self, slot_id: int) -> None:
        if self.state_buffer is not None:
            self.state_buffer[:, slot_id].zero_()
