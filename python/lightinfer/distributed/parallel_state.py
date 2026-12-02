from __future__ import annotations

from dataclasses import dataclass

import torch.distributed as dist


@dataclass
class ParallelState:
    tp_rank: int = 0
    tp_size: int = 1
    dp_rank: int = 0
    dp_size: int = 1
    tp_group: dist.ProcessGroup | None = None


_STATE = ParallelState()


def init_parallel_state(tp_size: int = 1, dp_size: int = 1) -> ParallelState:
    global _STATE
    if not dist.is_initialized() or (tp_size == 1 and dp_size == 1):
        _STATE = ParallelState(tp_rank=0, tp_size=tp_size, dp_rank=0, dp_size=dp_size)
        return _STATE

    world_rank = dist.get_rank()
    world_size = dist.get_world_size()
    if world_size != tp_size * dp_size:
        raise ValueError(f"world_size ({world_size}) != tp_size ({tp_size}) * dp_size ({dp_size})")

    dp_rank = world_rank // tp_size
    tp_rank = world_rank % tp_size
    tp_group = None
    for d in range(dp_size):
        ranks = list(range(d * tp_size, (d + 1) * tp_size))
        group = dist.new_group(ranks=ranks)
        if d == dp_rank:
            tp_group = group

    _STATE = ParallelState(
        tp_rank=tp_rank,
        tp_size=tp_size,
        dp_rank=dp_rank,
        dp_size=dp_size,
        tp_group=tp_group,
    )
    return _STATE


def get_parallel_state() -> ParallelState:
    return _STATE
