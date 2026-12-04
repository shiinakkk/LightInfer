from __future__ import annotations

import torch
import torch.distributed as dist
import lightops

from lightinfer.distributed.parallel_state import get_parallel_state


def tp_allreduce(tensor: torch.Tensor) -> torch.Tensor:
    """TP=4 / TP=8 AllReduce routed strictly through LightOps."""
    state = get_parallel_state()
    if state.tp_size <= 1 or not dist.is_initialized():
        return tensor
    return lightops.ops.tp_allreduce(tensor, group=state.tp_group)
