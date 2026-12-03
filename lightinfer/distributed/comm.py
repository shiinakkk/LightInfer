from __future__ import annotations

import torch
import torch.distributed as dist

from lightinfer.distributed.parallel_state import get_parallel_state


def tp_allreduce(tensor: torch.Tensor) -> torch.Tensor:
    """TP=4 / TP=8 AllReduce bridge.

    Routes to LightOps low-latency SM100 NVLink SymmMem AllReduce once registered,
    falling back to torch.distributed.all_reduce for baseline bring-up.
    """
    state = get_parallel_state()
    if state.tp_size <= 1 or not dist.is_initialized():
        return tensor
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=state.tp_group)
    return tensor
