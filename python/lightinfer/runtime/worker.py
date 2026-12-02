from __future__ import annotations

import torch

from lightinfer.config import EngineConfig
from lightinfer.distributed.parallel_state import init_parallel_state
from lightinfer.runtime.model_runner import ModelRunner


class TPWorker:
    """Single-GPU TP rank worker driving ModelRunner and memory pools."""

    def __init__(self, cfg: EngineConfig, device: torch.device | str = "cpu") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.parallel_state = init_parallel_state(
            tp_size=cfg.parallel.tp_size,
            dp_size=cfg.parallel.dp_size,
        )
        self.runner = ModelRunner(cfg, device=self.device)
