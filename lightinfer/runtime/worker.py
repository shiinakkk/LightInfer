from __future__ import annotations

import torch

from lightcompiler.specs.base import ModelSpec
from lightinfer.config import EngineConfig
from lightinfer.distributed.parallel_state import init_parallel_state
from lightinfer.runtime.model_runner import ModelRunner


class TPWorker:
    """Single-GPU TP rank worker driving compiled ModelRunner and managed ExecContext."""

    def __init__(
        self,
        cfg: EngineConfig,
        *,
        device: torch.device | str = "cpu",
        spec: ModelSpec | None = None,
        workspace_bytes: int = 32 * 1024 * 1024,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.parallel_state = init_parallel_state(
            tp_size=cfg.parallel.tp_size,
            dp_size=cfg.parallel.dp_size,
        )
        self.runner = ModelRunner(
            cfg,
            device=self.device,
            spec=spec,
            workspace_bytes=workspace_bytes,
            tp_group=self.parallel_state.tp_group,
            tp_rank=self.parallel_state.tp_rank,
            tp_size=self.parallel_state.tp_size,
        )
