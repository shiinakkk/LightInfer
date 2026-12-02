from __future__ import annotations

import torch

from lightinfer.config import EngineConfig
from lightinfer.model.registry import build_model
from lightinfer.runtime.cuda_graph import CudaGraphRunner
from lightinfer.runtime.request import BatchMeta
from lightinfer.runtime.spec_decode import MTPSpecRunner


class ModelRunner:
    """Owns the model, static LightOps Workspace, CUDA Graph runner, and MTP runner."""

    def __init__(self, cfg: EngineConfig, device: torch.device | str = "cpu") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.model = build_model(cfg)
        self.cuda_graph = CudaGraphRunner(cfg.cuda_graph)
        self.spec_runner = MTPSpecRunner(cfg.spec)

    def execute_step(self, meta: BatchMeta) -> torch.Tensor:
        return self.model(meta.input_ids, meta)
