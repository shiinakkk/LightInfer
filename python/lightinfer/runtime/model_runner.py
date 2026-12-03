from __future__ import annotations

import torch

from lightinfer.compiler.codegen import CompiledModelArtifact
from lightinfer.compiler.passes import compile_model_spec
from lightinfer.config import EngineConfig
from lightinfer.plugins.protocols import Speculator, get_speculator
from lightinfer.runtime.context import ExecContext
from lightinfer.runtime.cuda_graph import CudaGraphRunner
from lightinfer.specs.base import ModelSpec, build_model_spec


class ModelRunner:
    """Compiles a declarative ModelSpec to LightOps ISA and drives dual CUDA Graphs + Speculator."""

    def __init__(
        self,
        cfg: EngineConfig,
        *,
        device: torch.device | str = "cpu",
        spec: ModelSpec | None = None,
        workspace_bytes: int = 1024 * 1024,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.spec = spec or build_model_spec(cfg)
        self.artifact: CompiledModelArtifact = compile_model_spec(self.spec, cfg)
        if cfg.dump_generated_dir:
            self.artifact.dump(cfg.dump_generated_dir)
        self.cuda_graph = CudaGraphRunner(cfg.cuda_graph)
        self.speculator: Speculator | None = (
            get_speculator(cfg.spec.algorithm)(cfg.spec) if cfg.spec.enabled else None
        )
        self.ctx = ExecContext.create(self.device, workspace_bytes=workspace_bytes)
