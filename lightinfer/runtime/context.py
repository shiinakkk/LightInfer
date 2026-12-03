from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from lightops.common.workspace import Workspace


@dataclass
class ExecContext:
    """Managed GPU execution context passed to compiled forward_* and plugins.

    Provides named CUDA streams (compute/comm/dma), static Workspace, explicit graph-break
    annotations for Breakable Prefill Graphs, and optional golden-diff probe recording.
    """

    device: torch.device
    workspace: Workspace
    compute_stream: Any = None
    comm_stream: Any = None
    dma_stream: Any = None
    graph_breaks: list[str] = field(default_factory=list)
    probes: dict[str, tuple[float, float]] = field(default_factory=dict)

    @classmethod
    def create(cls, device: torch.device | str, workspace_bytes: int) -> ExecContext:
        dev = torch.device(device)
        ws = Workspace.allocate(workspace_bytes, device=dev)
        if dev.type == "cuda" and torch.cuda.is_available():
            return cls(
                device=dev,
                workspace=ws,
                compute_stream=torch.cuda.current_stream(dev),
                comm_stream=torch.cuda.Stream(device=dev),
                dma_stream=torch.cuda.Stream(device=dev),
            )
        return cls(device=dev, workspace=ws)

    def graph_break(self, reason: str) -> None:
        self.graph_breaks.append(reason)

    def record_probe(self, name: str, tensor: torch.Tensor) -> None:
        t = tensor.detach().float()
        self.probes[name] = (float(t.mean().item()), float(t.std().item()))
