from __future__ import annotations

import torch
import torch.nn as nn


class FP8BlockLinear(nn.Module):
    """128x128 block-wise FP8 linear layer backed by LightOps (DeepGEMM SM100)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        block_size: tuple[int, int] = (128, 128),
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = block_size

    def forward(self, x_fp8: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Wire to lightops.ops.fp8_block_gemm in Milestone 1.2")
