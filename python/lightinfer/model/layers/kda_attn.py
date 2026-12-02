from __future__ import annotations

import torch
import torch.nn as nn


class KDAAttention(nn.Module):
    """Kimi Delta Attention (34/45 layers) routing to LightOps KDA / ReplaySSM kernels."""

    def __init__(self, layer_idx: int, hidden_size: int, num_heads: int, head_dim: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim

    def forward(self, hidden_states: torch.Tensor, batch_meta: object) -> torch.Tensor:
        raise NotImplementedError("Wire to lightops.ops.kda_* in Milestone 1.2")
