from __future__ import annotations

import torch
import torch.nn as nn


class DSAAttention(nn.Module):
    """DeepSeek Sparse Attention / KPool-DSA + MLA (11/45 layers) backed by LightOps."""

    def __init__(
        self,
        layer_idx: int,
        hidden_size: int,
        num_heads: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        index_head_dim: int,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.index_head_dim = index_head_dim

    def forward(self, hidden_states: torch.Tensor, batch_meta: object) -> torch.Tensor:
        raise NotImplementedError("Wire to lightops.ops.dsa_* in Milestone 1.2")
