from __future__ import annotations

import torch
import torch.nn as nn


class MTPDraftHead(nn.Module):
    """1-layer native MTP (NEXTN) draft predictor for 5-step speculative decoding."""

    def __init__(self, hidden_size: int, vocab_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size

    def forward(
        self,
        hidden_states: torch.Tensor,
        token_embeds: torch.Tensor,
        batch_meta: object,
    ) -> torch.Tensor:
        raise NotImplementedError("Wire MTP draft layer in Milestone 3.1")
