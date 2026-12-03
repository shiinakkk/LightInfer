from __future__ import annotations

from typing import Any

import torch

from lightinfer.config import SpecConfig
from lightinfer.plugins.protocols import DraftPacket, StateManager, register_speculator


@register_speculator("mtp_eagle")
class MTP5Speculator:
    """Built-in 5-step MTP (6 draft tokens) + ReplaySSM-aware Speculator plugin."""

    name = "mtp_eagle"

    def __init__(self, cfg: SpecConfig) -> None:
        self.cfg = cfg

    @property
    def num_verify_tokens(self) -> int:
        return self.cfg.num_draft_tokens if self.cfg.enabled else 1

    def propose(self, batch: Any, runner: Any, ctx: Any) -> DraftPacket:
        raise NotImplementedError("Wire 5-step MTP draft loop in Milestone 3.1")

    def verify(self, batch: Any, draft: DraftPacket, runner: Any, ctx: Any) -> torch.Tensor:
        raise NotImplementedError("Wire target verify forward in Milestone 3.1")

    def accept_and_commit(
        self,
        batch: Any,
        draft: DraftPacket,
        target_logits: torch.Tensor,
        state_managers: list[StateManager],
        ctx: Any,
    ) -> torch.Tensor:
        raise NotImplementedError("Wire mtp_verify_accept + StateManager.commit_spec in Milestone 3.1")
