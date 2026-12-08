"""Speculative decoding protocol, registry, and built-in MTP5 speculator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import torch

from lightinfer.config import SpecConfig
from lightinfer.memory.state import StateManager


@dataclass
class DraftPacket:
    """Candidate draft tokens + optional verification mask passed between propose() and verify()."""

    draft_token_ids: torch.Tensor
    verify_mask: torch.Tensor | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Speculator(Protocol):
    """Protocol for speculative decoding & verification (MTP 5-step, Block Verification, EAGLE)."""

    name: str

    @property
    def num_verify_tokens(self) -> int: ...
    def propose(self, batch: Any, runner: Any, ctx: Any) -> DraftPacket: ...
    def verify(self, batch: Any, draft: DraftPacket, runner: Any, ctx: Any) -> torch.Tensor: ...
    def accept_and_commit(
        self,
        batch: Any,
        draft: DraftPacket,
        target_logits: torch.Tensor,
        state_managers: list[StateManager],
        ctx: Any,
    ) -> torch.Tensor: ...


_SPECULATORS: dict[str, type[Any]] = {}


def register_speculator(name: str) -> Callable[[type[Any]], type[Any]]:
    def dec(cls: type[Any]) -> type[Any]:
        _SPECULATORS[name] = cls
        return cls

    return dec


def get_speculator(name: str) -> type[Any]:
    return _SPECULATORS[name]


@register_speculator("mtp_eagle")
class MTP5Speculator:
    """Built-in 5-step MTP (6 draft tokens) + ReplaySSM-aware Speculator."""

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
