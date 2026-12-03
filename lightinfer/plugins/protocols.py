"""Five orthogonal microkernel extension protocols for LightInfer.

Advanced researchers implement standalone `.py` plugins (loaded via `--plugins`) to add
HiSparse, ReplaySSM, Block Verification (BV), MTP/EAGLE, Two-Batch Overlap, or custom
eviction/scheduling policies without modifying LightInfer core code.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import torch


@dataclass
class DraftPacket:
    """Candidate draft tokens + custom verification mask passed between propose() and verify()."""

    draft_token_ids: torch.Tensor
    verify_mask: torch.Tensor | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class StateManager(Protocol):
    """Protocol for any stateful memory pool (DSA KV, KDA/ReplaySSM, HiSparse, HiCache, Engram)."""

    name: str

    def alloc(self, req_id: str, num_units: int) -> list[int]: ...
    def free(self, handles: list[int] | tuple[int, ...]) -> None: ...
    def checkpoint(self, req_id: str, token_pos: int) -> list[int]: ...
    def restore(self, req_id: str, handles: list[int]) -> None: ...
    def snapshot_for_spec(self, batch: Any) -> None: ...
    def commit_spec(self, batch: Any, accept_lens: torch.Tensor) -> None: ...
    def evict_to_tier(self, handles: list[int], ctx: Any) -> None: ...
    def prefetch_from_tier(self, handles: list[int], ctx: Any) -> None: ...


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


@runtime_checkable
class IRPass(Protocol):
    """White-box compiler IR transform plugin (e.g., HiSparse prefetch, MTP hidden tap, TBO)."""

    name: str
    stage: Literal["pre_lower", "post_lower", "post_fuse"]

    def run(self, graph: Any, cfg: Any) -> Any: ...


@runtime_checkable
class SchedulingPolicy(Protocol):
    """Pluggable scheduling & eviction policy separated from scheduler queue mechanics."""

    name: str

    def should_run_prefill(
        self,
        has_prefill: bool,
        has_decode: bool,
        steps_since_prefill: int,
        prefill_decode_interval: int,
    ) -> bool: ...


_STATE_MANAGERS: dict[str, type[Any]] = {}
_SPECULATORS: dict[str, type[Any]] = {}
_IR_PASSES: dict[str, IRPass] = {}
_SCHEDULING_POLICIES: dict[str, type[Any]] = {}


def register_state_manager(name: str) -> Callable[[type[Any]], type[Any]]:
    def dec(cls: type[Any]) -> type[Any]:
        _STATE_MANAGERS[name] = cls
        return cls

    return dec


def register_speculator(name: str) -> Callable[[type[Any]], type[Any]]:
    def dec(cls: type[Any]) -> type[Any]:
        _SPECULATORS[name] = cls
        return cls

    return dec


def register_ir_pass(ir_pass: IRPass) -> IRPass:
    _IR_PASSES[ir_pass.name] = ir_pass
    return ir_pass


def register_scheduling_policy(name: str) -> Callable[[type[Any]], type[Any]]:
    def dec(cls: type[Any]) -> type[Any]:
        _SCHEDULING_POLICIES[name] = cls
        return cls

    return dec


def get_state_manager(name: str) -> type[Any]:
    return _STATE_MANAGERS[name]


def get_speculator(name: str) -> type[Any]:
    return _SPECULATORS[name]


def get_ir_passes(stage: str | None = None) -> list[IRPass]:
    if stage is None:
        return list(_IR_PASSES.values())
    return [p for p in _IR_PASSES.values() if p.stage == stage]


def get_scheduling_policy(name: str) -> type[Any]:
    return _SCHEDULING_POLICIES[name]
