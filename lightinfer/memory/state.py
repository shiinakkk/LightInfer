"""StateManager protocol and registry for model memory pools (DSA KV, KDA, Standard KV, custom)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

import torch


@runtime_checkable
class StateManager(Protocol):
    """Protocol for any stateful memory pool (DSA KV, KDA/ReplaySSM, Standard KV, HiCache, Engram)."""

    name: str

    def alloc(self, req_id: str, num_units: int) -> list[int]: ...
    def free(self, handles: list[int] | tuple[int, ...]) -> None: ...
    def checkpoint(self, req_id: str, token_pos: int) -> list[int]: ...
    def restore(self, req_id: str, handles: list[int]) -> None: ...
    def snapshot_for_spec(self, batch: Any) -> None: ...
    def commit_spec(self, batch: Any, accept_lens: torch.Tensor) -> None: ...
    def evict_to_tier(self, handles: list[int], ctx: Any) -> None: ...
    def prefetch_from_tier(self, handles: list[int], ctx: Any) -> None: ...
    def prepare_step(self, batch: Any, ctx: Any) -> None: ...
    def bind(
        self,
        op: str,
        ctx: Any,
        *,
        layer: int | None = None,
        phase: str = "decode",
        **kwargs: Any,
    ) -> Any: ...


_STATE_MANAGERS: dict[str, type[Any]] = {}


def register_state_manager(name: str) -> Callable[[type[Any]], type[Any]]:
    def dec(cls: type[Any]) -> type[Any]:
        _STATE_MANAGERS[name] = cls
        return cls

    return dec


def get_state_manager(name: str) -> type[Any]:
    return _STATE_MANAGERS[name]
