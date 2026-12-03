from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

from lightinfer.plugins.protocols import StateManager


@dataclass
class _RadixNode:
    """Chunk-aligned prefix tree node holding handles across ANY registered StateManagers."""

    chunk_key: tuple[int, ...]
    state_handles: dict[str, list[int]]  # state_manager.name -> list[handle_id]
    parent: _RadixNode | None = None
    children: dict[tuple[int, ...], _RadixNode] = field(default_factory=dict)
    lock_ref: int = 0
    last_access_tick: int = 0

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0


@dataclass(frozen=True)
class PrefixMatchResult:
    matched_tokens: int
    accumulated_handles: dict[str, list[int]]  # e.g. all matched DSA pages
    terminal_handles: dict[str, list[int]]     # e.g. latest KDA checkpoint slot
    last_node: _RadixNode


class RadixCache:
    """Generic Chunk-Aligned Radix Cache coordinating arbitrary StateManager plugins.

    Works identically for DSA+KDA (GLM-5.3-Flash), standard KV-only models, or custom
    plugin StateManagers (e.g., HiSparse tiered blocks / Engram checkpoints) with atomic
    reference-counted pinning and coordinated LRU eviction.
    """

    def __init__(
        self,
        state_managers: dict[str, StateManager],
        chunk_size: int = 4096,
    ) -> None:
        self.state_managers = state_managers
        self.chunk_size = chunk_size
        self._tick = itertools.count(1)
        self.root = _RadixNode(chunk_key=(), state_handles={})

    def match_prefix(self, token_ids: list[int] | tuple[int, ...]) -> PrefixMatchResult:
        now = next(self._tick)
        node = self.root
        acc: dict[str, list[int]] = {name: [] for name in self.state_managers}
        matched_tokens = 0

        num_chunks = len(token_ids) // self.chunk_size
        for c in range(num_chunks):
            key = tuple(token_ids[c * self.chunk_size : (c + 1) * self.chunk_size])
            child = node.children.get(key)
            if child is None:
                break
            child.last_access_tick = now
            for name, handles in child.state_handles.items():
                acc.setdefault(name, []).extend(handles)
            matched_tokens += self.chunk_size
            node = child

        return PrefixMatchResult(
            matched_tokens=matched_tokens,
            accumulated_handles=acc,
            terminal_handles={k: list(v) for k, v in node.state_handles.items()},
            last_node=node,
        )

    def insert_chunk(
        self,
        parent: _RadixNode,
        chunk_tokens: list[int] | tuple[int, ...],
        state_handles: dict[str, list[int]],
    ) -> _RadixNode:
        if len(chunk_tokens) != self.chunk_size:
            raise ValueError(f"Expected chunk of length {self.chunk_size}, got {len(chunk_tokens)}")
        key = tuple(chunk_tokens)
        now = next(self._tick)
        existing = parent.children.get(key)
        if existing is not None:
            existing.last_access_tick = now
            for name, handles in state_handles.items():
                if name in self.state_managers:
                    self.state_managers[name].free(handles)
            return existing

        child = _RadixNode(
            chunk_key=key,
            state_handles={k: list(v) for k, v in state_handles.items()},
            parent=parent,
            last_access_tick=now,
        )
        parent.children[key] = child
        return child

    def lock(self, node: _RadixNode) -> None:
        cur: _RadixNode | None = node
        while cur is not None and cur is not self.root:
            cur.lock_ref += 1
            cur = cur.parent

    def unlock(self, node: _RadixNode) -> None:
        cur: _RadixNode | None = node
        while cur is not None and cur is not self.root:
            if cur.lock_ref <= 0:
                raise RuntimeError("RadixCache unlock underflow")
            cur.lock_ref -= 1
            cur = cur.parent

    def evict(self, min_units: dict[str, int]) -> dict[str, int]:
        """Atomically evict unlocked LRU leaf nodes across all coordinated StateManagers."""
        freed: dict[str, int] = {name: 0 for name in self.state_managers}
        heap: list[tuple[int, int, _RadixNode]] = []
        counter = itertools.count()

        def _collect(n: _RadixNode) -> None:
            if n is not self.root and n.is_leaf and n.lock_ref == 0:
                heapq.heappush(heap, (n.last_access_tick, next(counter), n))
            for ch in n.children.values():
                _collect(ch)

        _collect(self.root)

        def _done() -> bool:
            return all(freed.get(k, 0) >= v for k, v in min_units.items())

        while heap and not _done():
            _, _, leaf = heapq.heappop(heap)
            if leaf.lock_ref > 0 or not leaf.is_leaf or leaf.parent is None:
                continue
            parent = leaf.parent
            del parent.children[leaf.chunk_key]

            for name, handles in leaf.state_handles.items():
                if name in self.state_managers:
                    self.state_managers[name].free(handles)
                    freed[name] = freed.get(name, 0) + len(handles)

            if parent is not self.root and parent.is_leaf and parent.lock_ref == 0:
                heapq.heappush(heap, (parent.last_access_tick, next(counter), parent))

        return freed
