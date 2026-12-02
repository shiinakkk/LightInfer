from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

from lightinfer.memory.dsa_kv_pool import DSAKVPool
from lightinfer.memory.kda_state_pool import KDAStatePool


@dataclass
class _RadixNode:
    """Chunk-aligned prefix tree node holding linked DSA pages and a KDA state checkpoint."""

    chunk_key: tuple[int, ...]
    dsa_pages: list[int]
    kda_checkpoint_slot: int | None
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
    dsa_pages: list[int]
    kda_checkpoint_slot: int | None
    last_node: _RadixNode


class HybridRadixCache:
    """Chunk-aligned Hybrid Radix Tree for GLM-5.3-Flash (11x DSA + 34x KDA).

    Every tree edge corresponds to one KDA checkpoint chunk (length = chunk_size tokens,
    which is a multiple of DSA page_size). A prefix match is guaranteed to land on a node
    holding BOTH the complete DSA KV pages AND a valid 34-layer KDA state checkpoint,
    enabling exact zero-recompute resumption for 100k~738k AgentX conversations.
    """

    def __init__(
        self,
        dsa_pool: DSAKVPool,
        kda_pool: KDAStatePool,
        chunk_size: int = 4096,
    ) -> None:
        if chunk_size % dsa_pool.page_size != 0:
            raise ValueError(
                f"chunk_size ({chunk_size}) must be a multiple of page_size ({dsa_pool.page_size})"
            )
        self.dsa_pool = dsa_pool
        self.kda_pool = kda_pool
        self.chunk_size = chunk_size
        self.pages_per_chunk = chunk_size // dsa_pool.page_size
        self._tick = itertools.count(1)
        self.root = _RadixNode(chunk_key=(), dsa_pages=[], kda_checkpoint_slot=None)

    def match_prefix(self, token_ids: list[int] | tuple[int, ...]) -> PrefixMatchResult:
        now = next(self._tick)
        node = self.root
        matched_pages: list[int] = []
        matched_tokens = 0

        num_chunks = len(token_ids) // self.chunk_size
        for c in range(num_chunks):
            key = tuple(token_ids[c * self.chunk_size : (c + 1) * self.chunk_size])
            child = node.children.get(key)
            if child is None:
                break
            child.last_access_tick = now
            matched_pages.extend(child.dsa_pages)
            matched_tokens += self.chunk_size
            node = child

        return PrefixMatchResult(
            matched_tokens=matched_tokens,
            dsa_pages=matched_pages,
            kda_checkpoint_slot=node.kda_checkpoint_slot,
            last_node=node,
        )

    def insert_chunk(
        self,
        parent: _RadixNode,
        chunk_tokens: list[int] | tuple[int, ...],
        dsa_pages: list[int],
        kda_checkpoint_slot: int,
    ) -> _RadixNode:
        if len(chunk_tokens) != self.chunk_size:
            raise ValueError(f"Expected chunk of length {self.chunk_size}, got {len(chunk_tokens)}")
        if len(dsa_pages) != self.pages_per_chunk:
            raise ValueError(
                f"Expected {self.pages_per_chunk} DSA pages per chunk, got {len(dsa_pages)}"
            )

        key = tuple(chunk_tokens)
        now = next(self._tick)
        existing = parent.children.get(key)
        if existing is not None:
            existing.last_access_tick = now
            # Caller's duplicate pages/slot can be reclaimed immediately
            self.dsa_pool.free(dsa_pages)
            self.kda_pool.free_slot(kda_checkpoint_slot)
            return existing

        child = _RadixNode(
            chunk_key=key,
            dsa_pages=list(dsa_pages),
            kda_checkpoint_slot=kda_checkpoint_slot,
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
                raise RuntimeError("HybridRadixCache unlock underflow")
            cur.lock_ref -= 1
            cur = cur.parent

    def evict(self, min_dsa_pages: int = 0, min_kda_slots: int = 0) -> tuple[int, int]:
        """Atomically evict unlocked LRU leaf nodes until both resource targets are met."""
        freed_pages = 0
        freed_slots = 0

        heap: list[tuple[int, int, _RadixNode]] = []
        counter = itertools.count()

        def _collect_leaves(n: _RadixNode) -> None:
            if n is not self.root and n.is_leaf and n.lock_ref == 0:
                heapq.heappush(heap, (n.last_access_tick, next(counter), n))
            for ch in n.children.values():
                _collect_leaves(ch)

        _collect_leaves(self.root)

        while heap and (freed_pages < min_dsa_pages or freed_slots < min_kda_slots):
            _, _, leaf = heapq.heappop(heap)
            if leaf.lock_ref > 0 or not leaf.is_leaf or leaf.parent is None:
                continue
            parent = leaf.parent
            del parent.children[leaf.chunk_key]

            self.dsa_pool.free(leaf.dsa_pages)
            freed_pages += len(leaf.dsa_pages)
            if leaf.kda_checkpoint_slot is not None:
                self.kda_pool.free_slot(leaf.kda_checkpoint_slot)
                freed_slots += 1

            if parent is not self.root and parent.is_leaf and parent.lock_ref == 0:
                heapq.heappush(heap, (parent.last_access_tick, next(counter), parent))

        return freed_pages, freed_slots
