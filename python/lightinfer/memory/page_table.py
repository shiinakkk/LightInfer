from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RequestPageTable:
    """Tracks per-request 11-layer DSA page indices and 34-layer KDA state slot."""

    req_id: str
    dsa_pages: list[int] = field(default_factory=list)
    kda_working_slot: int | None = None
    kda_backup_slot: int | None = None  # secondary slot for --mamba-max-states-per-path 2
    num_cached_tokens: int = 0
    num_computed_tokens: int = 0
