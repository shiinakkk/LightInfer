"""Serving session protocol & request/event types for LightInfer HTTP Server.

Follows the minimal generation session contract:
    SubmitRequest -> AcceptedEvent | RejectedEvent -> DeltaEvent* -> EndEvent
    CancelRequest (idempotent, takes effect at the next safe step boundary)
    AdminCommand  (executes atomically at a step-boundary safepoint across all TP ranks)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    max_new_tokens: int = 256
    stop_token_ids: tuple[int, ...] = ()
    stop_strings: tuple[str, ...] = ()
    ignore_eos: bool = False


@dataclass(frozen=True)
class SubmitRequest:
    req_id: str
    prompt_token_ids: list[int]
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    attempt: int = 0


@dataclass(frozen=True)
class CancelRequest:
    req_id: str
    reason: str = "client_disconnected"


@dataclass(frozen=True)
class AcceptedEvent:
    req_id: str
    replica_epoch: int
    prompt_tokens: int
    kind: str = "accepted"


@dataclass(frozen=True)
class RejectedEvent:
    req_id: str
    reason: str
    code: int = 503
    kind: str = "rejected"


@dataclass(frozen=True)
class DeltaEvent:
    req_id: str
    offset: int
    token_ids: tuple[int, ...]
    kind: str = "delta"


@dataclass(frozen=True)
class EndEvent:
    req_id: str
    finish_reason: str  # "stop" | "length" | "abort" | "error"
    prompt_tokens: int
    completion_tokens: int
    error: str | None = None
    kind: str = "end"


SessionEvent = AcceptedEvent | RejectedEvent | DeltaEvent | EndEvent


@dataclass(frozen=True)
class AdminCommand:
    """Control-plane command executed atomically at a replica step-boundary safepoint."""

    cmd_id: str
    action: str  # "reload_forward" | "reload_kernel" | "restore_kernel" | "recapture_graphs" | "status"
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AdminResult:
    cmd_id: str
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
