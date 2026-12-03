from __future__ import annotations

import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class GenerateRequestMsg:
    """Compact Frontend -> Engine IPC request (language-agnostic for Python FastAPI & Rust axum)."""

    req_id: str
    prompt_token_ids: list[int]
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    max_new_tokens: int = 1024
    msg_type: str = "generate_req"


@dataclass(frozen=True)
class StreamTokenMsg:
    """Compact Engine -> Frontend streaming token delta."""

    req_id: str
    token_ids: list[int]
    finished: bool = False
    finish_reason: str | None = None
    msg_type: str = "stream_tok"


def encode_message(msg: GenerateRequestMsg | StreamTokenMsg) -> bytes:
    return json.dumps(asdict(msg), separators=(",", ":")).encode("utf-8")


def decode_message(payload: bytes) -> GenerateRequestMsg | StreamTokenMsg:
    raw = json.loads(payload.decode("utf-8"))
    msg_type = raw.get("msg_type")
    if msg_type == "generate_req":
        return GenerateRequestMsg(**raw)
    if msg_type == "stream_tok":
        return StreamTokenMsg(**raw)
    raise ValueError(f"Unknown IPC message type: {msg_type}")
