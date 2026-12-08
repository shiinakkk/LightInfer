"""Tokenizer and incremental streaming detokenizer for LightInfer HTTP Server.

Supports:
- Standard HuggingFace `transformers.AutoTokenizer` (with `apply_chat_template`)
- Built-in `DummyTokenizer` fallback when serving with `--dummy-weights` (no HF files required)
- Per-request incremental detokenizer (`IncrementalDetokenizer`) that computes exact UTF-8
  text deltas without duplicating prefixes or corrupting multi-byte sequences.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


def _collect_eos_ids(*sources: Any) -> tuple[int, ...]:
    seen: list[int] = []
    for src in sources:
        if src is None:
            continue
        if isinstance(src, int):
            if src not in seen:
                seen.append(int(src))
        elif isinstance(src, (list, tuple, set)):
            for item in src:
                if isinstance(item, int) and int(item) not in seen:
                    seen.append(int(item))
    return tuple(seen)


def _read_config_eos_ids(model_path: str | Path) -> tuple[int, ...]:
    root = Path(model_path)
    if not root.is_dir():
        return ()
    sources: list[Any] = []
    for fname in ("generation_config.json", "config.json"):
        fpath = root / fname
        if not fpath.is_file():
            continue
        try:
            data = json.loads(fpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict):
            sources.append(data.get("eos_token_id"))
            text_cfg = data.get("text_config")
            if isinstance(text_cfg, dict):
                sources.append(text_cfg.get("eos_token_id"))
    return _collect_eos_ids(*sources)


class TokenizerLike(Protocol):
    eos_token_id: int | None
    eos_token_ids: tuple[int, ...]
    vocab_size: int

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]: ...
    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str: ...
    def apply_chat_template(
        self, messages: list[dict[str, Any]], *, add_generation_prompt: bool = True
    ) -> list[int]: ...


class DummyTokenizer:
    """Lightweight deterministic byte/char-level tokenizer for dummy-weight smoke serving & tests."""

    def __init__(self, vocab_size: int = 256, eos_token_id: int = 2) -> None:
        self.vocab_size = max(16, int(vocab_size))
        self.eos_token_id: int | None = eos_token_id if eos_token_id < self.vocab_size else None
        self.eos_token_ids: tuple[int, ...] = (
            (self.eos_token_id,) if self.eos_token_id is not None else ()
        )
        self._bos_id = 1

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        raw = text.encode("utf-8")
        # Map bytes cleanly into [4, min(vocab_size - 1, 259)] avoiding special IDs 0..3
        usable = max(1, self.vocab_size - 4)
        ids = [4 + (b % usable) for b in raw]
        if add_special_tokens:
            ids = [self._bos_id] + ids
        return ids or [self._bos_id]

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        chars: list[str] = []
        for tid in token_ids:
            if skip_special_tokens and tid in (0, 1, 2, 3):
                continue
            code = (tid - 4) if tid >= 4 else tid
            if 32 <= code <= 126:
                chars.append(chr(code))
            else:
                chars.append(f"<tok:{tid}>")
        return "".join(chars)

    def apply_chat_template(
        self, messages: list[dict[str, Any]], *, add_generation_prompt: bool = True
    ) -> list[int]:
        parts: list[str] = []
        for msg in messages:
            role = str(msg.get("role", "user"))
            content = str(msg.get("content", ""))
            parts.append(f"<|{role}|>\n{content}\n")
        if add_generation_prompt:
            parts.append("<|assistant|>\n")
        return self.encode("".join(parts), add_special_tokens=True)


class HFTokenizerWrapper:
    """Thin adapter around `transformers.AutoTokenizer` with consistent chat-template handling."""

    def __init__(self, hf_tok: Any, *, extra_eos_token_ids: tuple[int, ...] = ()) -> None:
        self._tok = hf_tok
        self.eos_token_ids: tuple[int, ...] = _collect_eos_ids(
            getattr(hf_tok, "eos_token_id", None),
            extra_eos_token_ids,
        )
        self.eos_token_id: int | None = self.eos_token_ids[0] if self.eos_token_ids else None
        vocab = getattr(hf_tok, "vocab_size", None)
        self.vocab_size: int = int(vocab if vocab is not None else len(hf_tok))

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        return [int(i) for i in self._tok.encode(text, add_special_tokens=add_special_tokens)]

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        return str(self._tok.decode(token_ids, skip_special_tokens=skip_special_tokens))

    def apply_chat_template(
        self, messages: list[dict[str, Any]], *, add_generation_prompt: bool = True
    ) -> list[int]:
        if getattr(self._tok, "chat_template", None):
            out = self._tok.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
            )
            if isinstance(out, dict) and "input_ids" in out:
                return [int(i) for i in out["input_ids"]]
            return [int(i) for i in out]
        # Fallback ChatML-like prompt format when model lacks a chat_template
        parts: list[str] = []
        for msg in messages:
            role = str(msg.get("role", "user"))
            content = str(msg.get("content", ""))
            parts.append(f"<|{role}|>\n{content}\n")
        if add_generation_prompt:
            parts.append("<|assistant|>\n")
        return self.encode("".join(parts), add_special_tokens=True)


def load_tokenizer(
    model_path: str | Path | None,
    *,
    vocab_size: int = 256,
    trust_remote_code: bool = True,
) -> TokenizerLike:
    """Load an HF AutoTokenizer from `model_path`, or return DummyTokenizer when `model_path` is None."""
    if model_path is None or not str(model_path).strip():
        return DummyTokenizer(vocab_size=vocab_size)
    path_str = str(model_path)
    from transformers import AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(path_str, trust_remote_code=trust_remote_code)
    return HFTokenizerWrapper(hf_tok, extra_eos_token_ids=_read_config_eos_ids(path_str))


@dataclass
class IncrementalDetokenizer:
    """Per-request streaming detokenizer preserving exact token boundaries & multi-byte UTF-8."""

    tokenizer: TokenizerLike
    skip_special_tokens: bool = True
    stop_strings: tuple[str, ...] = ()
    _token_ids: list[int] = None  # type: ignore[assignment]
    _emitted_text: str = ""

    def __post_init__(self) -> None:
        self._token_ids = []

    @property
    def full_text(self) -> str:
        return self._emitted_text

    def push(self, new_token_ids: list[int] | tuple[int, ...]) -> tuple[str, bool]:
        """Append token IDs and return `(new_text_delta, hit_stop_string)`."""
        self._token_ids.extend(int(t) for t in new_token_ids)
        decoded = self.tokenizer.decode(
            self._token_ids, skip_special_tokens=self.skip_special_tokens
        )
        # Hold back trailing replacement char (incomplete multi-byte UTF-8 sequence)
        if decoded.endswith("\ufffd"):
            return "", False

        hit_stop = False
        if self.stop_strings:
            earliest = None
            for s in self.stop_strings:
                if not s:
                    continue
                idx = decoded.find(s)
                if idx != -1 and (earliest is None or idx < earliest):
                    earliest = idx
            if earliest is not None:
                decoded = decoded[:earliest]
                hit_stop = True

        if len(decoded) >= len(self._emitted_text) and decoded.startswith(self._emitted_text):
            delta = decoded[len(self._emitted_text) :]
            self._emitted_text = decoded
        else:
            # Handle rare BPE normalization rollback safely without crashing
            common = 0
            limit = min(len(decoded), len(self._emitted_text))
            while common < limit and decoded[common] == self._emitted_text[common]:
                common += 1
            delta = decoded[common:]
            self._emitted_text = decoded
        return delta, hit_stop

    def flush(self) -> str:
        decoded = self.tokenizer.decode(
            self._token_ids, skip_special_tokens=self.skip_special_tokens
        )
        if len(decoded) > len(self._emitted_text) and decoded.startswith(self._emitted_text):
            delta = decoded[len(self._emitted_text) :]
            self._emitted_text = decoded
            return delta
        return ""
