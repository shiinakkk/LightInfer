"""Async EngineController bridging HTTP/SSE requests to the background ReplicaDriver thread.

Design goals:
- GPU inference runs on a dedicated worker thread so slow HTTP/SSE clients never stall GPU steps.
- Client disconnects or Stop-string hits immediately send an idempotent `CancelRequest` to the
  replica, freeing KV/KDA slots at the next step boundary with zero state leaks.
- Control-plane `execute_admin(...)` awaits the step-boundary safepoint cleanly on the event loop.
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from lightinfer.server.protocol import (
    AcceptedEvent,
    AdminCommand,
    AdminResult,
    DeltaEvent,
    EndEvent,
    RejectedEvent,
    SamplingConfig,
    SessionEvent,
    SubmitRequest,
)
from lightinfer.server.replica import ReplicaDriver
from lightinfer.server.tokenizer import IncrementalDetokenizer, TokenizerLike


@dataclass(frozen=True)
class TokenDeltaChunk:
    req_id: str
    token_ids: tuple[int, ...]
    text_delta: str
    prompt_tokens: int
    completion_tokens: int
    finished: bool = False
    finish_reason: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class CompletedGeneration:
    req_id: str
    text: str
    token_ids: tuple[int, ...]
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    elapsed_s: float
    error: str | None = None


class EngineController:
    """Async gateway controller managing one ReplicaDriver thread and per-request queues."""

    def __init__(
        self,
        driver: ReplicaDriver,
        tokenizer: TokenizerLike,
        *,
        served_model_name: str | None = None,
    ) -> None:
        self.driver = driver
        self.tokenizer = tokenizer
        self.served_model_name = served_model_name or driver.runner.spec.model_type
        self._thread: threading.Thread | None = None
        self._running = False
        self._start_time = time.time()

    @property
    def uptime_s(self) -> float:
        return time.time() - self._start_time

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._worker_loop, name="lightinfer-replica", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        if not self._running:
            return
        self._running = False
        self.driver.request_shutdown()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def _worker_loop(self) -> None:
        while self._running:
            progressed = self.driver.step()
            if not progressed:
                if not self.driver.wait_for_work(timeout=0.05):
                    break
        self.driver.notify_shutdown_to_tp_peers()

    def _ensure_started(self) -> None:
        if not self._running:
            self.start()

    def _normalize_sampling(self, sampling: SamplingConfig) -> SamplingConfig:
        stop_ids = list(sampling.stop_token_ids)
        if not sampling.ignore_eos:
            tok_eos = getattr(self.tokenizer, "eos_token_ids", None)
            if tok_eos is None:
                single = getattr(self.tokenizer, "eos_token_id", None)
                tok_eos = (single,) if single is not None else ()
            for eid in tok_eos:
                if eid is not None and int(eid) not in stop_ids:
                    stop_ids.append(int(eid))
        return SamplingConfig(
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            top_k=sampling.top_k,
            max_new_tokens=sampling.max_new_tokens,
            stop_token_ids=tuple(stop_ids),
            stop_strings=sampling.stop_strings,
            ignore_eos=sampling.ignore_eos,
        )

    async def stream_session(
        self,
        prompt_token_ids: list[int],
        sampling: SamplingConfig,
        *,
        req_id: str | None = None,
    ) -> AsyncIterator[SessionEvent]:
        """Low-level async stream of raw SessionEvents (`Accepted -> Delta* -> End`)."""
        self._ensure_started()
        rid = req_id or f"req-{uuid.uuid4().hex[:12]}"
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[SessionEvent] = asyncio.Queue()

        def _emit(ev: SessionEvent) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, ev)
            except RuntimeError:
                pass

        norm_sampling = self._normalize_sampling(sampling)
        self.driver.submit(
            SubmitRequest(req_id=rid, prompt_token_ids=list(prompt_token_ids), sampling=norm_sampling),
            _emit,
        )

        finished = False
        try:
            while True:
                ev = await queue.get()
                yield ev
                if isinstance(ev, (EndEvent, RejectedEvent)):
                    finished = True
                    break
        finally:
            if not finished:
                self.driver.cancel(rid, reason="stream_closed")

    async def stream_generate(
        self,
        prompt_token_ids: list[int],
        sampling: SamplingConfig,
        *,
        req_id: str | None = None,
        skip_special_tokens: bool = True,
    ) -> AsyncIterator[TokenDeltaChunk]:
        """High-level async stream yielding incrementally detokenized text deltas."""
        rid = req_id or f"req-{uuid.uuid4().hex[:12]}"
        detok = IncrementalDetokenizer(
            tokenizer=self.tokenizer,
            skip_special_tokens=skip_special_tokens,
            stop_strings=sampling.stop_strings,
        )
        prompt_tokens = len(prompt_token_ids)
        completion_tokens = 0
        hit_stop_string = False

        async for ev in self.stream_session(prompt_token_ids, sampling, req_id=rid):
            if isinstance(ev, RejectedEvent):
                raise RuntimeError(f"Request rejected ({ev.code}): {ev.reason}")
            if isinstance(ev, AcceptedEvent):
                prompt_tokens = ev.prompt_tokens
                continue
            if isinstance(ev, DeltaEvent):
                completion_tokens += len(ev.token_ids)
                text_delta, hit_stop = detok.push(ev.token_ids)
                if hit_stop:
                    hit_stop_string = True
                    self.driver.cancel(rid, reason="stop_string")
                    yield TokenDeltaChunk(
                        req_id=rid,
                        token_ids=ev.token_ids,
                        text_delta=text_delta,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        finished=True,
                        finish_reason="stop",
                    )
                    return
                yield TokenDeltaChunk(
                    req_id=rid,
                    token_ids=ev.token_ids,
                    text_delta=text_delta,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    finished=False,
                )
            elif isinstance(ev, EndEvent):
                if hit_stop_string:
                    return
                tail = detok.flush()
                yield TokenDeltaChunk(
                    req_id=rid,
                    token_ids=(),
                    text_delta=tail,
                    prompt_tokens=ev.prompt_tokens,
                    completion_tokens=ev.completion_tokens,
                    finished=True,
                    finish_reason=ev.finish_reason,
                    error=ev.error,
                )
                return

    async def generate_complete(
        self,
        prompt_token_ids: list[int],
        sampling: SamplingConfig,
        *,
        req_id: str | None = None,
        skip_special_tokens: bool = True,
    ) -> CompletedGeneration:
        """Non-streaming completion sharing the exact same incremental stream path."""
        rid = req_id or f"req-{uuid.uuid4().hex[:12]}"
        t0 = time.perf_counter()
        parts: list[str] = []
        tok_ids: list[int] = []
        prompt_tokens = len(prompt_token_ids)
        completion_tokens = 0
        finish_reason = "stop"
        error: str | None = None

        async for chunk in self.stream_generate(
            prompt_token_ids,
            sampling,
            req_id=rid,
            skip_special_tokens=skip_special_tokens,
        ):
            if chunk.text_delta:
                parts.append(chunk.text_delta)
            if chunk.token_ids:
                tok_ids.extend(chunk.token_ids)
            prompt_tokens = chunk.prompt_tokens
            completion_tokens = chunk.completion_tokens
            if chunk.finished:
                finish_reason = chunk.finish_reason or "stop"
                error = chunk.error

        return CompletedGeneration(
            req_id=rid,
            text="".join(parts),
            token_ids=tuple(tok_ids),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=finish_reason,
            elapsed_s=time.perf_counter() - t0,
            error=error,
        )

    async def execute_admin(
        self, action: str, payload: dict[str, Any] | None = None
    ) -> AdminResult:
        """Submit a control-plane command to execute atomically at the next replica step safepoint."""
        self._ensure_started()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[AdminResult] = loop.create_future()
        cmd = AdminCommand(cmd_id=f"adm-{uuid.uuid4().hex[:8]}", action=action, payload=dict(payload or {}))

        def _on_done(res: AdminResult) -> None:
            try:
                if not fut.done():
                    loop.call_soon_threadsafe(fut.set_result, res)
            except RuntimeError:
                pass

        self.driver.submit_admin(cmd, _on_done)
        return await fut
