from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from lightinfer.config import SchedulerConfig
from lightinfer.memory.radix_cache import RadixCache
from lightinfer.plugins.builtin.default_policy import DefaultSchedulingPolicy
from lightinfer.plugins.protocols import SchedulingPolicy
from lightinfer.runtime.request import Request, RequestStatus


@dataclass
class ScheduledBatch:
    phase: str  # "prefill" | "decode" | "idle"
    requests: list[Request]
    token_chunks: list[tuple[int, int]]  # per-request (start_pos, num_tokens) for prefill

    @property
    def total_tokens(self) -> int:
        return sum(n for _, n in self.token_chunks) if self.phase == "prefill" else len(self.requests)


class Scheduler:
    """Continuous Batching + Chunked Prefill (16384) mechanics with pluggable SchedulingPolicy."""

    def __init__(
        self,
        cfg: SchedulerConfig,
        radix_cache: RadixCache | None = None,
        policy: SchedulingPolicy | None = None,
    ) -> None:
        self.cfg = cfg
        self.radix_cache = radix_cache
        self.policy: SchedulingPolicy = policy or DefaultSchedulingPolicy()
        self.waiting: deque[Request] = deque()
        self.prefilling: list[Request] = []
        self.decoding: list[Request] = []
        self._steps_since_prefill: int = 0

    def add_request(self, req: Request) -> None:
        if self.radix_cache is not None and self.cfg.enable_radix_cache:
            match = self.radix_cache.match_prefix(req.prompt_token_ids)
            if match.matched_tokens > 0:
                usable = min(match.matched_tokens, max(0, req.prompt_len - 1))
                req.page_table.dsa_pages.extend(match.accumulated_handles.get("dsa_kv", []))
                req.page_table.num_cached_tokens = usable
                req.page_table.num_computed_tokens = usable
        self.waiting.append(req)

    @property
    def num_running(self) -> int:
        return len(self.prefilling) + len(self.decoding)

    def _admit_waiting(self) -> None:
        while self.waiting and self.num_running < self.cfg.max_running_requests:
            req = self.waiting.popleft()
            req.status = RequestStatus.PREFILLING
            self.prefilling.append(req)

    def schedule_next(self) -> ScheduledBatch:
        self._admit_waiting()

        has_prefill = len(self.prefilling) > 0
        has_decode = len(self.decoding) > 0
        if not has_prefill and not has_decode:
            return ScheduledBatch(phase="idle", requests=[], token_chunks=[])

        if self.policy.should_run_prefill(
            has_prefill=has_prefill,
            has_decode=has_decode,
            steps_since_prefill=self._steps_since_prefill,
            prefill_decode_interval=self.cfg.prefill_decode_interval,
        ):
            budget = self.cfg.chunked_prefill_size
            chosen: list[Request] = []
            chunks: list[tuple[int, int]] = []
            for req in self.prefilling:
                if budget <= 0:
                    break
                rem = req.num_prefill_remaining
                if rem <= 0:
                    continue
                take = min(rem, budget)
                chosen.append(req)
                chunks.append((req.page_table.num_computed_tokens, take))
                budget -= take
            self._steps_since_prefill = 0
            return ScheduledBatch(phase="prefill", requests=chosen, token_chunks=chunks)

        self._steps_since_prefill += 1
        return ScheduledBatch(phase="decode", requests=list(self.decoding), token_chunks=[])

    def commit_prefill(self, batch: ScheduledBatch) -> None:
        done_ids = set()
        for req, (_, take) in zip(batch.requests, batch.token_chunks):
            req.page_table.num_computed_tokens += take
            if req.num_prefill_remaining == 0:
                req.status = RequestStatus.DECODING
                self.decoding.append(req)
                done_ids.add(req.req_id)
        self.prefilling = [r for r in self.prefilling if r.req_id not in done_ids]

    def commit_decode(self, new_tokens: dict[str, list[int]]) -> list[Request]:
        finished: list[Request] = []
        still_decoding: list[Request] = []
        for req in self.decoding:
            if req.req_id in new_tokens:
                req.output_token_ids.extend(new_tokens[req.req_id])
            if req.is_finished:
                req.status = RequestStatus.FINISHED
                finished.append(req)
            else:
                still_decoding.append(req)
        self.decoding = still_decoding
        return finished
