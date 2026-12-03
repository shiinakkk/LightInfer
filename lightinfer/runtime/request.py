from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import torch

from lightinfer.memory.page_table import RequestPageTable


class RequestStatus(str, Enum):
    WAITING = "waiting"
    PREFILLING = "prefilling"
    DECODING = "decoding"
    FINISHED = "finished"
    ABORTED = "aborted"


@dataclass
class SamplingParams:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    max_new_tokens: int = 1024
    eos_token_ids: tuple[int, ...] = ()

    @property
    def is_greedy(self) -> bool:
        return self.temperature == 0.0


@dataclass
class Request:
    req_id: str
    prompt_token_ids: list[int]
    sampling: SamplingParams = field(default_factory=SamplingParams)
    output_token_ids: list[int] = field(default_factory=list)
    status: RequestStatus = RequestStatus.WAITING
    page_table: RequestPageTable = field(init=False)

    def __post_init__(self) -> None:
        self.page_table = RequestPageTable(req_id=self.req_id)

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_prefill_remaining(self) -> int:
        return max(0, self.prompt_len - self.page_table.num_computed_tokens)

    @property
    def is_finished(self) -> bool:
        if self.status in (RequestStatus.FINISHED, RequestStatus.ABORTED):
            return True
        if len(self.output_token_ids) >= self.sampling.max_new_tokens:
            return True
        if self.output_token_ids and self.output_token_ids[-1] in self.sampling.eos_token_ids:
            return True
        return False


@dataclass
class BatchMeta:
    """Device-side metadata passed to ModelRunner / CUDA Graph without host sync."""

    phase: str  # "prefill" | "decode"
    num_tokens: int
    batch_size: int
    req_ids: list[str]
    input_ids: torch.Tensor | None = None
    seq_lens: torch.Tensor | None = None
    kda_slots: torch.Tensor | None = None
    dsa_page_table: torch.Tensor | None = None
