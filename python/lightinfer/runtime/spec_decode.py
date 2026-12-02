from __future__ import annotations

from lightinfer.config import SpecConfig


class MTPSpecRunner:
    """MTP 5-step (6 draft tokens) + ReplaySSM state machine (Milestone 3.1-3.2).

    All verification, accept_len computation, KDA ReplaySSM commit/rollback, and DSA KV
    pointer updates stay 100% on GPU (zero .item() host sync) inside Decode CUDA Graph.
    """

    def __init__(self, cfg: SpecConfig) -> None:
        self.cfg = cfg

    @property
    def num_verify_tokens(self) -> int:
        return self.cfg.num_draft_tokens if self.cfg.enabled else 1
