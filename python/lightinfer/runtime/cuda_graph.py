from __future__ import annotations

from lightinfer.config import CudaGraphConfig


class CudaGraphRunner:
    """Dual CUDA Graph runner:
    - Decode CUDA Graph: static bucket capture (bs = 1..32) covering Target Verify +
      ReplaySSM + 5-step MTP Draft + Sampling.
    - Breakable Prefill CUDA Graph: segmented capture up to 8192 tokens to eliminate
      45-layer hybrid small-kernel launch bubbles.
    """

    def __init__(self, cfg: CudaGraphConfig) -> None:
        self.cfg = cfg
        self._captured_decode_bs: list[int] = []

    def select_decode_bucket(self, batch_size: int) -> int | None:
        if not self.cfg.enable_decode_graph:
            return None
        for bs in self.cfg.decode_capture_sizes:
            if batch_size <= bs:
                return bs
        return None
