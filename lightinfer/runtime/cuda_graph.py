from __future__ import annotations

from typing import Callable

import torch

from lightinfer.config import CudaGraphConfig


class CudaGraphRunner:
    """Dual CUDA Graph runner:
    - Decode CUDA Graph: static bucket capture (bs = 1..32) covering full hybrid
      forward_decode (KDA + DSA + MoE Masked Grouped GEMM + TP AllReduce).
    - Breakable Prefill CUDA Graph: segmented capture up to 8192 tokens.
    """

    def __init__(self, cfg: CudaGraphConfig) -> None:
        self.cfg = cfg
        self._decode_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._graph_pool = None

    def select_decode_bucket(self, batch_size: int) -> int | None:
        if not self.cfg.enable_decode_graph:
            return None
        for bs in self.cfg.decode_capture_sizes:
            if batch_size <= bs:
                return bs
        return None

    def has_decode_graph(self, batch_size: int) -> bool:
        return batch_size in self._decode_graphs

    def capture_decode(
        self,
        batch_size: int,
        fn: Callable[[], None],
        *,
        warmup_iters: int = 3,
    ) -> torch.cuda.CUDAGraph:
        """Warmup on a side stream (NCCL-safe) and capture a static decode CUDA Graph."""
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warmup_iters):
                fn()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        if self._graph_pool is None:
            self._graph_pool = torch.cuda.graph_pool_handle()

        with torch.cuda.graph(graph, pool=self._graph_pool, stream=stream):
            fn()
        torch.cuda.synchronize()

        self._decode_graphs[batch_size] = graph
        return graph

    def replay_decode(self, batch_size: int) -> None:
        self._decode_graphs[batch_size].replay()

    def captured_batch_sizes(self) -> tuple[int, ...]:
        return tuple(sorted(self._decode_graphs.keys()))

    def clear(self) -> None:
        import gc

        if torch.cuda.is_available() and self._decode_graphs:
            torch.cuda.synchronize()
        self._decode_graphs.clear()
        self._graph_pool = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
