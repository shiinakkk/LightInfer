from __future__ import annotations

from typing import Callable

import torch

from lightinfer.config import CudaGraphConfig


class CudaGraphRunner:
    """Multi-path CUDA Graph runner sharing a single private memory pool:
    - Decode CUDA Graph: static bucket capture (bs = 1..32) covering full hybrid
      forward_decode (KDA + DSA + MoE Masked Grouped GEMM + TP AllReduce).
    - Draft CUDA Graph: static capture (bs = 1) for companion MTP draft decode.
    - Verify CUDA Graph: static capture (s_len = K + 1) for target speculative
      forward_verify (including fixed-address KDA ReplaySSM / conv1d rollback buffers).
    """

    def __init__(self, cfg: CudaGraphConfig) -> None:
        self.cfg = cfg
        self._decode_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._draft_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._verify_graphs: dict[int, torch.cuda.CUDAGraph] = {}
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

    def has_draft_graph(self, batch_size: int = 1) -> bool:
        return batch_size in self._draft_graphs

    def has_verify_graph(self, verify_len: int) -> bool:
        return verify_len in self._verify_graphs

    def _capture_into(
        self,
        fn: Callable[[], None],
        *,
        warmup_iters: int = 3,
    ) -> torch.cuda.CUDAGraph:
        """Warmup on a side stream (NCCL-safe) and capture into the shared graph pool."""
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
        return graph

    def capture_decode(
        self,
        batch_size: int,
        fn: Callable[[], None],
        *,
        warmup_iters: int = 3,
    ) -> torch.cuda.CUDAGraph:
        """Warmup on a side stream (NCCL-safe) and capture a static decode CUDA Graph."""
        graph = self._capture_into(fn, warmup_iters=warmup_iters)
        self._decode_graphs[batch_size] = graph
        return graph

    def capture_draft(
        self,
        batch_size: int,
        fn: Callable[[], None],
        *,
        warmup_iters: int = 3,
    ) -> torch.cuda.CUDAGraph:
        """Capture a static companion draft decode CUDA Graph into the shared pool."""
        graph = self._capture_into(fn, warmup_iters=warmup_iters)
        self._draft_graphs[batch_size] = graph
        return graph

    def capture_verify(
        self,
        verify_len: int,
        fn: Callable[[], None],
        *,
        warmup_iters: int = 3,
    ) -> torch.cuda.CUDAGraph:
        """Capture a static target speculative verify CUDA Graph into the shared pool."""
        graph = self._capture_into(fn, warmup_iters=warmup_iters)
        self._verify_graphs[verify_len] = graph
        return graph

    def replay_decode(self, batch_size: int) -> None:
        self._decode_graphs[batch_size].replay()

    def replay_draft(self, batch_size: int = 1) -> None:
        self._draft_graphs[batch_size].replay()

    def replay_verify(self, verify_len: int) -> None:
        self._verify_graphs[verify_len].replay()

    def captured_batch_sizes(self) -> tuple[int, ...]:
        return tuple(sorted(self._decode_graphs.keys()))

    def captured_draft_sizes(self) -> tuple[int, ...]:
        return tuple(sorted(self._draft_graphs.keys()))

    def captured_verify_lengths(self) -> tuple[int, ...]:
        return tuple(sorted(self._verify_graphs.keys()))

    def clear(self) -> None:
        import gc

        if torch.cuda.is_available() and (
            self._decode_graphs or self._draft_graphs or self._verify_graphs
        ):
            torch.cuda.synchronize()
        self._decode_graphs.clear()
        self._draft_graphs.clear()
        self._verify_graphs.clear()
        self._graph_pool = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
