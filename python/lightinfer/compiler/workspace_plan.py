from __future__ import annotations

from lightinfer.compiler.ir import MacroGraph
from lightinfer.config import EngineConfig


def plan_workspace_bytes(prefill_graph: MacroGraph, cfg: EngineConfig) -> int:
    """Compute static pre-allocated LightOps.Workspace budget for zero-malloc graph replay."""
    max_tokens = cfg.scheduler.chunked_prefill_size
    hidden = prefill_graph.hidden_size
    # Conservative static ping-pong scratch: 4 buffers of [max_tokens, hidden] in bf16 + margin
    estimated = 4 * max_tokens * hidden * 2
    return max(cfg.memory.workspace_bytes, estimated)
