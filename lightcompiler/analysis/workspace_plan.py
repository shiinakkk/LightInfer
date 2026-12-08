from __future__ import annotations

from lightcompiler.config import CompileConfig
from lightcompiler.ir import MacroGraph


def plan_workspace_bytes(prefill_graph: MacroGraph, cfg: CompileConfig) -> int:
    """Compute static pre-allocated LightOps.Workspace budget for zero-malloc graph replay."""
    scheduler = getattr(cfg, "scheduler", None)
    memory = getattr(cfg, "memory", None)
    max_tokens = getattr(scheduler, "chunked_prefill_size", getattr(cfg, "max_prefill_tokens", 16384))
    configured_ws = getattr(memory, "workspace_bytes", getattr(cfg, "workspace_bytes", 256 * 1024 * 1024))
    hidden = prefill_graph.hidden_size
    # Conservative static ping-pong scratch: 4 buffers of [max_tokens, hidden] in bf16 + margin
    estimated = 4 * max_tokens * hidden * 2
    return max(configured_ws, estimated)
