from __future__ import annotations

from lightinfer.plugins.protocols import register_scheduling_policy


@register_scheduling_policy("default")
class DefaultSchedulingPolicy:
    """Default Chunked-Prefill + PD-interleaved scheduling policy."""

    name = "default"

    def should_run_prefill(
        self,
        has_prefill: bool,
        has_decode: bool,
        steps_since_prefill: int,
        prefill_decode_interval: int,
    ) -> bool:
        return has_prefill and (not has_decode or steps_since_prefill >= prefill_decode_interval)
