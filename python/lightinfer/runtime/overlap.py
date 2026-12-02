from __future__ import annotations

from lightinfer.runtime.scheduler import ScheduledBatch, Scheduler


class OverlapExecutor:
    """Zero-Bubble 1-Step Ahead CPU/GPU Overlap Scheduler loop (Milestone 4.2).

    While GPU executes step t, CPU prepares Ping-Pong BatchMeta for step t+1 and
    drains async D2H token outputs from step t-1.
    """

    def __init__(self, scheduler: Scheduler, enabled: bool = True) -> None:
        self.scheduler = scheduler
        self.enabled = enabled
        self._pending_batch: ScheduledBatch | None = None

    def step(self) -> ScheduledBatch:
        return self.scheduler.schedule_next()
