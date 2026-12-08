from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RequestPageTable:
    """Model-agnostic per-request state handles (pages, recurrent slots, external cache keys)."""

    req_id: str
    state_handles: dict[str, list[int]] = field(default_factory=dict)
    num_cached_tokens: int = 0
    num_computed_tokens: int = 0

    def get_handles(self, state_name: str) -> list[int]:
        return self.state_handles.setdefault(state_name, [])

    def extend_handles(self, state_name: str, handles: list[int] | tuple[int, ...]) -> None:
        self.state_handles.setdefault(state_name, []).extend(handles)

    # Backwards-compatible properties for legacy callers
    @property
    def dsa_pages(self) -> list[int]:
        return self.state_handles.setdefault("dsa_kv", [])

    @property
    def kda_working_slot(self) -> int | None:
        slots = self.state_handles.get("kda_state")
        return slots[0] if slots else None

    @kda_working_slot.setter
    def kda_working_slot(self, value: int | None) -> None:
        slots = self.state_handles.setdefault("kda_state", [])
        if value is None:
            slots.clear()
        elif not slots:
            slots.append(value)
        else:
            slots[0] = value

    @property
    def kda_backup_slot(self) -> int | None:
        slots = self.state_handles.get("kda_state")
        return slots[1] if (slots and len(slots) > 1) else None

    @kda_backup_slot.setter
    def kda_backup_slot(self, value: int | None) -> None:
        slots = self.state_handles.setdefault("kda_state", [])
        if value is None:
            if len(slots) > 1:
                del slots[1:]
        else:
            while len(slots) < 2:
                slots.append(value)
            slots[1] = value
