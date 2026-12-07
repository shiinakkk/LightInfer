"""Explicit, audited @override mechanism for rare model-specific escape hatches.

Instead of scattering optimizations inside `models/*.py`, any override that cannot
yet be expressed as a general compiler rule must be registered explicitly here with:
- target op name & phase(s)
- reason explaining why a general rule does not yet cover it
- numerical parity verification against the composite-expanded baseline
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class OpOverride:
    op_name: str
    phases: tuple[str, ...]
    fn: Callable[..., Any]
    reason: str = ""
    model_type: str | None = None
    verified: bool = False


_OVERRIDES: dict[tuple[str, str, str | None], OpOverride] = {}


def override(
    op_name: str,
    *,
    phase: str | tuple[str, ...] = ("prefill", "decode", "verify"),
    model_type: str | None = None,
    reason: str = "",
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register an explicit override function for `(op_name, phase, model_type)`."""
    phases = (phase,) if isinstance(phase, str) else tuple(phase)

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        entry = OpOverride(
            op_name=op_name,
            phases=phases,
            fn=fn,
            reason=reason,
            model_type=model_type,
            verified=False,
        )
        for ph in phases:
            _OVERRIDES[(op_name, ph, model_type)] = entry
        return fn

    return _decorator


def get_override(
    op_name: str, phase: str, model_type: str | None = None
) -> OpOverride | None:
    return _OVERRIDES.get((op_name, phase, model_type)) or _OVERRIDES.get((op_name, phase, None))


def list_overrides(model_type: str | None = None) -> list[OpOverride]:
    seen: set[int] = set()
    result: list[OpOverride] = []
    for entry in _OVERRIDES.values():
        if id(entry) in seen:
            continue
        if model_type is None or entry.model_type in (None, model_type):
            seen.add(id(entry))
            result.append(entry)
    return result


def clear_overrides() -> None:
    _OVERRIDES.clear()


def verify_override(
    entry: OpOverride,
    reference_fn: Callable[..., torch.Tensor],
    *args: Any,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    **kwargs: Any,
) -> tuple[bool, float]:
    """Verify an override against the composite/reference implementation before activation."""
    actual = entry.fn(*args, **kwargs)
    expected = reference_fn(*args, **kwargs)
    max_diff = float((actual.float() - expected.float()).abs().max().item())
    ok = bool(torch.allclose(actual.float(), expected.float(), atol=atol, rtol=rtol))
    if ok:
        verified_entry = OpOverride(
            op_name=entry.op_name,
            phases=entry.phases,
            fn=entry.fn,
            reason=entry.reason,
            model_type=entry.model_type,
            verified=True,
        )
        for ph in entry.phases:
            _OVERRIDES[(entry.op_name, ph, entry.model_type)] = verified_entry
    return ok, max_diff
