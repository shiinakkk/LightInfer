"""Declarative compiler pipeline definition (Single Source of Truth).

Defines the ordered stages of the LightCompiler pipeline and the core pass modules
to auto-register alongside all auto-discovered rules in `lightcompiler/rules/`.
"""

from __future__ import annotations

from typing import Literal

StageName = Literal[
    "pre_lower",
    "pre_parallel",
    "parallelism",
    "lowering",
    "post_lower",
    "fusion",
    "post_fuse",
]

# Model-level stages run once before per-phase expansion
PRE_PHASE_STAGES: tuple[StageName, ...] = ("pre_lower",)

# Per-phase stages run in order for each of ("prefill", "decode", "verify")
PHASE_PIPELINE_STAGES: tuple[StageName, ...] = (
    "pre_parallel",
    "parallelism",
    "lowering",
    "post_lower",
    "fusion",
    "post_fuse",
)

ALL_STAGES: tuple[StageName, ...] = (*PRE_PHASE_STAGES, *PHASE_PIPELINE_STAGES)

# Core compiler modules that self-register via `@register_rule(..., required=True)`
CORE_PASS_MODULES: tuple[str, ...] = (
    "lightcompiler.passes.core.parallelism",
    "lightcompiler.passes.core.lowering",
    "lightcompiler.passes.core.fusion",
)
