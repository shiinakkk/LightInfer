"""Required core compiler passes (parallelism, LightOps ISA lowering, fusion)."""

from lightcompiler.passes.core.fusion import apply_fusion_pass
from lightcompiler.passes.core.lowering import apply_isa_lowering, lower_graph_for_phase
from lightcompiler.passes.core.parallelism import apply_parallelism_pass, resolve_weight_shard

__all__ = [
    "apply_fusion_pass",
    "apply_isa_lowering",
    "apply_parallelism_pass",
    "lower_graph_for_phase",
    "resolve_weight_shard",
]
