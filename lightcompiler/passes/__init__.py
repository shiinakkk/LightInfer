"""Compiler pass infrastructure: declarative pipeline, PassManager, core passes, and rules."""

from lightcompiler.passes.common import count_tensor_uses, is_node_protected, is_rule_enabled
from lightcompiler.passes.manager import (
    PassExecutionLog,
    PassManager,
    PassRecord,
    RuleEntry,
    discover_builtin_rules,
    list_registered_rules,
    register_rule,
    topological_sort_rules,
    unregister_rule,
    verify_graph_ssa,
)
from lightcompiler.passes.pipeline import (
    ALL_STAGES,
    CORE_PASS_MODULES,
    PHASE_PIPELINE_STAGES,
    PRE_PHASE_STAGES,
    StageName,
)

__all__ = [
    "ALL_STAGES",
    "CORE_PASS_MODULES",
    "PHASE_PIPELINE_STAGES",
    "PRE_PHASE_STAGES",
    "PassExecutionLog",
    "PassManager",
    "PassRecord",
    "RuleEntry",
    "StageName",
    "count_tensor_uses",
    "discover_builtin_rules",
    "is_node_protected",
    "is_rule_enabled",
    "list_registered_rules",
    "register_rule",
    "topological_sort_rules",
    "unregister_rule",
    "verify_graph_ssa",
]
