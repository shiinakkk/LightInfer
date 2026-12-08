"""LightCompiler: Declarative ModelSpec -> Transparent Composites -> PassManager -> Python Codegen."""

from lightcompiler.analysis import VerificationReport, plan_workspace_bytes, verify_model_spec
from lightcompiler.codegen import CompiledModelArtifact, generate_code
from lightcompiler.compile import compile_model_spec
from lightcompiler.config import (
    CompileConfig,
    ForceFuseSpec,
    FusionConfig,
    ModelConfig,
    ParallelConfig,
    get_model_config_cls,
    register_model_config,
)
from lightcompiler.frontend import (
    ModelSpec,
    StateSpec,
    WeightSpec,
    build_draft_model_spec,
    build_model_spec,
    list_model_specs,
    load_model_spec_from_yaml,
    register_model_spec,
)
from lightcompiler.ir import IRNode, MacroGraph, SymbolicTensor
from lightcompiler.overrides import (
    OpOverride,
    clear_overrides,
    get_override,
    list_overrides,
    override,
    verify_override,
)
from lightcompiler.passes import (
    PHASE_PIPELINE_STAGES,
    PRE_PHASE_STAGES,
    PassExecutionLog,
    PassManager,
    PassRecord,
    RuleEntry,
    list_registered_rules,
    register_rule,
    topological_sort_rules,
    unregister_rule,
    verify_graph_ssa,
)
from lightcompiler.passes.core import lower_graph_for_phase, resolve_weight_shard

__all__ = [
    "CompileConfig",
    "CompiledModelArtifact",
    "ForceFuseSpec",
    "FusionConfig",
    "IRNode",
    "MacroGraph",
    "ModelConfig",
    "OpOverride",
    "PHASE_PIPELINE_STAGES",
    "PRE_PHASE_STAGES",
    "ParallelConfig",
    "PassExecutionLog",
    "PassManager",
    "PassRecord",
    "RuleEntry",
    "SymbolicTensor",
    "VerificationReport",
    "build_draft_model_spec",
    "clear_overrides",
    "compile_model_spec",
    "generate_code",
    "get_model_config_cls",
    "get_override",
    "list_overrides",
    "list_registered_rules",
    "lower_graph_for_phase",
    "override",
    "plan_workspace_bytes",
    "register_model_config",
    "register_rule",
    "resolve_weight_shard",
    "topological_sort_rules",
    "unregister_rule",
    "verify_graph_ssa",
    "verify_model_spec",
    "verify_override",
]
