"""Model-agnostic compiler frontend: ModelSpec schema & YAML/JSON loader."""

from lightcompiler.frontend.spec import (
    ModelSpec,
    StateSpec,
    WeightRole,
    WeightSpec,
    build_draft_model_spec,
    build_model_spec,
    discover_builtin_models,
    list_model_specs,
    register_model_spec,
)
from lightcompiler.frontend.yaml_loader import load_model_spec_from_yaml

__all__ = [
    "ModelSpec",
    "StateSpec",
    "WeightRole",
    "WeightSpec",
    "build_draft_model_spec",
    "build_model_spec",
    "discover_builtin_models",
    "list_model_specs",
    "load_model_spec_from_yaml",
    "register_model_spec",
]
