from lightinfer.specs.base import (
    ModelSpec,
    StateSpec,
    WeightSpec,
    build_model_spec,
    list_model_specs,
    register_model_spec,
)
from lightinfer.specs import glm5_next  # noqa: F401 - register built-in specs

__all__ = [
    "ModelSpec",
    "StateSpec",
    "WeightSpec",
    "build_model_spec",
    "list_model_specs",
    "register_model_spec",
]
