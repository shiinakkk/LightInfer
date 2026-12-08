"""Declarative model definitions (inputs to LightCompiler).

Add a new model by placing a `.py` spec (using `@register_model_spec`) or `.yaml`
spec under this directory — zero changes to `lightcompiler/` or `lightinfer/`.
"""

from pathlib import Path

from models.glm5_next import GLM5NextConfig

MODELS_YAML_DIR = Path(__file__).resolve().parent / "yaml"

__all__ = ["GLM5NextConfig", "MODELS_YAML_DIR"]
