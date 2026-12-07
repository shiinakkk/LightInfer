"""Declarative model definitions (inputs to LightCompiler).

Add a new model by placing a `.py` spec (using `@register_model_spec`) or `.yaml`
spec under this directory — zero changes to `lightcompiler/` or `lightinfer/`.
"""

from pathlib import Path

MODELS_YAML_DIR = Path(__file__).resolve().parent / "yaml"

__all__ = ["MODELS_YAML_DIR"]
