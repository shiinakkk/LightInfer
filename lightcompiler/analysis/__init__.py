"""Static analysis: 0-GPU ModelSpec verification and static workspace memory planning."""

from lightcompiler.analysis.verifier import VerificationReport, verify_model_spec
from lightcompiler.analysis.workspace_plan import plan_workspace_bytes

__all__ = [
    "VerificationReport",
    "plan_workspace_bytes",
    "verify_model_spec",
]
