"""Transparent, compiler-visible IR composites shared across model architectures."""

from lightcompiler.composites.dsa import dsa_block
from lightcompiler.composites.gqa import gqa_block
from lightcompiler.composites.kda import kda_block
from lightcompiler.composites.moe import dense_swiglu_block, moe_block

__all__ = [
    "dense_swiglu_block",
    "dsa_block",
    "gqa_block",
    "kda_block",
    "moe_block",
]
