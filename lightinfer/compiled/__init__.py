"""Compiled runnable model modules emitted by `lightcompiler`.

Each compiled `.py` file exposes flat, human-readable `forward_prefill`,
`forward_decode`, and `forward_verify` functions targeting `lightops.ops.*`.
"""

from pathlib import Path

COMPILED_MODELS_DIR = Path(__file__).resolve().parent
