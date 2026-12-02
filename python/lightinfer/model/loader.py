from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import torch
from safetensors import safe_open


def iter_safetensors_weights(model_path: str | Path) -> Iterator[tuple[str, torch.Tensor]]:
    """Stream tensors from sharded safetensors checkpoint without loading full model into RAM."""
    root = Path(model_path)
    shards = sorted(root.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found under {root}")
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                yield key, f.get_tensor(key)
