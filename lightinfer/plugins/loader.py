"""Dynamic loader for standalone user `.py` plugin files (`--plugins path/to/plugin.py`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType


def load_plugin_file(path: str | Path) -> ModuleType:
    plugin_path = Path(path).resolve()
    if not plugin_path.exists():
        raise FileNotFoundError(f"Plugin file not found: {plugin_path}")
    mod_name = f"lightinfer_user_plugin_{plugin_path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, plugin_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load plugin spec from {plugin_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_plugins(paths: list[str] | tuple[str, ...]) -> list[ModuleType]:
    return [load_plugin_file(p) for p in paths]
