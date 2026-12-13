"""Configuration loading: YAML file + ``RF__SECTION__KEY`` environment overrides."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

_MISSING = object()


def project_root() -> Path:
    """Project root: ``RF_PROJECT_ROOT`` env var, else the repo root, else the CWD."""
    env = os.environ.get("RF_PROJECT_ROOT")
    if env:
        return Path(env).resolve()
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "configs" / "config.yaml").exists():
        return candidate
    return Path.cwd()


class Config:
    """Thin wrapper over a nested dict with dotted access and path resolution."""

    def __init__(self, data: dict[str, Any], root: Path):
        self._data = data
        self.root = Path(root)

    def get(self, dotted: str, default: Any = _MISSING) -> Any:
        node: Any = self._data
        for part in dotted.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            elif default is _MISSING:
                raise KeyError(f"Missing config key: {dotted}")
            else:
                return default
        return node

    def section(self, dotted: str) -> dict[str, Any]:
        value = self.get(dotted)
        if not isinstance(value, dict):
            raise TypeError(f"Config key {dotted} is not a section")
        return value

    def path(self, dotted: str) -> Path:
        return self.resolve(self.get(dotted))

    def resolve(self, p: str | Path) -> Path:
        p = Path(p)
        return p if p.is_absolute() else self.root / p

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)


def _apply_env_overrides(data: dict[str, Any], environ: dict[str, str]) -> None:
    for key, raw in environ.items():
        if not key.startswith("RF__"):
            continue
        parts = [p.lower() for p in key[4:].split("__") if p]
        if not parts:
            continue
        node = data
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"Cannot override {key}: {part} is not a section")
        node[parts[-1]] = yaml.safe_load(raw)


def load_config(path: str | Path | None = None, environ: dict[str, str] | None = None) -> Config:
    root = project_root()
    cfg_path = Path(path) if path else Path(os.environ.get("RF_CONFIG", root / "configs" / "config.yaml"))
    with open(cfg_path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    _apply_env_overrides(data, dict(os.environ if environ is None else environ))
    return Config(data, root)
