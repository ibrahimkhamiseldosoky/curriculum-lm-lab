"""Configuration loading and path helpers."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Union

import yaml

# Repository root: .../curriculum-lm-lab
ROOT = Path(__file__).resolve().parents[2]


def project_path(value: Union[str, Path], root: Path = ROOT) -> Path:
    """Resolve a path from a config relative to the project root."""
    p = Path(value)
    return p if p.is_absolute() else root / p


def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def save_yaml(data: Dict[str, Any], path: Union[str, Path]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: Union[str, Path], overrides: Dict[str, Any] = None) -> Dict[str, Any]:
    """Load an arm config and nest the shared model/training/data configs.

    Top-level keys (name, run_name, seed, sampler) stay at the top.
    A top-level `seed` overrides training.seed.
    """
    path = Path(path)
    cfg = load_yaml(path)
    base_dir = path.parent
    for key in ("model", "training", "data"):
        value = cfg.get(key)
        if isinstance(value, str):
            cfg[key] = load_yaml(base_dir / value)
        elif isinstance(value, dict):
            cfg[key] = copy.deepcopy(value)
        else:
            raise ValueError(f"Arm config {path} must define '{key}'")
    if "seed" in cfg:
        cfg["training"]["seed"] = cfg["seed"]
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg


def resolve_paths(cfg: Dict[str, Any], root: Path = ROOT) -> Dict[str, Path]:
    paths = cfg["data"]["paths"]
    return {k: project_path(v, root) for k, v in paths.items()}
