"""Sampler registry: one entry per training strategy."""
from __future__ import annotations

from typing import Any, Dict

from .base import Sampler
from .shuffled import ShuffledSampler

_REGISTRY = {
    "shuffled": ShuffledSampler,
}


def build_sampler(sampler_cfg: Dict[str, Any], num_examples: int, seed: int) -> Sampler:
    if not isinstance(sampler_cfg, dict) or "type" not in sampler_cfg:
        raise ValueError("sampler config must be a dict with a 'type' key")
    sampler_type = sampler_cfg["type"]
    if sampler_type not in _REGISTRY:
        raise ValueError(
            f"Unknown sampler type '{sampler_type}'. Available: {sorted(_REGISTRY)}. "
            "Curriculum/adaptive samplers are added in later stages."
        )
    return _REGISTRY[sampler_type](num_examples=num_examples, seed=seed)


__all__ = ["Sampler", "ShuffledSampler", "build_sampler"]
