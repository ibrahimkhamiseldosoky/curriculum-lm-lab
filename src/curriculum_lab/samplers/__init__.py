"""Sampler registry: one entry per training strategy."""
from __future__ import annotations

import inspect
from typing import Any, Dict, Optional

from .adaptive import AdaptiveSampler
from .base import Sampler
from .easy_to_hard import EasyToHardSampler
from .hard_to_easy import HardToEasySampler
from .random import RandomSampler
from .shuffled import ShuffledSampler

_REGISTRY = {
    "shuffled": ShuffledSampler,
    "random": RandomSampler,
    "easy_to_hard": EasyToHardSampler,
    "hard_to_easy": HardToEasySampler,
    "adaptive": AdaptiveSampler,
}


def build_sampler(
    sampler_cfg: Dict[str, Any],
    num_examples: int,
    seed: int,
    probe_cfg: Optional[Dict[str, Any]] = None,
    difficulty_cfg: Optional[Dict[str, Any]] = None,
    **explicit_difficulty: Any,
) -> Sampler:
    if not isinstance(sampler_cfg, dict) or "type" not in sampler_cfg:
        raise ValueError("sampler config must be a dict with a 'type' key")
    sampler_type = sampler_cfg["type"]
    if sampler_type not in _REGISTRY:
        raise ValueError(
            f"Unknown sampler type '{sampler_type}'. Available: {sorted(_REGISTRY)}."
        )
    cls = _REGISTRY[sampler_type]
    kwargs: Dict[str, Any] = {"num_examples": num_examples, "seed": seed}
    params = inspect.signature(cls.__init__).parameters
    if "config" in params:
        kwargs["config"] = sampler_cfg
    # Probe config comes from the shared ``probe`` section, so every arm and
    # every run seed gets the same fixed probe seed and probe block count.
    if "probe_cfg" in params:
        kwargs["probe_cfg"] = probe_cfg
    if "difficulty_cfg" in params:
        kwargs["difficulty_cfg"] = difficulty_cfg
    for key in ("buckets", "probes", "probe_seed", "probe_blocks_per_bucket"):
        if key in explicit_difficulty:
            if key not in params:
                raise TypeError(f"{sampler_type!r} sampler does not accept {key!r}")
            kwargs[key] = explicit_difficulty[key]
    return cls(**kwargs)


__all__ = [
    "AdaptiveSampler",
    "EasyToHardSampler",
    "HardToEasySampler",
    "RandomSampler",
    "Sampler",
    "ShuffledSampler",
    "build_sampler",
]
