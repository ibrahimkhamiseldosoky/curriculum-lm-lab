"""Sampler registry: one entry per training strategy."""
from __future__ import annotations

import inspect
from typing import Any, Dict, Optional

from .base import Sampler
from .shuffled import ShuffledSampler

_REGISTRY = {
    "shuffled": ShuffledSampler,
}


def build_sampler(
    sampler_cfg: Dict[str, Any],
    num_examples: int,
    seed: int,
    probe_cfg: Optional[Dict[str, Any]] = None,
) -> Sampler:
    if not isinstance(sampler_cfg, dict) or "type" not in sampler_cfg:
        raise ValueError("sampler config must be a dict with a 'type' key")
    sampler_type = sampler_cfg["type"]
    if sampler_type not in _REGISTRY:
        raise ValueError(
            f"Unknown sampler type '{sampler_type}'. Available: {sorted(_REGISTRY)}. "
            "Curriculum/adaptive samplers are added in later stages."
        )
    cls = _REGISTRY[sampler_type]
    kwargs: Dict[str, Any] = {"num_examples": num_examples, "seed": seed}
    # Probe config comes from the shared ``probe`` section, so every arm and
    # every run seed gets the same fixed probe seed and probe block count.
    if probe_cfg is not None and "probe_cfg" in inspect.signature(cls.__init__).parameters:
        kwargs["probe_cfg"] = probe_cfg
    return cls(**kwargs)


__all__ = ["Sampler", "ShuffledSampler", "build_sampler"]
