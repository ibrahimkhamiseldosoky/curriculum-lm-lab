"""Model A sampler: uniform random sampling over eligible training blocks."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np

from .bucket import BucketSamplerBase


class RandomSampler(BucketSamplerBase):
    """IID uniform draws with replacement from all non-probe train blocks.

    Probability is proportional to eligible bucket size, so with equal-count
    buckets (the frozen TinyStories difficulty map) each bucket receives
    probability 1/10 and each eligible block is equally likely on every draw.
    Re-draws are allowed (sampling with replacement).
    """

    sampler_type = "random"

    def __init__(
        self,
        num_examples: int,
        seed: int,
        config: Optional[Mapping[str, Any]] = None,
        probe_cfg: Optional[Mapping[str, Any]] = None,
        difficulty_cfg: Optional[Mapping[str, Any]] = None,
        buckets: Optional[Mapping[str, Any]] = None,
        probes: Optional[Mapping[str, Any]] = None,
        probe_seed: Optional[int] = None,
        probe_blocks_per_bucket: Optional[int] = None,
    ):
        cfg = dict(config or {})
        unknown = sorted(set(cfg) - {"type"})
        if unknown:
            raise ValueError(f"Unknown random sampler config key(s): {unknown}")
        if "type" in cfg and cfg["type"] != "random":
            raise ValueError(f"RandomSampler config type must be 'random', got {cfg['type']!r}")
        super().__init__(
            num_examples=num_examples,
            seed=seed,
            config={"type": "random"},
            probe_cfg=probe_cfg,
            difficulty_cfg=difficulty_cfg,
            buckets=buckets,
            probes=probes,
            probe_seed=probe_seed,
            probe_blocks_per_bucket=probe_blocks_per_bucket,
        )

    def _next_distribution(self) -> np.ndarray:
        return self.uniform_eligible_probs

    def _extra_stats(self) -> Dict[str, Any]:
        return {
            "sampling": "uniform_eligible_blocks_with_replacement",
            "current_distribution": {
                name: float(self.uniform_eligible_probs[i])
                for i, name in enumerate(self.bucket_names)
            },
        }
