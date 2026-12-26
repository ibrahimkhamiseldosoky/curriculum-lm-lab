"""Shared deterministic schedule for the static curriculum arms (B and C).

Both arms interpolate between the same two endpoint distributions:
``p_easy`` emphasises low-difficulty buckets and ``p_hard`` is its reverse.
Easy-to-hard starts at ``p_easy`` and ends at ``p_hard``; hard-to-easy starts
at ``p_hard`` and ends at ``p_easy``. The schedule shape, endpoint sharpness
and floor/cap constraints are identical; only the direction differs.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional

import numpy as np

from .bucket import BucketSamplerBase
from .probabilities import apply_floor_cap, normalize_weights, validate_distribution

_ALLOWED_KEYS = {"type", "kappa", "probability_floor", "probability_cap", "schedule"}


class InterpolatedCurriculumSampler(BucketSamplerBase):
    """Linear interpolation between p_easy and p_hard over the training run."""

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
        unknown = sorted(set(cfg) - _ALLOWED_KEYS)
        if unknown:
            raise ValueError(f"Unknown {self.sampler_type} sampler config key(s): {unknown}")
        if "type" in cfg and cfg["type"] != self.sampler_type:
            raise ValueError(
                f"Config type {cfg['type']!r} does not match sampler type {self.sampler_type!r}"
            )
        kappa = float(cfg.get("kappa", 2.0))
        floor = float(cfg.get("probability_floor", 0.02))
        cap = float(cfg.get("probability_cap", 0.25))
        schedule = str(cfg.get("schedule", "linear"))
        if not math.isfinite(kappa) or kappa <= 0.0:
            raise ValueError(f"curriculum kappa must be finite and positive (got {kappa!r})")
        if schedule != "linear":
            raise ValueError(f"Only the frozen 'linear' curriculum schedule is supported (got {schedule!r})")
        normalized = {
            "type": self.sampler_type,
            "kappa": kappa,
            "probability_floor": floor,
            "probability_cap": cap,
            "schedule": schedule,
        }
        super().__init__(
            num_examples=num_examples,
            seed=seed,
            config=normalized,
            probe_cfg=probe_cfg,
            difficulty_cfg=difficulty_cfg,
            buckets=buckets,
            probes=probes,
            probe_seed=probe_seed,
            probe_blocks_per_bucket=probe_blocks_per_bucket,
        )
        k = self.num_buckets
        if k < 2:
            raise ValueError("A curriculum requires at least two difficulty buckets")
        ranks = np.arange(k, dtype=np.float64) / float(k - 1)
        weights = np.exp(-kappa * ranks)
        p_easy = apply_floor_cap(normalize_weights(weights), floor, cap)
        p_hard = p_easy[::-1].copy()
        if self.sampler_type == "easy_to_hard":
            self.initial_probs = p_easy
            self.final_probs = p_hard
        elif self.sampler_type == "hard_to_easy":
            self.initial_probs = p_hard
            self.final_probs = p_easy
        else:
            raise ValueError(f"Unsupported curriculum direction: {self.sampler_type}")
        self.kappa = kappa
        self.probability_floor = floor
        self.probability_cap = cap
        self.schedule = schedule

    def _progress(self) -> float:
        if self.total_draws_planned is None or self.total_draws_planned <= 0:
            raise RuntimeError(
                "CurriculumSampler needs on_train_start(total_steps, tokens_per_step, "
                "context_length) before drawing batches"
            )
        frac = float(self.examples_returned) / float(self.total_draws_planned)
        return float(min(1.0, max(0.0, frac)))

    def _distribution_at(self, progress: float) -> np.ndarray:
        p = (1.0 - progress) * self.initial_probs + progress * self.final_probs
        return validate_distribution(p, size=self.num_buckets, name="curriculum distribution")

    def _next_distribution(self) -> np.ndarray:
        return self._distribution_at(self._progress())

    def _extra_stats(self) -> Dict[str, Any]:
        progress = self._progress() if self.total_draws_planned is not None else 0.0
        current = self._distribution_at(progress)
        return {
            "direction": self.sampler_type,
            "schedule": self.schedule,
            "progress_fraction": progress,
            "lambda": progress,
            "kappa": self.kappa,
            "probability_floor": self.probability_floor,
            "probability_cap": self.probability_cap,
            "initial_distribution": {
                name: float(self.initial_probs[i]) for i, name in enumerate(self.bucket_names)
            },
            "final_distribution": {
                name: float(self.final_probs[i]) for i, name in enumerate(self.bucket_names)
            },
            "current_distribution": {
                name: float(current[i]) for i, name in enumerate(self.bucket_names)
            },
        }
