"""Model D sampler: adaptive learning-progress sampling on fixed probe sets.

At each periodic evaluation the shared loop evaluates the fixed train-only
probe blocks and passes their mean NLL per difficulty bucket to ``on_eval``.
The sampler computes learning progress since the previous evaluation, smooths
it, converts positive progress into a distribution, mixes it with uniform and
applies probability floor/cap constraints. The resulting distribution is frozen
until the next evaluation.

First evaluation: records the baseline probe losses and keeps the uniform
distribution (no progress can be measured yet). From the second evaluation on,
``P_i(t) = L_i(t - Δt) - L_i(t)`` (positive means the probe loss fell) and
``smoothed_i(t) = beta * smoothed_i(t-1) + (1 - beta) * P_i(t)``.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional

import numpy as np

from .bucket import BucketSamplerBase
from .probabilities import (
    apply_floor_cap,
    mix_with_uniform,
    progress_to_distribution,
    validate_distribution,
)

_ALLOWED_KEYS = {
    "type",
    "progress_smoothing_beta",
    "uniform_mix_alpha",
    "probability_floor",
    "probability_cap",
}


class AdaptiveSampler(BucketSamplerBase):
    sampler_type = "adaptive"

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
            raise ValueError(f"Unknown adaptive sampler config key(s): {unknown}")
        if "type" in cfg and cfg["type"] != self.sampler_type:
            raise ValueError(
                f"Config type {cfg['type']!r} does not match sampler type {self.sampler_type!r}"
            )
        beta = float(cfg.get("progress_smoothing_beta", 0.5))
        alpha = float(cfg.get("uniform_mix_alpha", 0.2))
        floor = float(cfg.get("probability_floor", 0.02))
        cap = float(cfg.get("probability_cap", 0.25))
        if not math.isfinite(beta) or beta < 0.0 or beta >= 1.0:
            raise ValueError(f"progress_smoothing_beta must be in [0, 1) (got {beta!r})")
        if not math.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
            raise ValueError(f"uniform_mix_alpha must be in [0, 1] (got {alpha!r})")
        normalized = {
            "type": self.sampler_type,
            "progress_smoothing_beta": beta,
            "uniform_mix_alpha": alpha,
            "probability_floor": floor,
            "probability_cap": cap,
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
        # Validate floor/cap feasibility on the uniform distribution right away.
        uniform = np.full(self.num_buckets, 1.0 / float(self.num_buckets), dtype=np.float64)
        apply_floor_cap(uniform, floor, cap)
        self.beta = beta
        self.alpha = alpha
        self.probability_floor = floor
        self.probability_cap = cap
        self.current_probs = uniform
        self.last_probe_losses: Optional[np.ndarray] = None
        self.smoothed_progress = np.zeros(self.num_buckets, dtype=np.float64)
        self.eval_count = 0
        self.update_events = 0
        self.last_update: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------ helpers
    def _named(self, arr: np.ndarray) -> Dict[str, float]:
        return {name: float(arr[i]) for i, name in enumerate(self.bucket_names)}

    def on_eval(
        self,
        step: int,
        tokens_seen: int,
        probe_losses: Optional[Dict[str, float]] = None,
    ) -> None:
        if probe_losses is None:
            raise ValueError(
                "AdaptiveSampler needs probe_losses at every evaluation; got None. "
                "Probe sets are fixed and were declared in probe_sets()."
            )
        if not isinstance(probe_losses, Mapping):
            raise ValueError("probe_losses must be a mapping of bucket -> mean NLL")
        expected = set(self.bucket_names)
        got = set(probe_losses)
        if got != expected:
            missing = sorted(expected - got)
            extra = sorted(str(k) for k in got - expected)
            raise ValueError(
                f"probe_losses buckets must match the fixed probe buckets; "
                f"missing={missing}, unexpected={extra}"
            )
        losses = np.empty(self.num_buckets, dtype=np.float64)
        for i, name in enumerate(self.bucket_names):
            value = probe_losses[name]
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise ValueError(f"probe loss for bucket '{name}' must be a real number (got {value!r})")
            f = float(value)
            if not math.isfinite(f) or f < 0.0:
                raise ValueError(f"probe loss for bucket '{name}' must be finite and non-negative (got {value!r})")
            losses[i] = f
        if isinstance(step, bool) or int(step) != step or int(step) < 0:
            raise ValueError("step must be a non-negative integer")
        if isinstance(tokens_seen, bool) or int(tokens_seen) != tokens_seen or int(tokens_seen) < 0:
            raise ValueError("tokens_seen must be a non-negative integer")
        step = int(step)
        tokens_seen = int(tokens_seen)
        self.eval_count += 1

        if self.last_probe_losses is None:
            # Baseline measurement: no previous loss, keep uniform distribution.
            self.last_probe_losses = losses.copy()
            self.last_update = {
                "kind": "baseline",
                "step": step,
                "tokens_seen": tokens_seen,
                "probe_losses": self._named(losses),
                "raw_progress": self._named(np.zeros(self.num_buckets)),
                "smoothed_progress": self._named(self.smoothed_progress),
                "distribution": self._named(self.current_probs),
                "fallback": False,
                "updated": False,
            }
            return

        with np.errstate(over="ignore", invalid="ignore"):
            raw = self.last_probe_losses - losses
        # Guard against overflow for extreme but finite probe losses.
        raw = np.nan_to_num(raw, nan=0.0, posinf=1e6, neginf=-1e6)
        raw = np.clip(raw, -1e6, 1e6)
        with np.errstate(over="ignore", invalid="ignore"):
            self.smoothed_progress = (
                self.beta * self.smoothed_progress + (1.0 - self.beta) * raw
            )
        self.smoothed_progress = np.nan_to_num(
            self.smoothed_progress, nan=0.0, posinf=1e6, neginf=-1e6
        )
        self.smoothed_progress = np.clip(self.smoothed_progress, -1e6, 1e6)

        positive = np.isfinite(self.smoothed_progress) & (self.smoothed_progress > 0.0)
        fallback = not bool(np.any(positive))
        p_progress = progress_to_distribution(self.smoothed_progress)
        mixed = mix_with_uniform(p_progress, self.alpha)
        new_probs = apply_floor_cap(mixed, self.probability_floor, self.probability_cap)
        new_probs = validate_distribution(new_probs, size=self.num_buckets)
        self.current_probs = new_probs
        self.last_probe_losses = losses.copy()
        self.update_events += 1
        self.last_update = {
            "kind": "update",
            "step": step,
            "tokens_seen": tokens_seen,
            "probe_losses": self._named(losses),
            "raw_progress": self._named(raw),
            "smoothed_progress": self._named(self.smoothed_progress),
            "progress_distribution": self._named(p_progress),
            "mixed_distribution": self._named(mixed),
            "distribution": self._named(new_probs),
            "fallback": fallback,
            "updated": True,
        }

    def _next_distribution(self) -> np.ndarray:
        return self.current_probs

    # ------------------------------------------------------------------ state
    def _extra_state(self) -> Dict[str, Any]:
        return {
            "current_probs": self.current_probs.copy(),
            "last_probe_losses": None if self.last_probe_losses is None else self.last_probe_losses.copy(),
            "smoothed_progress": self.smoothed_progress.copy(),
            "eval_count": int(self.eval_count),
            "update_events": int(self.update_events),
            "last_update": None if self.last_update is None else dict(self.last_update),
        }

    def _load_extra_state(self, state: Mapping[str, Any]) -> None:
        probs = np.asarray(state["current_probs"], dtype=np.float64)
        validate_distribution(probs, size=self.num_buckets, name="checkpoint adaptive distribution")
        last = state.get("last_probe_losses")
        if last is not None:
            last = np.asarray(last, dtype=np.float64)
            if last.shape != (self.num_buckets,) or not np.all(np.isfinite(last)) or np.any(last < 0):
                raise ValueError("Invalid adaptive sampler last_probe_losses state")
        smoothed = np.asarray(state["smoothed_progress"], dtype=np.float64)
        if smoothed.shape != (self.num_buckets,) or not np.all(np.isfinite(smoothed)):
            raise ValueError("Invalid adaptive sampler smoothed_progress state")
        self.current_probs = probs.copy()
        self.last_probe_losses = None if last is None else last.copy()
        self.smoothed_progress = smoothed.copy()
        self.eval_count = int(state["eval_count"])
        self.update_events = int(state["update_events"])
        self.last_update = None if state.get("last_update") is None else dict(state["last_update"])

    def _extra_stats(self) -> Dict[str, Any]:
        return {
            "sampling": "adaptive_learning_progress",
            "current_distribution": self._named(self.current_probs),
            "progress_smoothing_beta": self.beta,
            "uniform_mix_alpha": self.alpha,
            "probability_floor": self.probability_floor,
            "probability_cap": self.probability_cap,
            "eval_count": int(self.eval_count),
            "update_events": int(self.update_events),
            "last_probe_losses": None if self.last_probe_losses is None else self._named(self.last_probe_losses),
            "smoothed_progress": self._named(self.smoothed_progress),
            "last_update": None if self.last_update is None else dict(self.last_update),
        }
