"""Shared exposure tracking for bucket samplers.

Tracks both actual sampled block IDs and the intended bucket distribution per
draw, so every arm reports and checkpoints the same exposure statistics and the
numbers can be audited against the sampled IDs.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np

from .probabilities import validate_distribution


class BucketExposureTracker:
    """Exposure and intended-vs-actual bucket statistics for one sampler.

    Counts cover the complete training block space (length ``num_examples``),
    but reported fractions/means are over the eligible pool (blocks in a
    difficulty bucket that are not fixed probe blocks). Probe blocks can never
    be recorded.
    """

    def __init__(
        self,
        num_examples: int,
        bucket_names: Sequence[str],
        bucket_of_block: np.ndarray,
        eligible_mask: Optional[np.ndarray] = None,
    ):
        self.num_examples = int(num_examples)
        if self.num_examples <= 0:
            raise ValueError("num_examples must be positive")
        names = [str(n) for n in bucket_names]
        if not names or len(set(names)) != len(names):
            raise ValueError("bucket_names must be non-empty and unique")
        self.bucket_names = sorted(names)
        if len(self.bucket_names) != len(names):
            raise ValueError("bucket_names must be unique")
        name_to_index = {n: i for i, n in enumerate(self.bucket_names)}
        # Callers pass names in the canonical sorted order already; accept
        # arbitrary order by mapping through sorted names only if needed.
        if [str(n) for n in bucket_names] != self.bucket_names:
            raise ValueError("bucket_names must be sorted")
        bob = np.asarray(bucket_of_block)
        if bob.ndim != 1 or len(bob) != self.num_examples:
            raise ValueError("bucket_of_block must have length num_examples")
        if bob.dtype == np.bool_ or not np.issubdtype(bob.dtype, np.integer):
            raise ValueError("bucket_of_block must be integers")
        bob = bob.astype(np.int64, copy=True)
        if bob.size and (int(bob.min()) < 0 or int(bob.max()) >= len(self.bucket_names)):
            raise ValueError("bucket_of_block entries must be valid bucket indices")
        self.bucket_of_block = bob
        if eligible_mask is None:
            eligible = np.ones(self.num_examples, dtype=bool)
        else:
            eligible = np.asarray(eligible_mask)
            if eligible.ndim != 1 or len(eligible) != self.num_examples or eligible.dtype != np.bool_:
                raise ValueError("eligible_mask must be a boolean array of length num_examples")
            eligible = eligible.copy()
        self.eligible_mask = eligible
        self.num_eligible = int(eligible.sum())
        if self.num_eligible <= 0:
            raise ValueError("At least one eligible block is required")
        self.counts = np.zeros(self.num_examples, dtype=np.int64)
        self.bucket_draws = np.zeros(len(self.bucket_names), dtype=np.int64)
        self.intended_mass = np.zeros(len(self.bucket_names), dtype=np.float64)
        self.total_draws = 0
        # Sanity check name lookup used by load_state_dict diagnostics.
        self._name_to_index = name_to_index

    def record(self, ids: Iterable[int], intended_probs: Iterable[float]) -> None:
        arr = np.asarray(ids)
        if arr.ndim != 1:
            raise ValueError("Sampled IDs must be one-dimensional")
        if arr.size == 0:
            return
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError("Sampled IDs must be integers")
        arr = arr.astype(np.int64, copy=False)
        if int(arr.min()) < 0 or int(arr.max()) >= self.num_examples:
            raise ValueError("Sampled ID out of range for exposure tracker")
        if not np.all(self.eligible_mask[arr]):
            raise ValueError("Probe/ineligible block ID passed to exposure tracker")
        probs = validate_distribution(intended_probs, size=len(self.bucket_names))
        n = int(arr.size)
        np.add.at(self.counts, arr, 1)
        bucket_ids = self.bucket_of_block[arr]
        np.add.at(self.bucket_draws, bucket_ids, 1)
        self.intended_mass += float(n) * probs
        self.total_draws += n

    def summary(self) -> Dict[str, Any]:
        counts = self.counts
        eligible_counts = counts[self.eligible_mask]
        total = int(self.total_draws)
        n_elig = self.num_eligible
        names = self.bucket_names
        if total == 0:
            uniform = np.full(len(names), 1.0 / len(names), dtype=np.float64)
            return {
                "scope": "eligible_blocks",
                "num_examples_total": self.num_examples,
                "eligible_blocks": n_elig,
                "total_block_draws": 0,
                "total_draws": 0,
                "draws_per_bucket": {name: 0 for name in names},
                "actual_bucket_distribution": {name: 0.0 for name in names},
                "intended_bucket_distribution": {name: 0.0 for name in names},
                "intended_minus_actual_abs": {name: 0.0 for name in names},
                "l1_bucket_distribution_error": 0.0,
                "max_bucket_distribution_error": 0.0,
                "unique_blocks_sampled": 0,
                "unique_examples_seen": 0,
                "fraction_examples_seen": 0.0,
                "repeat_draws": 0,
                "repeat_rate": 0.0,
                "never_seen_fraction": 1.0,
                "examples_seen_once": 0,
                "examples_never_seen": n_elig,
                "exposure_entropy_nats": 0.0,
                "max_exposure": 0,
                "min_exposure": 0,
                "mean_exposure": 0.0,
                "max_over_mean_exposure": 0.0,
                "bucket_exposure_entropy_nats": 0.0,
                "current_uniform_bucket_distribution": {name: float(p) for name, p in zip(names, uniform)},
            }
        seen = eligible_counts > 0
        n_unique = int(seen.sum())
        freq = eligible_counts[seen].astype(np.float64) / float(total)
        entropy = float(-(freq * np.log(freq)).sum())
        actual = self.bucket_draws.astype(np.float64) / float(total)
        intended = self.intended_mass / float(total)
        intended = intended / float(intended.sum()) if intended.sum() > 0 else actual
        diff = intended - actual
        nz_bucket = actual[actual > 0]
        bucket_entropy = float(-(nz_bucket * np.log(nz_bucket)).sum())
        max_exposure = int(eligible_counts.max())
        min_exposure = int(eligible_counts.min())
        mean_exposure = float(total) / float(n_elig)
        return {
            "scope": "eligible_blocks",
            "num_examples_total": self.num_examples,
            "eligible_blocks": n_elig,
            "total_block_draws": total,
            "total_draws": total,
            "draws_per_bucket": {name: int(self.bucket_draws[i]) for i, name in enumerate(names)},
            "actual_bucket_distribution": {name: float(actual[i]) for i, name in enumerate(names)},
            "intended_bucket_distribution": {name: float(intended[i]) for i, name in enumerate(names)},
            "intended_minus_actual_abs": {name: float(abs(diff[i])) for i, name in enumerate(names)},
            "l1_bucket_distribution_error": float(np.abs(diff).sum()),
            "max_bucket_distribution_error": float(np.abs(diff).max()),
            "unique_blocks_sampled": n_unique,
            "unique_examples_seen": n_unique,
            "fraction_examples_seen": float(n_unique) / float(n_elig),
            "repeat_draws": int(total - n_unique),
            "repeat_rate": float(total - n_unique) / float(total),
            "never_seen_fraction": 1.0 - float(n_unique) / float(n_elig),
            "examples_seen_once": int((eligible_counts == 1).sum()),
            "examples_never_seen": int((eligible_counts == 0).sum()),
            "exposure_entropy_nats": entropy,
            "max_exposure": max_exposure,
            "min_exposure": min_exposure,
            "mean_exposure": mean_exposure,
            "max_over_mean_exposure": float(max_exposure / mean_exposure) if mean_exposure > 0 else 0.0,
            "bucket_exposure_entropy_nats": bucket_entropy,
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "bucket_names": list(self.bucket_names),
            "num_examples": self.num_examples,
            "counts": self.counts.copy(),
            "bucket_draws": self.bucket_draws.copy(),
            "intended_mass": self.intended_mass.copy(),
            "total_draws": int(self.total_draws),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if int(state["num_examples"]) != self.num_examples:
            raise ValueError("Exposure tracker num_examples mismatch")
        if [str(n) for n in state["bucket_names"]] != self.bucket_names:
            raise ValueError("Exposure tracker bucket names mismatch")
        counts = np.asarray(state["counts"])
        if counts.shape != (self.num_examples,) or counts.dtype == np.bool_ or not np.issubdtype(counts.dtype, np.integer):
            raise ValueError("Exposure tracker counts state is invalid")
        counts = counts.astype(np.int64, copy=True)
        if np.any(counts < 0):
            raise ValueError("Exposure tracker counts must be non-negative")
        if np.any(counts[~self.eligible_mask] != 0):
            raise ValueError("Exposure tracker state has draws of ineligible/probe blocks")
        bucket_draws = np.asarray(state["bucket_draws"], dtype=np.int64).copy()
        intended_mass = np.asarray(state["intended_mass"], dtype=np.float64).copy()
        k = len(self.bucket_names)
        if bucket_draws.shape != (k,) or intended_mass.shape != (k,):
            raise ValueError("Exposure tracker bucket state shape mismatch")
        if not np.all(np.isfinite(intended_mass)) or np.any(intended_mass < 0):
            raise ValueError("Exposure tracker intended mass is invalid")
        total = int(state["total_draws"])
        if total < 0 or int(counts.sum()) != total or int(bucket_draws.sum()) != total:
            raise ValueError("Exposure tracker state totals are inconsistent")
        self.counts = counts
        self.bucket_draws = bucket_draws
        self.intended_mass = intended_mass
        self.total_draws = total
