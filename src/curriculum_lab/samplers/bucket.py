"""Shared bucket-sampling base for curriculum and adaptive arms.

All four M4 samplers use the same frozen training-only buckets, the same
eligible pool (all train blocks except the fixed probe blocks), the same
exposure accounting and the same checkpoint state format. Subclasses only
choose the bucket probability distribution.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from .base import Sampler
from .exposure import BucketExposureTracker
from .probes import (
    bucket_map_fingerprint,
    load_frozen_difficulty,
    probe_set_fingerprint,
    select_probe_sets,
    validate_probe_sets,
)
from .probabilities import validate_distribution


class BucketSamplerBase(Sampler):
    sampler_type = "bucket"

    def __init__(
        self,
        num_examples: int,
        seed: int,
        config: Optional[Mapping[str, Any]] = None,
        probe_cfg: Optional[Mapping[str, Any]] = None,
        difficulty_cfg: Optional[Mapping[str, Any]] = None,
        buckets: Optional[Mapping[str, Sequence[int]]] = None,
        probes: Optional[Mapping[str, Sequence[int]]] = None,
        probe_seed: Optional[int] = None,
        probe_blocks_per_bucket: Optional[int] = None,
    ):
        super().__init__(num_examples, seed)
        self.config: Dict[str, Any] = dict(config or {})
        if buckets is None or probes is None:
            if difficulty_cfg is None:
                raise ValueError(
                    f"{type(self).__name__} needs the frozen difficulty config "
                    "(training.difficulty) or explicit buckets/probes for tests"
                )
            loaded = load_frozen_difficulty(num_examples, difficulty_cfg, probe_cfg)
            bucket_src = loaded["buckets"]
            probe_src = loaded["probe_sets"]
            self.candidate_buckets_sha1 = loaded["candidate_buckets_sha1"]
            self.probe_sets_sha1 = loaded["probe_sets_sha1"]
            self.probe_seed = int(loaded["probe_seed"])
            self.probe_blocks_per_bucket = int(loaded["probe_blocks_per_bucket"])
        else:
            if probe_seed is None:
                probe_seed = (probe_cfg or {}).get("seed")
            if probe_blocks_per_bucket is None:
                probe_blocks_per_bucket = (probe_cfg or {}).get("blocks_per_bucket")
            if probe_seed is None or probe_blocks_per_bucket is None:
                raise ValueError("probe_seed and probe_blocks_per_bucket are required with explicit buckets/probes")
            self.probe_seed = int(probe_seed)
            self.probe_blocks_per_bucket = int(probe_blocks_per_bucket)
            if self.probe_blocks_per_bucket <= 0:
                raise ValueError("probe_blocks_per_bucket must be positive")
            bucket_src = {
                str(k): np.asarray(v) for k, v in buckets.items()
            }
            self.candidate_buckets_sha1 = bucket_map_fingerprint(bucket_src, num_examples)
            probe_src = validate_probe_sets(
                probes, num_examples, 1, bucket_candidates=bucket_src
            )
            if set(probe_src) != set(bucket_src):
                raise ValueError(
                    f"Probe buckets {sorted(probe_src)} must match candidate buckets {sorted(bucket_src)}"
                )
            for name in sorted(probe_src):
                if probe_src[name].size != self.probe_blocks_per_bucket:
                    raise ValueError(
                        f"Probe bucket '{name}' has {probe_src[name].size} blocks; "
                        f"expected {self.probe_blocks_per_bucket}"
                    )
            recomputed = select_probe_sets(
                bucket_src, self.probe_blocks_per_bucket, self.probe_seed, num_examples
            )
            for name in sorted(probe_src):
                if not np.array_equal(probe_src[name], recomputed[name]):
                    raise ValueError(
                        f"Probe bucket '{name}' does not match select_probe_sets for the "
                        "configured probe seed and count"
                    )
            self.probe_sets_sha1 = probe_set_fingerprint(probe_src)

        if not bucket_src:
            raise ValueError("At least one difficulty bucket is required")
        self.bucket_names = sorted(str(k) for k in bucket_src)
        self.num_buckets = len(self.bucket_names)
        self.buckets: Dict[str, np.ndarray] = {
            name: np.sort(np.asarray(bucket_src[name], dtype=np.int64)) for name in self.bucket_names
        }
        # validate_probe_sets/bucket_map_fingerprint already checked the arrays;
        # keep the validated probe mapping keyed by the same bucket names.
        self.probe_sets_fixed: Dict[str, np.ndarray] = {
            name: np.sort(np.asarray(probe_src[name], dtype=np.int64)) for name in self.bucket_names
        }
        self.probe_mask = np.zeros(self.num_examples, dtype=bool)
        for ids in self.probe_sets_fixed.values():
            self.probe_mask[ids] = True

        self.bucket_of_block = np.full(self.num_examples, -1, dtype=np.int32)
        for idx, name in enumerate(self.bucket_names):
            self.bucket_of_block[self.buckets[name]] = idx
        if np.any(self.bucket_of_block < 0):
            raise ValueError("Difficulty buckets do not partition every training block")
        self.eligible_buckets = []
        for name in self.bucket_names:
            ids = self.buckets[name]
            eligible = ids[~self.probe_mask[ids]]
            if eligible.size == 0:
                raise ValueError(f"Bucket '{name}' has no eligible blocks after excluding probes")
            self.eligible_buckets.append(eligible.astype(np.int64, copy=True))
        self.eligible_counts = np.array([len(x) for x in self.eligible_buckets], dtype=np.int64)
        self.eligible_mask = ~self.probe_mask
        self.num_eligible = int(self.eligible_counts.sum())
        if self.num_eligible != int(self.eligible_mask.sum()):
            raise RuntimeError("Eligible block count mismatch")
        self.uniform_eligible_probs = self.eligible_counts.astype(np.float64) / float(self.num_eligible)
        self.exposure = BucketExposureTracker(
            self.num_examples, self.bucket_names, self.bucket_of_block, self.eligible_mask
        )
        self.rng = np.random.default_rng(self.seed)
        self.examples_returned = 0
        self.total_draws_planned: Optional[int] = None

    # ------------------------------------------------------------------ interface
    def probe_sets(self) -> Dict[str, np.ndarray]:
        return {name: self.probe_sets_fixed[name].copy() for name in self.bucket_names}

    def probe_info(self) -> Dict[str, Any]:
        return {
            "seed": self.probe_seed,
            "blocks_per_bucket": self.probe_blocks_per_bucket,
            "candidate_buckets_sha1": self.candidate_buckets_sha1,
            "probe_sets_sha1": self.probe_sets_sha1,
        }

    def on_train_start(self, total_steps: int, tokens_per_step: int, context_length: int) -> None:
        total_steps = int(total_steps)
        tokens_per_step = int(tokens_per_step)
        context_length = int(context_length)
        if total_steps <= 0 or tokens_per_step <= 0 or context_length <= 0:
            raise ValueError("total_steps, tokens_per_step and context_length must be positive")
        if tokens_per_step % context_length != 0:
            raise ValueError("tokens_per_step must be a whole number of context_length blocks")
        self.total_draws_planned = total_steps * (tokens_per_step // context_length)

    # ------------------------------------------------------------------ sampling
    def _next_distribution(self) -> np.ndarray:
        raise NotImplementedError

    def next_ids(self, n: int) -> np.ndarray:
        if isinstance(n, bool) or int(n) != n or int(n) < 0:
            raise ValueError("n must be a non-negative integer")
        n = int(n)
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        probs = validate_distribution(
            self._next_distribution(), size=self.num_buckets, name="bucket distribution"
        )
        probs = probs / float(probs.sum())
        counts = self.rng.multinomial(n, probs)
        parts = []
        for idx in range(self.num_buckets):
            c = int(counts[idx])
            if c <= 0:
                continue
            eligible = self.eligible_buckets[idx]
            picks = self.rng.integers(0, eligible.size, size=c)
            parts.append(eligible[picks])
        if not parts:
            raise RuntimeError("Multinomial sampling returned no draws")
        ids = np.concatenate(parts).astype(np.int64, copy=False)
        if ids.size != n:
            raise RuntimeError(f"Sampled {ids.size} IDs; expected {n}")
        # Shuffle within the batch so bucket grouping is not systematic.
        ids = ids[self.rng.permutation(n)]
        self.examples_returned += n
        self.exposure.record(ids, probs)
        return ids

    # ------------------------------------------------------------------ state
    def _extra_state(self) -> Dict[str, Any]:
        return {}

    def _load_extra_state(self, state: Mapping[str, Any]) -> None:
        return None

    def state_dict(self) -> Dict[str, Any]:
        return {
            "type": self.sampler_type,
            "version": 1,
            "num_examples": self.num_examples,
            "seed": self.seed,
            "config": dict(self.config),
            "candidate_buckets_sha1": self.candidate_buckets_sha1,
            "probe_sets_sha1": self.probe_sets_sha1,
            "probe_seed": self.probe_seed,
            "probe_blocks_per_bucket": self.probe_blocks_per_bucket,
            "rng_state": self.rng.bit_generator.state,
            "examples_returned": int(self.examples_returned),
            "total_draws_planned": self.total_draws_planned,
            "exposure": self.exposure.state_dict(),
            **self._extra_state(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, Mapping):
            raise ValueError("Sampler state must be a mapping")
        if state.get("type") != self.sampler_type:
            raise ValueError(
                f"Wrong sampler state type: {state.get('type')!r} != {self.sampler_type!r}"
            )
        if int(state["num_examples"]) != self.num_examples:
            raise ValueError("Sampler state num_examples mismatch")
        if int(state["seed"]) != self.seed:
            raise ValueError(f"Sampler state seed mismatch: {state['seed']} != {self.seed}")
        if state.get("candidate_buckets_sha1") != self.candidate_buckets_sha1:
            raise ValueError("Sampler state candidate bucket fingerprint mismatch")
        if state.get("probe_sets_sha1") != self.probe_sets_sha1:
            raise ValueError("Sampler state probe set fingerprint mismatch")
        if int(state["probe_seed"]) != self.probe_seed:
            raise ValueError("Sampler state probe seed mismatch")
        if int(state["probe_blocks_per_bucket"]) != self.probe_blocks_per_bucket:
            raise ValueError("Sampler state probe block count mismatch")
        if dict(state.get("config", {})) != dict(self.config):
            raise ValueError("Sampler state configuration mismatch")
        planned = state.get("total_draws_planned")
        if planned is not None and self.total_draws_planned is not None and int(planned) != self.total_draws_planned:
            raise ValueError(
                f"Sampler state schedule horizon mismatch: {planned} != {self.total_draws_planned}"
            )
        self.rng.bit_generator.state = state["rng_state"]
        self.examples_returned = int(state["examples_returned"])
        self.total_draws_planned = None if planned is None else int(planned)
        self.exposure.load_state_dict(state["exposure"])
        self._load_extra_state(state)

    # ------------------------------------------------------------------ stats
    def _extra_stats(self) -> Dict[str, Any]:
        return {}

    def stats(self) -> Dict[str, Any]:
        return {
            "type": self.sampler_type,
            "seed": self.seed,
            "num_examples": self.num_examples,
            "num_eligible_blocks": self.num_eligible,
            "num_probe_blocks": int(self.probe_mask.sum()),
            "bucket_names": list(self.bucket_names),
            "bucket_sizes": {name: int(len(self.buckets[name])) for name in self.bucket_names},
            "eligible_bucket_sizes": {
                name: int(self.eligible_counts[i]) for i, name in enumerate(self.bucket_names)
            },
            "probe_seed": self.probe_seed,
            "probe_blocks_per_bucket": self.probe_blocks_per_bucket,
            "candidate_buckets_sha1": self.candidate_buckets_sha1,
            "probe_sets_sha1": self.probe_sets_sha1,
            "examples_returned": int(self.examples_returned),
            "total_draws_planned": self.total_draws_planned,
            "exposure": self.exposure.summary(),
            "uniform_eligible_bucket_distribution": {
                name: float(self.uniform_eligible_probs[i]) for i, name in enumerate(self.bucket_names)
            },
            "config": dict(self.config),
            **self._extra_stats(),
        }
