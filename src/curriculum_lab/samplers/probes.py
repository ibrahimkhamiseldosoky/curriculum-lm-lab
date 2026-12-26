"""Fixed train-only probe sets for the adaptive sampler.

Rules enforced before Stage 4:

- Probe blocks come from the training split only.
- Probe sets are fixed across runs and seeds: selection uses the configured
  probe seed, not the run seed, and the difficulty buckets are frozen.
- Probe blocks are never used for gradient updates. The training loop checks
  every batch and stops if a probe block appears.
- Each bucket must contain at least ``min_blocks_per_bucket`` probe blocks.
- Probe loss is measured by ``evaluation.validation.evaluate`` (eval mode,
  no grad, no dropout, fixed block order), the same way as validation loss.
"""
from __future__ import annotations

import hashlib
import json
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

DEFAULT_MIN_PROBE_BLOCKS_PER_BUCKET = 128
DEFAULT_PROBE_BLOCKS_PER_BUCKET = 128
DEFAULT_PROBE_SEED = 9001


def validate_probe_sets(
    probe_sets: Mapping[str, Sequence[int]],
    num_train_blocks: int,
    min_blocks_per_bucket: int = 1,
) -> Dict[str, np.ndarray]:
    """Check bucket names, ID range, duplicates and minimum size.

    Returns a new dict of sorted int64 arrays.
    """
    if not isinstance(probe_sets, Mapping) or len(probe_sets) == 0:
        raise ValueError("probe_sets must be a non-empty dict of bucket -> block IDs")
    num_train_blocks = int(num_train_blocks)
    min_blocks = int(min_blocks_per_bucket)
    seen = np.zeros(num_train_blocks, dtype=bool)
    clean: Dict[str, np.ndarray] = {}
    for name in sorted(probe_sets):
        if not isinstance(name, str) or not name:
            raise ValueError("probe bucket names must be non-empty strings")
        indices = np.asarray(probe_sets[name], dtype=np.int64)
        if indices.ndim != 1 or indices.size == 0:
            raise ValueError(f"Invalid probe block IDs for bucket '{name}'")
        if int(indices.min()) < 0 or int(indices.max()) >= num_train_blocks:
            raise ValueError(
                f"Probe block IDs for bucket '{name}' must use the training split "
                f"(0..{num_train_blocks - 1})"
            )
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f"Bucket '{name}' contains duplicate probe block IDs")
        if indices.size < min_blocks:
            raise ValueError(
                f"Bucket '{name}' has {indices.size} probe blocks; "
                f"at least {min_blocks} are required for a stable loss estimate"
            )
        overlap = seen[indices]
        if np.any(overlap):
            raise ValueError(f"Probe blocks in bucket '{name}' overlap another bucket")
        seen[indices] = True
        clean[name] = np.sort(indices)
    return clean


def bucket_map_fingerprint(bucket_candidates: Mapping[str, Sequence[int]]) -> str:
    """Stable SHA-1 fingerprint of the candidate train blocks per bucket.

    This identifies the frozen difficulty buckets, independent of which probe
    blocks are selected from them. Record it together with
    ``probe_set_fingerprint`` so both the buckets and the selected probes can
    be compared across arms, runs and seeds.
    """
    if not isinstance(bucket_candidates, Mapping) or len(bucket_candidates) == 0:
        raise ValueError("bucket_candidates must be a non-empty dict of bucket -> block IDs")
    payload = {}
    for name in sorted(bucket_candidates):
        ids = np.unique(np.asarray(bucket_candidates[name], dtype=np.int64))
        payload[str(name)] = [int(i) for i in ids]
    blob = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()


def probe_set_fingerprint(probe_sets: Mapping[str, Sequence[int]]) -> Optional[str]:
    """Stable SHA-1 fingerprint of the probe sets (None when empty)."""
    if not probe_sets:
        return None
    payload = {
        str(name): [int(i) for i in np.sort(np.asarray(probe_sets[name], dtype=np.int64))]
        for name in sorted(probe_sets)
    }
    blob = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()


def select_probe_sets(
    bucket_candidates: Mapping[str, Sequence[int]],
    blocks_per_bucket: int,
    seed: int,
    num_train_blocks: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Pick a fixed random subset of train blocks per bucket.

    The selection depends only on the bucket candidates, ``blocks_per_bucket``
    and ``seed`` (a fixed probe seed from the config, not the run seed). Call it
    once while building the frozen bucket map; every arm and every run seed then
    gets the same probe blocks.
    """
    blocks_per_bucket = int(blocks_per_bucket)
    if blocks_per_bucket <= 0:
        raise ValueError("blocks_per_bucket must be positive")
    if num_train_blocks is None:
        all_ids = [int(i) for ids in bucket_candidates.values() for i in np.asarray(ids)]
        if not all_ids:
            raise ValueError("bucket_candidates is empty")
        num_train_blocks = max(all_ids) + 1
    chosen: Dict[str, np.ndarray] = {}
    for bucket_index, name in enumerate(sorted(bucket_candidates)):
        candidates = np.unique(np.asarray(bucket_candidates[name], dtype=np.int64))
        if candidates.size < blocks_per_bucket:
            raise ValueError(
                f"Bucket '{name}' has only {candidates.size} candidate blocks; "
                f"cannot select {blocks_per_bucket} probe blocks"
            )
        rng = np.random.default_rng([int(seed), bucket_index])
        picked = rng.choice(candidates, size=blocks_per_bucket, replace=False)
        chosen[str(name)] = np.sort(picked.astype(np.int64))
    return validate_probe_sets(chosen, num_train_blocks)
