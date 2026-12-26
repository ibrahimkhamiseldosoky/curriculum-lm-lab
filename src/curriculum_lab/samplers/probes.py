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
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

DEFAULT_MIN_PROBE_BLOCKS_PER_BUCKET = 128
DEFAULT_PROBE_BLOCKS_PER_BUCKET = 128
DEFAULT_PROBE_SEED = 9001

_SHA1_HEX_RE = re.compile(r"^[0-9a-f]{40}$")


def is_sha1_hex(value: object) -> bool:
    """True only for a 40-character lowercase hexadecimal SHA-1 string."""
    return isinstance(value, str) and bool(_SHA1_HEX_RE.fullmatch(value))


def _integer_ids(raw: object, name: str, kind: str) -> np.ndarray:
    """Return a 1-D int64 ID array, rejecting floats, bools and objects.

    Silently casting floats would let e.g. 1.0 pass as block 1 or truncate
    1.5 to block 1, so the dtype is checked before any conversion.
    """
    arr = np.asarray(raw)
    if arr.ndim != 1:
        raise ValueError(f"{kind} '{name}' must be a one-dimensional array of block IDs")
    if arr.size == 0:
        raise ValueError(f"{kind} '{name}' has no block IDs")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"{kind} '{name}' block IDs must be integers (got {arr.dtype}); "
            "non-integer IDs are rejected"
        )
    return arr.astype(np.int64, copy=False)


def validate_probe_sets(
    probe_sets: Mapping[str, Sequence[int]],
    num_train_blocks: int,
    min_blocks_per_bucket: int = 1,
    bucket_candidates: Optional[Mapping[str, Sequence[int]]] = None,
) -> Dict[str, np.ndarray]:
    """Check bucket names, ID dtype/range, duplicates and minimum size.

    If ``bucket_candidates`` is given, each probe set must also be a subset of
    the candidate blocks of the bucket with the same name (probe blocks for
    ``easy`` must come from the frozen ``easy`` bucket, not another bucket).

    Returns a new dict of sorted int64 arrays.
    """
    if not isinstance(probe_sets, Mapping) or len(probe_sets) == 0:
        raise ValueError("probe_sets must be a non-empty dict of bucket -> block IDs")
    num_train_blocks = int(num_train_blocks)
    min_blocks = int(min_blocks_per_bucket)
    if bucket_candidates is not None:
        if not isinstance(bucket_candidates, Mapping):
            raise ValueError("bucket_candidates must be a mapping of bucket -> block IDs")
        missing = sorted(set(probe_sets) - set(bucket_candidates))
        if missing:
            raise ValueError(f"Probe buckets not present in candidate buckets: {missing}")
    seen = np.zeros(num_train_blocks, dtype=bool)
    clean: Dict[str, np.ndarray] = {}
    for name in sorted(probe_sets):
        if not isinstance(name, str) or not name:
            raise ValueError("probe bucket names must be non-empty strings")
        indices = _integer_ids(probe_sets[name], name, kind="Probe bucket")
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
        if bucket_candidates is not None:
            candidates = np.asarray(bucket_candidates[name])
            if candidates.dtype == np.bool_ or not np.issubdtype(candidates.dtype, np.integer):
                raise ValueError(f"Candidate bucket '{name}' block IDs must be integers")
            candidates = candidates.astype(np.int64, copy=False)
            if not np.all(np.isin(indices, candidates)):
                raise ValueError(
                    f"Probe blocks in bucket '{name}' must be drawn from that bucket's candidates"
                )
        seen[indices] = True
        clean[name] = np.sort(indices)
    return clean


def bucket_map_fingerprint(
    bucket_candidates: Mapping[str, Sequence[int]],
    num_train_blocks: int,
) -> str:
    """Stable SHA-1 fingerprint of a valid frozen candidate bucket map.

    The map is validated before hashing:

    1. Bucket names are non-empty strings.
    2. Each bucket is a non-empty one-dimensional integer array.
    3. IDs are in the training split (0 .. num_train_blocks - 1).
    4. No bucket contains duplicate IDs.
    5. No block belongs to more than one bucket.
    6. The buckets partition the training split: every train block belongs to
       exactly one bucket (no missing blocks).

    This identifies the frozen difficulty buckets, independent of which probe
    blocks are selected from them. Record it together with
    ``probe_set_fingerprint`` so both the buckets and the selected probes can
    be compared across arms, runs and seeds.
    """
    if not isinstance(bucket_candidates, Mapping) or len(bucket_candidates) == 0:
        raise ValueError("bucket_candidates must be a non-empty dict of bucket -> block IDs")
    num_train_blocks = int(num_train_blocks)
    if num_train_blocks <= 0:
        raise ValueError("num_train_blocks must be positive")
    seen = np.zeros(num_train_blocks, dtype=bool)
    payload = {}
    for name in sorted(bucket_candidates):
        if not isinstance(name, str) or not name:
            raise ValueError("Bucket names must be non-empty strings")
        if name not in bucket_candidates:
            raise ValueError(f"Bucket '{name}' has no block IDs")
        raw = np.asarray(bucket_candidates[name])
        if raw.ndim != 1:
            raise ValueError(f"Bucket '{name}' must be a one-dimensional array of block IDs")
        if raw.size == 0:
            raise ValueError(f"Bucket '{name}' has no block IDs")
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(f"Bucket '{name}' block IDs must be integers (got {raw.dtype})")
        ids = raw.astype(np.int64, copy=False)
        if int(ids.min()) < 0 or int(ids.max()) >= num_train_blocks:
            raise ValueError(
                f"Bucket '{name}' block IDs must use the training split (0..{num_train_blocks - 1})"
            )
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"Bucket '{name}' contains duplicate block IDs")
        if np.any(seen[ids]):
            raise ValueError(f"Bucket '{name}' overlaps another bucket")
        seen[ids] = True
        payload[name] = [int(i) for i in np.sort(ids)]
    if not np.all(seen):
        missing = int(num_train_blocks - int(seen.sum()))
        raise ValueError(
            f"Bucket map must partition every training block exactly once; "
            f"{missing} of {num_train_blocks} blocks are not in any bucket"
        )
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
    num_train_blocks: int,
) -> Dict[str, np.ndarray]:
    """Pick a fixed random subset of train blocks per bucket.

    The candidate bucket map is validated first (same rules as
    ``bucket_map_fingerprint``). The selection depends only on the bucket
    candidates, ``blocks_per_bucket`` and ``seed`` (a fixed probe seed from the
    config, not the run seed). Call it once while building the frozen bucket
    map; every arm and every run seed then gets the same probe blocks.
    """
    blocks_per_bucket = int(blocks_per_bucket)
    if blocks_per_bucket <= 0:
        raise ValueError("blocks_per_bucket must be positive")
    num_train_blocks = int(num_train_blocks)
    bucket_map_fingerprint(bucket_candidates, num_train_blocks)
    chosen: Dict[str, np.ndarray] = {}
    for bucket_index, name in enumerate(sorted(bucket_candidates)):
        candidates = np.asarray(bucket_candidates[name], dtype=np.int64)
        if candidates.size < blocks_per_bucket:
            raise ValueError(
                f"Bucket '{name}' has only {candidates.size} candidate blocks; "
                f"cannot select {blocks_per_bucket} probe blocks"
            )
        rng = np.random.default_rng([int(seed), bucket_index])
        picked = rng.choice(candidates, size=blocks_per_bucket, replace=False)
        chosen[str(name)] = np.sort(picked.astype(np.int64))
    return validate_probe_sets(chosen, num_train_blocks)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_id_npz(path: Path) -> Dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Difficulty artifact not found: {path}")
    data = np.load(path, allow_pickle=False)
    out = {str(name): data[name] for name in data.files}
    data.close()
    return out


def load_frozen_difficulty(
    num_examples: int,
    difficulty_cfg: Mapping[str, Any],
    probe_cfg: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Load and verify the frozen difficulty buckets and fixed probe sets.

    Checks, in order:

    - the configured files exist, and their SHA-256 matches the frozen metadata
      when the metadata lists file hashes;
    - the candidate buckets are integer arrays that partition every training
      block exactly once, and match the expected candidate-bucket SHA-1;
    - the probe sets are integer arrays, disjoint, inside the training split,
      drawn from their own bucket, and match the expected probe-set SHA-1;
    - when ``probe_cfg`` is given (shared ``probe`` config: ``seed`` and
      ``blocks_per_bucket``), the stored probe sets equal
      ``select_probe_sets(buckets, blocks_per_bucket, seed, num_examples)``.

    Returns the buckets, probe sets, fingerprints and probe parameters. All
    arms must call this with the same shared config and ``num_examples``.
    """
    from ..config import project_path

    if not isinstance(difficulty_cfg, Mapping):
        raise ValueError("A difficulty config mapping with artifact paths is required")
    missing_paths = [k for k in ("buckets_path", "probes_path") if not difficulty_cfg.get(k)]
    if missing_paths:
        raise ValueError(f"difficulty config is missing required path(s): {missing_paths}")
    num_examples = int(num_examples)
    buckets_path = project_path(difficulty_cfg["buckets_path"])
    probes_path = project_path(difficulty_cfg["probes_path"])
    meta: Dict[str, Any] = {}
    meta_path_value = difficulty_cfg.get("meta_path")
    if meta_path_value:
        meta_path = project_path(meta_path_value)
        if not meta_path.exists():
            raise FileNotFoundError(f"Difficulty metadata not found: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    files_meta = (meta.get("files") or {}) if isinstance(meta, dict) else {}
    for key, path in (("buckets", buckets_path), ("probe_sets", probes_path)):
        entry = files_meta.get(key)
        if entry and entry.get("sha256"):
            actual = _sha256_file(path)
            if actual != entry["sha256"]:
                raise ValueError(
                    f"Frozen difficulty file '{key}' SHA-256 mismatch: "
                    f"expected {entry['sha256']}, got {actual} ({path})"
                )

    raw_buckets = _load_id_npz(buckets_path)
    buckets: Dict[str, np.ndarray] = {}
    for name, arr in raw_buckets.items():
        if arr.ndim != 1 or arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"Candidate bucket '{name}' must be a 1-D integer array (got {arr.dtype})")
        buckets[str(name)] = arr.astype(np.int64, copy=True)
    candidate_sha1 = bucket_map_fingerprint(buckets, num_examples)

    raw_probes = _load_id_npz(probes_path)
    probes = validate_probe_sets(raw_probes, num_examples, 1, bucket_candidates=buckets)
    probe_sha1 = probe_set_fingerprint(probes)

    meta_fps = (meta.get("fingerprints") or {}) if isinstance(meta, dict) else {}
    expected_candidate = difficulty_cfg.get("candidate_buckets_sha1") or meta_fps.get("candidate_buckets_sha1")
    if expected_candidate and candidate_sha1 != expected_candidate:
        raise ValueError(
            f"Frozen candidate bucket SHA-1 mismatch: expected {expected_candidate}, got {candidate_sha1}"
        )
    expected_probe = difficulty_cfg.get("probe_sets_sha1") or meta_fps.get("probe_sets_sha1")
    if expected_probe and probe_sha1 != expected_probe:
        raise ValueError(f"Frozen probe set SHA-1 mismatch: expected {expected_probe}, got {probe_sha1}")

    if probe_cfg is None:
        probe_cfg = {}
    probe_seed = int(probe_cfg.get("seed", DEFAULT_PROBE_SEED))
    blocks_per_bucket = int(probe_cfg.get("blocks_per_bucket", DEFAULT_PROBE_BLOCKS_PER_BUCKET))
    if set(probes) != set(buckets):
        raise ValueError(
            f"Probe buckets {sorted(probes)} must match candidate buckets {sorted(buckets)}"
        )
    for name in sorted(probes):
        if probes[name].size != blocks_per_bucket:
            raise ValueError(
                f"Frozen probe set '{name}' has {probes[name].size} blocks, but probe.blocks_per_bucket "
                f"is {blocks_per_bucket}"
            )
    recomputed = select_probe_sets(buckets, blocks_per_bucket, probe_seed, num_examples)
    for name in sorted(probes):
        if not np.array_equal(probes[name], recomputed[name]):
            raise ValueError(
                f"Frozen probe set '{name}' does not match select_probe_sets with "
                f"probe seed {probe_seed} and {blocks_per_bucket} blocks per bucket"
            )
    return {
        "buckets": buckets,
        "probe_sets": probes,
        "candidate_buckets_sha1": candidate_sha1,
        "probe_sets_sha1": probe_sha1,
        "probe_seed": probe_seed,
        "probe_blocks_per_bucket": blocks_per_bucket,
        "meta": meta,
    }
