"""Check the frozen Stage 4 artifacts against their metadata and rules."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from curriculum_lab.samplers.probes import bucket_map_fingerprint, probe_set_fingerprint, validate_probe_sets  # noqa: E402


def main() -> None:
    meta = json.loads((ROOT / "artifacts" / "difficulty_scores" / "difficulty_meta.json").read_text(encoding="utf-8"))
    num_blocks = int(meta["counts"]["blocks"])
    buckets_npz = np.load(ROOT / "artifacts" / "difficulty_scores" / "train_difficulty_buckets.npz")
    probes_npz = np.load(ROOT / "artifacts" / "difficulty_scores" / "train_probe_sets.npz")
    buckets = {name: buckets_npz[name] for name in buckets_npz.files}
    probes = {name: probes_npz[name] for name in probes_npz.files}
    assert len(buckets) == 10
    all_ids = np.concatenate(list(buckets.values()))
    assert len(all_ids) == num_blocks and np.array_equal(np.sort(all_ids), np.arange(num_blocks))
    assert bucket_map_fingerprint(buckets, num_blocks) == meta["fingerprints"]["candidate_buckets_sha1"]
    validate_probe_sets(probes, num_blocks, 128)
    assert all(len(v) == 128 for v in probes.values())
    assert probe_set_fingerprint(probes) == meta["fingerprints"]["probe_sets_sha1"]
    probe_all = np.concatenate(list(probes.values()))
    assert len(np.unique(probe_all)) == 1280
    block_diff = np.load(ROOT / "artifacts" / "difficulty_scores" / "train_block_difficulty.npy")
    story_scores = np.load(ROOT / "artifacts" / "difficulty_scores" / "train_story_scores.npy")
    assert len(block_diff) == num_blocks and len(story_scores) == int(meta["counts"]["stories"])
    assert np.all(np.isfinite(block_diff)) and np.all(np.isfinite(story_scores))
    means = [float(block_diff[buckets[f"bucket_{i:02d}"]].mean()) for i in range(10)]
    assert means == sorted(means), means
    print("buckets: 10 x", len(buckets["bucket_00"]), "blocks, all covered once")
    print("bucket mean block difficulty:", [round(m, 3) for m in means])
    print("probes: 10 x 128, disjoint, fingerprints match metadata")
    print("candidate_buckets_sha1:", meta["fingerprints"]["candidate_buckets_sha1"])
    print("probe_sets_sha1:", meta["fingerprints"]["probe_sets_sha1"])
    print("story score mean/std:", round(float(story_scores.mean()), 4), round(float(story_scores.std()), 4))
    print("block difficulty mean/std:", round(float(block_diff.mean()), 4), round(float(block_diff.std()), 4))


if __name__ == "__main__":
    main()
