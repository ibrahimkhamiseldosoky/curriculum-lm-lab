"""Reproducible Phase 0 verification against the real frozen artifacts.

Checks split isolation, frozen difficulty/probe fingerprints, complete bucket
partition, target-token weighting (position 0 excluded), identical eligible
pools and probe exclusion for all four M4 samplers, and preservation of the
pre-existing baseline pilot run. Prints a JSON record and exits non-zero on any
failed check.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from curriculum_lab.config import load_config, load_yaml  # noqa: E402
from curriculum_lab.data.difficulty import target_story_weights_for_split  # noqa: E402
from curriculum_lab.samplers import build_sampler  # noqa: E402
from curriculum_lab.samplers.probes import (  # noqa: E402
    bucket_map_fingerprint,
    load_frozen_difficulty,
    probe_set_fingerprint,
    validate_probe_sets,
)

ARM_CONFIGS = {
    "A": ROOT / "configs" / "arm_a_random.yaml",
    "B": ROOT / "configs" / "arm_b_easy_to_hard.yaml",
    "C": ROOT / "configs" / "arm_c_hard_to_easy.yaml",
    "D": ROOT / "configs" / "arm_d_adaptive.yaml",
}
BASELINE_DIR = ROOT / "results" / "pilot_A_seed101_1p5M_initfix"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    out: Dict[str, Any] = {}
    packing = json.loads((ROOT / "data" / "manifests" / "packing_manifest.json").read_text(encoding="utf-8"))
    tok_manifest = json.loads((ROOT / "data" / "manifests" / "tokenizer_manifest.json").read_text(encoding="utf-8"))
    meta = json.loads((ROOT / "artifacts" / "difficulty_scores" / "difficulty_meta.json").read_text(encoding="utf-8"))

    # -- data/split isolation and file hashes --
    splits = packing["splits"]
    split_out: Dict[str, Any] = {}
    for name in ("train", "validation", "test"):
        s = splits[name]
        p = ROOT / "data" / "processed" / f"{name}_blocks.bin"
        actual = sha256_file(p)
        assert actual == s["blocks_sha256"], (name, actual, s["blocks_sha256"])
        assert p.stat().st_size == int(s["num_blocks"]) * int(s["block_len"]) * 2
        split_out[name] = {
            "num_blocks": int(s["num_blocks"]),
            "blocks_sha256": actual,
        }
    assert len({v["blocks_sha256"] for v in split_out.values()}) == 3
    tok_json = ROOT / "artifacts" / "tokenizers" / tok_manifest["name"] / "tokenizer.json"
    tok_sha = sha256_file(tok_json)
    assert tok_sha == tok_manifest["tokenizer_sha256"]
    assert tok_manifest["trained_on_split"] == "train"
    out["data_splits"] = split_out
    out["tokenizer"] = {
        "name": tok_manifest["name"],
        "trained_on_split": tok_manifest["trained_on_split"],
        "tokenizer_json_sha256": tok_sha,
    }

    # -- frozen difficulty buckets and probes --
    num_blocks = int(splits["train"]["num_blocks"])
    num_val = int(splits["validation"]["num_blocks"])
    num_test = int(splits["test"]["num_blocks"])
    buckets_npz = np.load(ROOT / "artifacts" / "difficulty_scores" / "train_difficulty_buckets.npz")
    buckets = {n: buckets_npz[n] for n in buckets_npz.files}
    all_ids = np.concatenate(list(buckets.values()))
    assert len(all_ids) == num_blocks and np.array_equal(np.sort(all_ids), np.arange(num_blocks))
    candidate_sha1 = bucket_map_fingerprint(buckets, num_blocks)
    probes_npz = np.load(ROOT / "artifacts" / "difficulty_scores" / "train_probe_sets.npz")
    probes = validate_probe_sets({n: probes_npz[n] for n in probes_npz.files}, num_blocks, 128, bucket_candidates=buckets)
    probe_sha1 = probe_set_fingerprint(probes)
    assert candidate_sha1 == meta["fingerprints"]["candidate_buckets_sha1"]
    assert probe_sha1 == meta["fingerprints"]["probe_sets_sha1"]
    # Budget/context consistency and train-only probe IDs are structurally
    # separated: IDs index the train split only (0..num_blocks-1).
    assert num_blocks != num_val and num_blocks != num_test
    probe_flat = np.concatenate(list(probes.values()))
    assert len(np.unique(probe_flat)) == len(probe_flat) == 1280
    assert int(probe_flat.min()) >= 0 and int(probe_flat.max()) < num_blocks
    out["difficulty"] = {
        "buckets": {n: int(len(v)) for n, v in sorted(buckets.items())},
        "candidate_buckets_sha1": candidate_sha1,
        "probe_sets_sha1": probe_sha1,
        "probe_blocks": {n: int(len(v)) for n, v in sorted(probes.items())},
        "probe_ids_train_only_range": [int(probe_flat.min()), int(probe_flat.max())],
        "block_difficulty_npz_files": {
            "meta_sha256": sha256_file(ROOT / "artifacts" / "difficulty_scores" / "difficulty_meta.json"),
            "buckets_sha256": sha256_file(ROOT / "artifacts" / "difficulty_scores" / "train_difficulty_buckets.npz"),
            "probes_sha256": sha256_file(ROOT / "artifacts" / "difficulty_scores" / "train_probe_sets.npz"),
        },
    }

    # -- target-token weights sum to 512 on every block of every split (position 0 excluded) --
    weights_out: Dict[str, Any] = {}
    for split, split_dir in (("train", "processed"), ("validation", "processed"), ("test", "processed")):
        w = target_story_weights_for_split(ROOT / "data" / split_dir, split)
        per_block = np.add.reduceat(w["target_tokens"].astype(np.int64), w["ptr"][:-1])
        expected_n = int(splits[split]["num_blocks"])
        assert len(per_block) == expected_n
        assert int(per_block.min()) == 512 and int(per_block.max()) == 512
        assert int(w["target_tokens"].min()) > 0  # zero-weight (position-0 only) overlaps are dropped
        weights_out[split] = {
            "blocks": int(expected_n),
            "min_target_weight_sum": int(per_block.min()),
            "max_target_weight_sum": int(per_block.max()),
        }
    out["target_token_weights"] = weights_out

    # -- all four samplers share eligible pool/probes and exclude probes --
    training_cfg = load_yaml(ROOT / "configs" / "training.yaml")
    probe_cfg = training_cfg["probe"]
    difficulty_cfg = training_cfg["difficulty"]
    loaded = load_frozen_difficulty(num_blocks, difficulty_cfg, probe_cfg)
    probe_mask = np.zeros(num_blocks, dtype=bool)
    for ids in loaded["probe_sets"].values():
        probe_mask[ids] = True
    sampler_out: Dict[str, Any] = {}
    eligible_sizes = None
    first_streams = {}
    for arm, config_path in ARM_CONFIGS.items():
        cfg = load_config(config_path)
        sampler = build_sampler(
            cfg["sampler"],
            num_examples=num_blocks,
            seed=int(cfg["training"]["seed"]),
            probe_cfg=cfg["training"].get("probe") or probe_cfg,
            difficulty_cfg=cfg["training"].get("difficulty") or difficulty_cfg,
        )
        sampler.on_train_start(total_steps=1525, tokens_per_step=16384, context_length=512)
        stats = sampler.stats()
        stream = sampler.next_ids(128)
        assert not bool(probe_mask[stream].any()), arm
        assert stats["candidate_buckets_sha1"] == candidate_sha1
        assert stats["probe_sets_sha1"] == probe_sha1
        assert stats["num_probe_blocks"] == 1280
        assert stats["num_eligible_blocks"] == num_blocks - 1280
        sizes = stats["eligible_bucket_sizes"]
        if eligible_sizes is None:
            eligible_sizes = sizes
        else:
            assert sizes == eligible_sizes
        first_streams[arm] = sampler.stats()["config"]
        sampler_out[arm] = {
            "sampler_type": cfg["sampler"]["type"],
            "num_eligible_blocks": int(stats["num_eligible_blocks"]),
            "eligible_bucket_sizes": sizes,
            "candidate_buckets_sha1": stats["candidate_buckets_sha1"],
            "probe_sets_sha1": stats["probe_sets_sha1"],
            "sample_128_excluded_probes": True,
        }
    out["samplers"] = sampler_out

    # -- baseline artifact preserved --
    summary_path = BASELINE_DIR / "summary.json"
    assert summary_path.is_file() and (BASELINE_DIR / "checkpoints" / "final.pt").is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["status"] == "completed" and summary["step"] == 91
    assert summary["tokens_seen"] == 1_490_944
    assert abs(summary["final_validation_loss"] - 4.60366427898407) < 1e-12
    assert abs(summary["final_test_loss"] - 4.616066046059132) < 1e-12
    out["baseline_artifact"] = {
        "run_dir": str(BASELINE_DIR.relative_to(ROOT)),
        "summary_sha256": sha256_file(summary_path),
        "final_validation_loss": summary["final_validation_loss"],
        "final_test_loss": summary["final_test_loss"],
        "step": summary["step"],
        "tokens_seen": summary["tokens_seen"],
        "preserved": True,
    }

    print(json.dumps({"phase0_verification": "PASS", **out}, indent=2))


if __name__ == "__main__":
    main()
