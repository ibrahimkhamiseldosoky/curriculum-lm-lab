"""Stage 4: score train stories with the frozen reference model and build
difficulty buckets.

Outputs in artifacts/difficulty_scores/:
    train_story_scores.npy        float32, mean NLL per scored token, story order
    train_block_difficulty.npy    float32, target-token-weighted block difficulty
    train_difficulty_buckets.npz  10 candidate bucket maps (bucket_00..bucket_09)
    train_probe_sets.npz          fixed 128-block probe set per bucket
    difficulty_meta.json          definition, statistics, SHA-1 fingerprints, hashes

Only the train split is scored. Validation and test data are never used for
difficulty calibration.

Example:
    python scripts/score_difficulty.py
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from curriculum_lab.config import ROOT, load_config, load_yaml, resolve_paths  # noqa: E402
from curriculum_lab.data.difficulty import (  # noqa: E402
    block_difficulty_from_story_scores,
    target_story_weights_for_split,
)
from curriculum_lab.data.download import sha256_file  # noqa: E402
from curriculum_lab.data.scoring import assign_difficulty_buckets, score_stories_mean_nll  # noqa: E402
from curriculum_lab.model.transformer import GPT, GPTConfig  # noqa: E402
from curriculum_lab.samplers.probes import (  # noqa: E402
    bucket_map_fingerprint,
    probe_set_fingerprint,
    select_probe_sets,
)


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"[score] requested device '{requested}' but CUDA is not available; using cpu")
        return torch.device("cpu")
    return torch.device(requested)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score train story difficulty and build buckets")
    parser.add_argument("--reference-dir", default=str(ROOT / "artifacts" / "reference_model"))
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts" / "difficulty_scores"))
    parser.add_argument("--batch-size", type=int, default=48, help="max padded rows per forward pass")
    parser.add_argument("--bucket-count", type=int, default=10)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    ref_dir = Path(args.reference_dir)
    out_dir = Path(args.out_dir)
    meta_path = out_dir / "difficulty_meta.json"
    if meta_path.exists():
        raise SystemExit(
            f"{meta_path} already exists. Difficulty scores are frozen; pass a new --out-dir."
        )
    ref_meta_path = ref_dir / "reference_model_meta.json"
    ref_model_path = ref_dir / "reference_model.pt"
    if not ref_meta_path.exists() or not ref_model_path.exists():
        raise SystemExit(
            f"Missing frozen reference model in {ref_dir}. Run scripts/train_reference.py first."
        )
    ref_meta = json.loads(ref_meta_path.read_text(encoding="utf-8"))
    if sha256_file(ref_model_path) != ref_meta["files"]["model_sha256"]:
        raise SystemExit("Reference model SHA-256 does not match its metadata")

    cfg = load_config(ROOT / "configs" / "arm_a_shuffled.yaml")
    paths = resolve_paths(cfg)
    processed_dir = paths["processed_dir"]
    train_meta = json.loads((processed_dir / "train_blocks_meta.json").read_text(encoding="utf-8"))
    num_blocks = int(train_meta["num_blocks"])
    offsets = np.load(processed_dir / "train_stories.npy")
    n_stories = int(len(offsets) - 1)
    n_tokens = int(offsets[-1])
    tokens = np.memmap(processed_dir / "train_tokens.bin", dtype=np.uint16, mode="r", shape=(n_tokens,))
    if n_stories != int(train_meta["num_stories"]):
        raise SystemExit("Story count mismatch between train_stories.npy and train blocks meta")

    tok_cfg = json.loads(
        (paths["tokenizer_dir"] / cfg["data"]["tokenizer"]["name"] / "tokenizer_config.json").read_text(
            encoding="utf-8"
        )
    )
    if int(tok_cfg["vocab_size"]) != int(ref_meta["model_config"]["vocab_size"]):
        raise SystemExit("Reference model vocab size does not match the tokenizer")

    device = resolve_device(args.device or str(ref_meta["device"]))
    model_cfg = GPTConfig.from_dict(ref_meta["model_config"])
    model = GPT(model_cfg)
    ckpt = torch.load(str(ref_model_path), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    precision = str(ref_meta["precision"])
    if device.type != "cuda":
        precision = "fp32"
    use_amp = precision in ("fp16", "bf16")
    amp_dtype = torch.float16 if precision == "fp16" else torch.bfloat16

    def autocast_ctx():
        return torch.autocast(
            device_type="cuda" if device.type == "cuda" else "cpu",
            dtype=amp_dtype,
            enabled=use_amp,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(
        f"[score] scoring {n_stories:,} train stories ({n_tokens:,} tokens) with the frozen "
        f"reference model on {device} ({precision})",
        flush=True,
    )

    def progress(done: int, total: int) -> None:
        elapsed = time.perf_counter() - t0
        print(
            f"[score] {done:,}/{total:,} stories ({100.0 * done / total:.1f}%), "
            f"rate {done / max(elapsed, 1e-9):,.0f} stories/s, elapsed {elapsed / 60.0:.1f} min",
            flush=True,
        )

    story_scores = score_stories_mean_nll(
        model,
        tokens,
        offsets,
        device,
        batch_size=int(args.batch_size),
        autocast_ctx=autocast_ctx,
        progress=progress,
    )
    scoring_time_s = time.perf_counter() - t0
    if not np.all(np.isfinite(story_scores)):
        raise SystemExit("Story scores contain non-finite values")
    if len(story_scores) != n_stories:
        raise SystemExit("Story score count mismatch")
    print(
        f"[score] story scoring done in {scoring_time_s / 60.0:.1f} min; "
        f"mean {story_scores.mean():.4f}, min {story_scores.min():.4f}, max {story_scores.max():.4f}",
        flush=True,
    )

    # Story scores -> target-token-weighted block difficulty.
    weights = target_story_weights_for_split(processed_dir, "train")
    ptr = weights["ptr"]
    block_difficulty = block_difficulty_from_story_scores(
        story_scores, ptr, weights["story_ids"], weights["target_tokens"], num_blocks
    )
    if len(block_difficulty) != num_blocks or not np.all(np.isfinite(block_difficulty)):
        raise SystemExit("Invalid block difficulty array")
    target_sums = np.add.reduceat(weights["target_tokens"].astype(np.int64), ptr[:-1])
    if np.any(target_sums != int(model_cfg.context_length)):
        raise SystemExit("Target weights do not sum to context_length for every block")

    # Ten equal-count difficulty buckets over train blocks (bucket_00 = easiest).
    buckets = assign_difficulty_buckets(block_difficulty, int(args.bucket_count))
    candidate_sha1 = bucket_map_fingerprint(buckets, num_blocks)
    train_cfg = load_yaml(ROOT / "configs" / "training.yaml")
    probe_cfg = train_cfg.get("probe") or {}
    probe_seed = int(probe_cfg["seed"])
    probe_blocks_per_bucket = int(probe_cfg["blocks_per_bucket"])
    probe_sets = select_probe_sets(buckets, probe_blocks_per_bucket, probe_seed, num_blocks)
    probe_sha1 = probe_set_fingerprint(probe_sets)

    story_scores_path = out_dir / "train_story_scores.npy"
    block_diff_path = out_dir / "train_block_difficulty.npy"
    buckets_path = out_dir / "train_difficulty_buckets.npz"
    probes_path = out_dir / "train_probe_sets.npz"
    np.save(story_scores_path, story_scores.astype(np.float32))
    np.save(block_diff_path, block_difficulty.astype(np.float32))
    np.savez_compressed(buckets_path, **{k: v.astype(np.int32) for k, v in buckets.items()})
    np.savez_compressed(probes_path, **{k: v.astype(np.int32) for k, v in probe_sets.items()})

    bucket_stats = {}
    for name in sorted(buckets):
        ids = buckets[name]
        values = block_difficulty[ids]
        bucket_stats[name] = {
            "blocks": int(len(ids)),
            "mean_block_difficulty": float(values.mean()),
            "min_block_difficulty": float(values.min()),
            "max_block_difficulty": float(values.max()),
            "probe_blocks": int(len(probe_sets[name])),
        }

    meta = {
        "created_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "split": "train",
        "validation_or_test_scored": False,
        "story_score_definition": (
            "mean next-token NLL (nats per scored token) of one story under the frozen "
            "reference model; story tokens t[0..L-1] end with EOS; targets t[1..L-1]; "
            "windows of at most context_length targets never cross a story boundary"
        ),
        "block_difficulty_definition": (
            "target-token-weighted mean story score over block target positions 1..512 "
            "using the saved block-to-story map; block position 0 has weight 0"
        ),
        "bucket_definition": (
            f"{int(args.bucket_count)} equal-count groups of train blocks sorted by "
            "(block difficulty, block index); bucket_00 is the easiest"
        ),
        "reference_model": {
            "dir": str(ref_dir),
            "model_sha256": ref_meta["files"]["model_sha256"],
            "model_config": ref_meta["model_config"],
            "param_count": ref_meta["param_count"],
            "trained_tokens": ref_meta["training"]["tokens_seen"],
        },
        "tokenizer": {
            "name": tok_cfg["name"],
            "vocab_size": tok_cfg["vocab_size"],
            "eos_id": tok_cfg["eos_id"],
        },
        "counts": {
            "stories": n_stories,
            "story_tokens": n_tokens,
            "scored_targets": int((np.diff(offsets) - 1).sum()),
            "blocks": num_blocks,
            "target_positions_per_block": int(model_cfg.context_length),
            "buckets": len(buckets),
        },
        "story_score_stats": {
            "mean": float(story_scores.mean()),
            "std": float(story_scores.std()),
            "min": float(story_scores.min()),
            "max": float(story_scores.max()),
            "percentiles_1_5_25_50_75_95_99": [
                float(v) for v in np.percentile(story_scores, [1, 5, 25, 50, 75, 95, 99])
            ],
        },
        "block_difficulty_stats": {
            "mean": float(block_difficulty.mean()),
            "std": float(block_difficulty.std()),
            "min": float(block_difficulty.min()),
            "max": float(block_difficulty.max()),
            "min_target_weight_sum": int(target_sums.min()),
            "max_target_weight_sum": int(target_sums.max()),
        },
        "buckets": bucket_stats,
        "probe_selection": {
            "seed": probe_seed,
            "blocks_per_bucket": probe_blocks_per_bucket,
            "note": "fixed seed from configs/training.yaml; not the run seed",
        },
        "fingerprints": {
            "candidate_buckets_sha1": candidate_sha1,
            "probe_sets_sha1": probe_sha1,
        },
        "scoring": {
            "device": str(device),
            "precision": precision,
            "batch_rows": int(args.batch_size),
            "wall_time_seconds": scoring_time_s,
        },
        "files": {
            "story_scores": {"path": story_scores_path.name, "sha256": sha256_file(story_scores_path)},
            "block_difficulty": {"path": block_diff_path.name, "sha256": sha256_file(block_diff_path)},
            "buckets": {"path": buckets_path.name, "sha256": sha256_file(buckets_path)},
            "probe_sets": {"path": probes_path.name, "sha256": sha256_file(probes_path)},
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[score] candidate_buckets_sha1={candidate_sha1}", flush=True)
    print(f"[score] probe_sets_sha1={probe_sha1} (seed {probe_seed}, {probe_blocks_per_bucket}/bucket)", flush=True)
    print(f"[score] saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
