"""Stage 1 pipeline: download -> preprocess -> train tokenizer -> tokenize -> pack.

Usage:
    python scripts/prepare_data.py                     # run all steps
    python scripts/prepare_data.py --steps download,preprocess
    python scripts/prepare_data.py --force             # re-download / retrain tokenizer
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from curriculum_lab.config import load_config  # noqa: E402
from curriculum_lab.data.download import download_dataset  # noqa: E402
from curriculum_lab.data.pack import pack_dataset  # noqa: E402
from curriculum_lab.data.preprocess import preprocess_dataset  # noqa: E402
from curriculum_lab.data.tokenize import tokenize_dataset, train_tokenizer  # noqa: E402

ALL_STEPS = ["download", "preprocess", "tokenizer", "tokenize", "pack"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare TinyStories data for curriculum-lm-lab")
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "arm_a_shuffled.yaml"))
    parser.add_argument("--steps", default=",".join(ALL_STEPS), help=f"comma separated subset of {ALL_STEPS}")
    parser.add_argument("--force", action="store_true", help="re-download raw files and retrain the tokenizer")
    args = parser.parse_args()

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = [s for s in steps if s not in ALL_STEPS]
    if unknown:
        raise SystemExit(f"Unknown steps: {unknown}. Valid: {ALL_STEPS}")

    cfg = load_config(args.config)
    results = {}
    if "download" in steps:
        results["download"] = download_dataset(cfg, force=args.force)
    if "preprocess" in steps:
        results["preprocess"] = preprocess_dataset(cfg)
    if "tokenizer" in steps:
        results["tokenizer"] = train_tokenizer(cfg, force=args.force)
    if "tokenize" in steps:
        results["tokenize"] = tokenize_dataset(cfg)
    if "pack" in steps:
        results["pack"] = pack_dataset(cfg)

    # Compact final report.
    print("\n=== prepare_data summary ===")
    if "download" in results:
        d = results["download"]
        print(f"dataset {d['repo_id']} @ {d['revision_resolved']} license={d['license']}")
    if "preprocess" in results:
        for split, s in results["preprocess"]["splits"].items():
            print(f"preprocess {split}: {s['final_records']} stories")
    if "tokenizer" in results:
        t = results["tokenizer"]
        print(f"tokenizer: vocab={t['vocab_size']} eos_id={t['eos_id']} stories={t['training_stories']}")
    if "tokenize" in results:
        for split, s in results["tokenize"]["splits"].items():
            print(f"tokenize {split}: {s['tokens']:,} tokens, {s['stories']} stories")
    if "pack" in results:
        for split, s in results["pack"]["splits"].items():
            print(f"pack {split}: {s['num_blocks']} blocks of {s['block_len']} tokens")


if __name__ == "__main__":
    main()
