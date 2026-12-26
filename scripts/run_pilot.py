"""Run a pilot training run (Stage 3 baseline until other samplers are added).

Examples:
    python scripts/run_pilot.py --run-name baseline_pilot --max-tokens 1500000
    python scripts/run_pilot.py --resume results/baseline_pilot/checkpoints/final.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from curriculum_lab.config import load_config, save_yaml  # noqa: E402
from curriculum_lab.training.train import Trainer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a pilot training run")
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "arm_a_shuffled.yaml"))
    parser.add_argument("--run-name", default=None, help="results/<run-name>; defaults to config run_name")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--eval-interval-tokens", type=int, default=None)
    parser.add_argument("--max-val-blocks", type=int, default=None, help="limit validation blocks per eval (null = all)")
    parser.add_argument("--max-test-blocks", type=int, default=None, help="limit test blocks per eval (null = all)")
    parser.add_argument("--checkpoint-interval-tokens", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--precision", default=None, choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume", default=None, help="checkpoint path to resume from")
    parser.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
        cfg["training"]["seed"] = args.seed
    if args.max_tokens is not None:
        cfg["training"]["budget"]["max_tokens"] = args.max_tokens
    if args.micro_batch_size is not None:
        cfg["training"]["batch"]["micro_batch_size"] = args.micro_batch_size
    if args.grad_accum is not None:
        cfg["training"]["batch"]["grad_accum_steps"] = args.grad_accum
    if args.eval_interval_tokens is not None:
        cfg["training"]["evaluation"]["interval_tokens"] = args.eval_interval_tokens
    if args.max_val_blocks is not None:
        cfg["training"]["evaluation"]["max_validation_blocks"] = args.max_val_blocks
    if args.max_test_blocks is not None:
        cfg["training"]["evaluation"]["max_test_blocks"] = args.max_test_blocks
    if args.checkpoint_interval_tokens is not None:
        cfg["training"]["checkpoint"]["interval_tokens"] = args.checkpoint_interval_tokens
    if args.lr is not None:
        cfg["training"]["optimizer"]["lr"] = args.lr
    if args.precision is not None:
        cfg["training"]["precision"] = args.precision
    if args.device is not None:
        cfg["training"]["device"] = args.device

    run_name = args.run_name or cfg.get("run_name")
    if not run_name or any(sep in run_name for sep in ("/", "\\", "..")):
        raise SystemExit(f"Invalid run name: {run_name!r}")
    cfg["run_name"] = run_name
    run_dir = Path(args.results_dir) / run_name

    trainer = Trainer(cfg, run_dir, resume_path=args.resume)
    summary = trainer.train()
    print(json.dumps({
        "run_dir": str(run_dir),
        "final_validation_loss": summary["final_validation_loss"],
        "final_test_loss": summary["final_test_loss"],
        "tokens_seen": summary["tokens_seen"],
        "wall_time_seconds": summary["wall_time_seconds"],
        "tokens_per_sec_overall": summary["tokens_per_sec_overall"],
        "peak_vram_mb": summary["peak_vram_mb"],
    }, indent=2))


if __name__ == "__main__":
    main()
