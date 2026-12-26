"""Run one supervised training experiment with run metadata and validation.

The shared training loop lives in ``curriculum_lab.training.train.Trainer``;
this CLI only applies documented config overrides, refuses to overwrite an
existing run directory (unless explicitly resuming an incomplete checkpoint),
runs training, then audits the completed run with ``validate_run``.

Exit codes: 0 = completed/valid or deliberate early stop saved a checkpoint;
2 = refused because the run directory already exists/completed; 1 = failure.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from curriculum_lab.config import load_config  # noqa: E402
from curriculum_lab.evaluation.run_audit import RunValidationError, validate_run  # noqa: E402
from curriculum_lab.training.train import Trainer  # noqa: E402


def apply_overrides(
    cfg: Dict[str, Any],
    *,
    seed: Optional[int] = None,
    max_tokens: Optional[int] = None,
    micro_batch_size: Optional[int] = None,
    grad_accum: Optional[int] = None,
    eval_interval_tokens: Optional[int] = None,
    max_val_blocks: Optional[int] = None,
    max_test_blocks: Optional[int] = None,
    final_max_val_blocks: Optional[int] = None,
    checkpoint_interval_tokens: Optional[int] = None,
    lr: Optional[float] = None,
    precision: Optional[str] = None,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    if seed is not None:
        cfg["seed"] = int(seed)
        cfg["training"]["seed"] = int(seed)
    if max_tokens is not None:
        cfg["training"]["budget"]["max_tokens"] = int(max_tokens)
    if micro_batch_size is not None:
        cfg["training"]["batch"]["micro_batch_size"] = int(micro_batch_size)
    if grad_accum is not None:
        cfg["training"]["batch"]["grad_accum_steps"] = int(grad_accum)
    if eval_interval_tokens is not None:
        cfg["training"]["evaluation"]["interval_tokens"] = int(eval_interval_tokens)
    if max_val_blocks is not None:
        cfg["training"]["evaluation"]["max_validation_blocks"] = int(max_val_blocks)
    if max_test_blocks is not None:
        cfg["training"]["evaluation"]["max_test_blocks"] = int(max_test_blocks)
    if final_max_val_blocks is not None:
        cfg["training"]["evaluation"]["final_max_validation_blocks"] = int(final_max_val_blocks)
    if checkpoint_interval_tokens is not None:
        cfg["training"]["checkpoint"]["interval_tokens"] = int(checkpoint_interval_tokens)
    if lr is not None:
        cfg["training"]["optimizer"]["lr"] = float(lr)
    if precision is not None:
        cfg["training"]["precision"] = str(precision)
    if device is not None:
        cfg["training"]["device"] = str(device)
    return cfg


def build_config(config_path: Path, run_name: Optional[str], **overrides: Any) -> Dict[str, Any]:
    cfg = load_config(config_path)
    cfg = apply_overrides(cfg, **overrides)
    name = run_name if run_name is not None else cfg.get("run_name")
    if not name or any(sep in str(name) for sep in ("/", "\\", "..")):
        raise ValueError(f"Invalid run name: {name!r}")
    cfg["run_name"] = str(name)
    return cfg


def _add_override_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, help="arm config YAML")
    parser.add_argument("--run-name", default=None, help="results/<run-name>; defaults to config run_name")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--eval-interval-tokens", type=int, default=None)
    parser.add_argument("--max-val-blocks", type=int, default=None)
    parser.add_argument("--max-test-blocks", type=int, default=None)
    parser.add_argument("--final-max-val-blocks", type=int, default=None)
    parser.add_argument("--checkpoint-interval-tokens", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--precision", default=None, choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--device", default=None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run and validate one training run")
    _add_override_args(parser)
    parser.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    parser.add_argument("--resume", default=None, help="checkpoint path to resume from")
    parser.add_argument("--stop-after-steps", type=int, default=None,
                        help="deliberately stop early and save a resumable checkpoint")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        candidate = Path.cwd() / config_path
        config_path = candidate if candidate.exists() else REPO_ROOT / config_path
    overrides = {
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "micro_batch_size": args.micro_batch_size,
        "grad_accum": args.grad_accum,
        "eval_interval_tokens": args.eval_interval_tokens,
        "max_val_blocks": args.max_val_blocks,
        "max_test_blocks": args.max_test_blocks,
        "final_max_val_blocks": args.final_max_val_blocks,
        "checkpoint_interval_tokens": args.checkpoint_interval_tokens,
        "lr": args.lr,
        "precision": args.precision,
        "device": args.device,
    }
    cfg = build_config(config_path, args.run_name, **overrides)
    run_name = cfg["run_name"]
    run_dir = Path(args.results_dir) / run_name

    resume_path: Optional[Path] = None
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_absolute():
            resume_path = Path(args.results_dir) / resume_path if (Path(args.results_dir) / resume_path).exists() else Path.cwd() / resume_path
        if not resume_path.is_file():
            print(json.dumps({"status": "error", "error": f"Checkpoint not found: {resume_path}"}))
            raise SystemExit(1)
        summary_path = run_dir / "summary.json"
        if summary_path.exists():
            try:
                old = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                old = {}
            if old.get("status") == "completed":
                print(json.dumps({
                    "status": "refused_completed_run",
                    "error": "Refusing to resume/overwrite a completed run",
                    "run_dir": str(run_dir),
                }))
                raise SystemExit(2)
        if not run_dir.is_dir():
            print(json.dumps({"status": "error", "error": f"Run directory not found for resume: {run_dir}"}))
            raise SystemExit(1)
    else:
        if run_dir.exists():
            print(json.dumps({
                "status": "refused_existing_run",
                "error": "Run directory already exists; runs are never overwritten. Use --resume for an incomplete run.",
                "run_dir": str(run_dir),
            }))
            raise SystemExit(2)

    trainer: Optional[Trainer] = None
    try:
        trainer = Trainer(cfg, run_dir, resume_path=resume_path)
        summary = trainer.train(stop_after_steps=args.stop_after_steps)
    except SystemExit:
        raise
    except Exception as exc:
        if run_dir.exists():
            failure = {
                "status": "failed",
                "failed_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "resume_path": str(resume_path) if resume_path else None,
            }
            try:
                (run_dir / "run_failure.json").write_text(json.dumps(failure, indent=2), encoding="utf-8")
            except OSError:
                pass
        print(json.dumps({"status": "failed", "run_dir": str(run_dir), "error": f"{type(exc).__name__}: {exc}"}))
        raise SystemExit(1)

    if summary.get("status") != "completed":
        print(json.dumps({
            "status": summary.get("status"),
            "run_dir": str(run_dir),
            "step": summary.get("step"),
            "total_steps": summary.get("total_steps"),
            "checkpoint": summary.get("checkpoint"),
        }, indent=2))
        return

    try:
        report = validate_run(run_dir, expected_config=cfg)
    except RunValidationError as exc:
        print(json.dumps({
            "status": "completed_but_validation_failed",
            "run_dir": str(run_dir),
            "error": str(exc),
        }, indent=2))
        raise SystemExit(1)

    output = {
        "status": "completed_validated",
        "run_dir": str(run_dir),
        "run_name": report["run_name"],
        "arm": report["arm"],
        "seed": report["seed"],
        "sampler_type": report["sampler_type"],
        "step": report["step"],
        "tokens_seen": report["tokens_seen"],
        "final_validation_loss": report["final_validation_loss"],
        "final_test_loss": report["final_test_loss"],
        "wall_time_seconds": report["wall_time_seconds"],
        "tokens_per_sec_overall": report["tokens_per_sec_overall"],
        "peak_vram_mb": report["peak_vram_mb"],
        "exposure": {
            "unique_blocks_sampled": report["exposure"]["unique_blocks_sampled"],
            "never_seen_fraction": report["exposure"]["never_seen_fraction"],
            "repeat_rate": report["exposure"]["repeat_rate"],
            "exposure_entropy_nats": report["exposure"]["exposure_entropy_nats"],
            "max_over_mean_exposure": report["exposure"]["max_over_mean_exposure"],
            "l1_bucket_distribution_error": report["exposure"]["l1_bucket_distribution_error"],
        },
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
