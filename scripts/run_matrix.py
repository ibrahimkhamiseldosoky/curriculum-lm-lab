"""Run and validate an arm x seed experiment matrix without overwriting runs.

For every (arm, seed) job:

- a completed run is independently validated and skipped (never re-run);
- an incomplete run directory is resumed from its newest checkpoint and then
  validated (or marked failed if it has no resumable checkpoint);
- a missing run directory is executed through ``run_experiment.py`` and then
  validated.

Only runs whose independent validation succeeds count as complete. The report
is rewritten atomically after every job so an interrupted matrix can be rerun
safely: completed valid runs are skipped and incomplete runs are resumed.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from curriculum_lab.evaluation.run_audit import RunValidationError, validate_run  # noqa: E402
from scripts.run_experiment import build_config  # noqa: E402

ARM_CONFIGS = {
    "A": "arm_a_random.yaml",
    "B": "arm_b_easy_to_hard.yaml",
    "C": "arm_c_hard_to_easy.yaml",
    "D": "arm_d_adaptive.yaml",
}
VALID_DONE = {"completed_validated", "resumed_completed_validated"}


def format_budget_tag(tokens: int) -> str:
    tokens = int(tokens)
    if tokens % 1_000_000 == 0:
        return f"{tokens // 1_000_000}M"
    if tokens == 1_500_000:
        return "1p5M"
    if tokens % 1_000 == 0:
        return f"{tokens // 1_000}k"
    return str(tokens)


def _override_flags(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "seed": None,  # filled per job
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


def _flag_args(overrides: Dict[str, Any]) -> List[str]:
    mapping = {
        "seed": "--seed",
        "max_tokens": "--max-tokens",
        "micro_batch_size": "--micro-batch-size",
        "grad_accum": "--grad-accum",
        "eval_interval_tokens": "--eval-interval-tokens",
        "max_val_blocks": "--max-val-blocks",
        "max_test_blocks": "--max-test-blocks",
        "final_max_val_blocks": "--final-max-val-blocks",
        "checkpoint_interval_tokens": "--checkpoint-interval-tokens",
        "lr": "--lr",
        "precision": "--precision",
        "device": "--device",
    }
    out: List[str] = []
    for key, flag in mapping.items():
        value = overrides.get(key)
        if value is not None:
            out.extend([flag, str(value)])
    return out


def build_jobs(args: argparse.Namespace) -> List[Dict[str, Any]]:
    configs_dir = Path(args.configs_dir)
    if not configs_dir.is_absolute():
        configs_dir = REPO_ROOT / configs_dir
    arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if not arms or not seeds:
        raise ValueError("At least one arm and one seed are required")
    base_overrides = _override_flags(args)
    jobs: List[Dict[str, Any]] = []
    for seed in seeds:
        for arm in arms:
            if arm not in ARM_CONFIGS:
                raise ValueError(f"Unknown arm {arm!r}; expected one of {sorted(ARM_CONFIGS)}")
            config_path = configs_dir / ARM_CONFIGS[arm]
            # Resolve budget/run-name sensitive defaults through the real config.
            preview = build_config(config_path, "preview", **{**base_overrides, "seed": seed})
            if args.run_name_template:
                run_name = args.run_name_template.format(
                    prefix=args.prefix or args.phase,
                    arm=arm,
                    seed=seed,
                    budget=format_budget_tag(int(preview["training"]["budget"]["max_tokens"])),
                )
            else:
                run_name = (
                    f"{args.prefix or args.phase}_{arm}_seed{seed}_"
                    f"{format_budget_tag(int(preview['training']['budget']['max_tokens']))}"
                )
            if not run_name or any(sep in run_name for sep in ("/", "\\", "..")):
                raise ValueError(f"Invalid run name: {run_name!r}")
            overrides = {**base_overrides, "seed": seed}
            cfg = build_config(config_path, run_name, **overrides)
            jobs.append({
                "run_name": run_name,
                "arm": arm,
                "seed": seed,
                "config_path": str(config_path),
                "overrides": overrides,
                "expected_config": cfg,
            })
    return jobs


def _git_porcelain() -> str:
    proc = subprocess.run(
        ["git", "status", "--porcelain"], cwd=str(REPO_ROOT), capture_output=True, text=True
    )
    return proc.stdout if proc.returncode == 0 else ""


def _latest_checkpoint(run_dir: Path) -> Optional[Path]:
    """Return the newest checkpoint that actually loads, or None.

    A host crash can leave the newest checkpoint file truncated or zero-filled
    even though an older periodic checkpoint is intact, so every candidate is
    verified (loads, step matches the filename) and the search falls back.
    """
    from curriculum_lab.training.checkpoint import load_checkpoint

    ckpt_dir = run_dir / "checkpoints"
    if not ckpt_dir.is_dir():
        return None
    candidates = []
    final = ckpt_dir / "final.pt"
    if final.is_file():
        candidates.append((float("inf"), final))
    for p in ckpt_dir.glob("step_*.pt"):
        stem = p.stem
        try:
            step = int(stem.split("_")[-1])
        except ValueError:
            continue
        candidates.append((step, p))
    for step, p in sorted(candidates, key=lambda x: x[0], reverse=True):
        try:
            ckpt = load_checkpoint(p, map_location="cpu")
        except Exception:
            continue
        if isinstance(ckpt, dict) and "step" in ckpt:
            if step != float("inf") and int(ckpt["step"]) != int(step):
                continue
            return p
    return None


def _compact_validation(report: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "valid": report["valid"],
        "run_name": report["run_name"],
        "arm": report["arm"],
        "seed": report["seed"],
        "sampler_type": report["sampler_type"],
        "step": report["step"],
        "tokens_seen": report["tokens_seen"],
        "budget_requested_tokens": report["budget_requested_tokens"],
        "final_validation_loss": report["final_validation_loss"],
        "final_validation_perplexity": report["final_validation_perplexity"],
        "final_test_loss": report["final_test_loss"],
        "best_validation_loss": report["best_validation_loss"],
        "wall_time_seconds": report["wall_time_seconds"],
        "train_time_seconds": report["train_time_seconds"],
        "eval_time_seconds": report["eval_time_seconds"],
        "tokens_per_sec_overall": report["tokens_per_sec_overall"],
        "peak_vram_mb": report["peak_vram_mb"],
        "probe": report["probe"],
        "git": report["git"],
        "exposure": {
            k: report["exposure"][k]
            for k in (
                "total_block_draws",
                "unique_blocks_sampled",
                "never_seen_fraction",
                "repeat_rate",
                "exposure_entropy_nats",
                "max_over_mean_exposure",
                "l1_bucket_distribution_error",
                "draws_per_bucket",
                "actual_bucket_distribution",
                "intended_bucket_distribution",
            )
        },
    }


def _validate_job(run_dir: Path, job: Dict[str, Any]) -> Dict[str, Any]:
    try:
        report = validate_run(run_dir, expected_config=job["expected_config"])
        return {"ok": True, "report": _compact_validation(report)}
    except RunValidationError as exc:
        return {"ok": False, "error": str(exc)}


def _run_experiment(
    job: Dict[str, Any],
    results_dir: Path,
    resume_path: Optional[Path],
) -> Dict[str, Any]:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_experiment.py"),
        "--config", job["config_path"],
        "--run-name", job["run_name"],
        "--results-dir", str(results_dir),
    ]
    cmd.extend(_flag_args(job["overrides"]))
    if resume_path is not None:
        cmd.extend(["--resume", str(resume_path)])
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=os.environ.copy(),
    )
    return {
        "returncode": proc.returncode,
        "stdout_tail": (proc.stdout or "")[-6000:],
        "stderr_tail": (proc.stderr or "")[-6000:],
        "elapsed_s": time.perf_counter() - t0,
    }


def process_job(job: Dict[str, Any], results_dir: Path, args: argparse.Namespace) -> Dict[str, Any]:
    run_dir = results_dir / job["run_name"]
    record: Dict[str, Any] = {
        "run_name": job["run_name"],
        "arm": job["arm"],
        "seed": job["seed"],
        "config_path": job["config_path"],
        "run_dir": str(run_dir),
        "status": None,
    }
    if run_dir.exists():
        summary_path = run_dir / "summary.json"
        if summary_path.is_file():
            try:
                old_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                old_summary = {}
            if old_summary.get("status") == "completed":
                # Never overwrite or rerun a completed run (even if invalid).
                validation = _validate_job(run_dir, job)
                if validation["ok"]:
                    record["status"] = "completed_validated"
                    record["validation"] = validation["report"]
                    record["skipped"] = True
                else:
                    record["status"] = "failed_validation"
                    record["error"] = validation["error"]
                    record["skipped"] = True
                return record
        if args.no_resume_incomplete:
            record["status"] = "failed_incomplete_no_resume"
            record["error"] = "Run directory exists without a completed summary and --no-resume-incomplete was set"
            return record
        ckpt = _latest_checkpoint(run_dir)
        if ckpt is None:
            had_ckpts = (run_dir / "checkpoints").is_dir() and any(
                (run_dir / "checkpoints").glob("*.pt")
            )
            record["status"] = "failed_no_checkpoint"
            record["error"] = (
                "Incomplete run directory has no valid resumable checkpoint "
                "(existing checkpoint files failed verification)"
                if had_ckpts
                else "Incomplete run directory has no resumable checkpoint"
            ) + "; refusing to overwrite"
            return record
        record["resumed_from"] = str(ckpt)
        run_info = _run_experiment(job, results_dir, ckpt)
        record["process"] = run_info
        if run_info["returncode"] != 0:
            record["status"] = "failed"
            record["error"] = f"run_experiment.py exited {run_info['returncode']} while resuming"
            return record
        validation = _validate_job(run_dir, job)
        if validation["ok"]:
            record["status"] = "resumed_completed_validated"
            record["validation"] = validation["report"]
        else:
            record["status"] = "failed_validation"
            record["error"] = validation["error"]
        return record

    run_info = _run_experiment(job, results_dir, None)
    record["process"] = run_info
    if run_info["returncode"] != 0:
        record["status"] = "failed"
        record["error"] = f"run_experiment.py exited {run_info['returncode']}"
        return record
    validation = _validate_job(run_dir, job)
    if validation["ok"]:
        record["status"] = "completed_validated"
        record["validation"] = validation["report"]
    else:
        record["status"] = "failed_validation"
        record["error"] = validation["error"]
    return record


def _write_report(path: Path, report: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _summarize(report: Dict[str, Any]) -> Dict[str, Any]:
    results = report["results"]
    counts: Dict[str, int] = {}
    for job in results:
        counts[job["status"]] = counts.get(job["status"], 0) + 1
    complete_valid = sum(1 for j in results if j["status"] in VALID_DONE)
    return {
        "total_jobs": len(report["jobs"]),
        "finished_jobs": len(results),
        "complete_valid": complete_valid,
        "failed_or_incomplete": len(results) - complete_valid,
        "pending_jobs": len(report["jobs"]) - len(results),
        "status_counts": counts,
        "all_valid": len(results) == len(report["jobs"]) and complete_valid == len(report["jobs"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run/validate an arm x seed matrix")
    parser.add_argument("--phase", default="main", help="Label used for reports (pilot, main, ...)")
    parser.add_argument("--prefix", default=None, help="Run-name prefix; defaults to --phase")
    parser.add_argument("--arms", default="A,B,C,D")
    parser.add_argument("--seeds", required=True, help="Comma-separated seeds, e.g. 101,202,303")
    parser.add_argument("--configs-dir", default="configs")
    parser.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    parser.add_argument("--report", default=None, help="Report JSON path (default results/matrix_<phase>.json)")
    parser.add_argument("--run-name-template", default=None)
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
    parser.add_argument("--no-resume-incomplete", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--only", default=None, help="Comma-separated run names to execute (others still listed)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    jobs = build_jobs(args)
    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = REPO_ROOT / results_dir
    report_path = Path(args.report) if args.report else results_dir / f"matrix_{args.phase}.json"
    if not report_path.is_absolute():
        report_path = REPO_ROOT / report_path

    if args.dry_run:
        print(json.dumps({
            "jobs": [
                {
                    "run_name": j["run_name"],
                    "arm": j["arm"],
                    "seed": j["seed"],
                    "config_path": j["config_path"],
                    "effective_config": j["expected_config"],
                }
                for j in jobs
            ]
        }, indent=2))
        return

    dirty = _git_porcelain().strip()
    if dirty and not args.allow_dirty:
        print(json.dumps({
            "status": "refused_dirty_worktree",
            "error": "Working tree has uncommitted changes; commit first or pass --allow-dirty",
            "git_status": dirty.splitlines(),
        }, indent=2))
        raise SystemExit(2)

    only = None
    if args.only:
        only = {s.strip() for s in args.only.split(",") if s.strip()}
        unknown = sorted(only - {j["run_name"] for j in jobs})
        if unknown:
            raise SystemExit(f"--only names not in matrix: {unknown}")

    report: Dict[str, Any] = {
        "schema_version": 1,
        "phase": args.phase,
        "created_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "updated_at_utc": None,
        "args": {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in vars(args).items()
        },
        "git": {"porcelain": _git_porcelain().splitlines()},
        "jobs": [
            {
                "run_name": j["run_name"],
                "arm": j["arm"],
                "seed": j["seed"],
                "config_path": j["config_path"],
                "expected_config_sha256": hashlib.sha256(
                    json.dumps(j["expected_config"], sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
                ).hexdigest(),
            }
            for j in jobs
        ],
        "results": [],
    }
    _write_report(report_path, report)

    for job in jobs:
        existing = next((r for r in report["results"] if r["run_name"] == job["run_name"]), None)
        if existing is not None and existing["status"] in VALID_DONE:
            # Revalidate skipped runs too so a changed artifact cannot hide.
            pass
        if only is not None and job["run_name"] not in only:
            continue
        if existing is not None:
            report["results"] = [r for r in report["results"] if r["run_name"] != job["run_name"]]
        record = process_job(job, results_dir, args)
        report["results"].append(record)
        report["updated_at_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
        report["summary"] = _summarize(report)
        _write_report(report_path, report)
        v = record.get("validation") or {}
        print(
            f"[matrix] {record['run_name']}: {record['status']}"
            + (f" val={v.get('final_validation_loss'):.4f}" if v.get("final_validation_loss") is not None else "")
            + (f" test={v.get('final_test_loss'):.4f}" if v.get("final_test_loss") is not None else "")
            + (f" error={record.get('error')}" if record.get("error") else ""),
            flush=True,
        )

    report["updated_at_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
    report["summary"] = _summarize(report)
    _write_report(report_path, report)
    print(json.dumps({"report": str(report_path), **report["summary"]}, indent=2))
    raise SystemExit(0 if report["summary"]["all_valid"] else 1)


if __name__ == "__main__":
    main()
