"""Metric extraction and learning-efficiency summaries.

All functions consume the validated dataset assembled by
``analysis.validate_results``; none of them re-validate raw runs. Plotting and
report code should read these derived values so every figure traces back to
the validated dataset.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from .load_results import (
    ARMS,
    BUCKET_NAMES,
    EXPECTED_DRAWS,
    EXPECTED_FINAL_TEST_SPLIT,
    EXPECTED_FINAL_VAL_SPLIT,
    EXPECTED_PERIODIC_EVALS,
    EXPECTED_PERIODIC_STEPS,
    EXPECTED_STEPS,
    SEEDS,
)
from .statistics import mean, sample_sd, summarize_values

# Report-defined exploratory loss thresholds for the fixed periodic
# validation curve. These are NOT part of the confirmatory H1-H4 endpoints;
# they are a coarse learning-efficiency summary defined before the full main
# matrix was inspected (all runs share the same periodic evaluation grid).
LOSS_THRESHOLDS: Sequence[float] = (4.5, 4.0, 3.5, 3.0, 2.75, 2.5, 2.4, 2.3)

# Fixed token checkpoints for reporting training loss (nearest 10-step log
# record; logs are interval averages). The final plotted point is the last log.
TRAIN_LOSS_TOKEN_TARGETS: Sequence[int] = (
    5_000_000,
    10_000_000,
    15_000_000,
    20_000_000,
    24_985_600,
)


def get_run(dataset: Mapping[str, Any], arm: str, seed: int) -> Dict[str, Any]:
    for run in dataset["runs"]:
        if run["arm"] == arm and int(run["seed"]) == int(seed):
            return run
    raise KeyError(f"no validated run for arm={arm!r} seed={seed!r}")


def periodic_evals(run: Mapping[str, Any]) -> List[Dict[str, Any]]:
    final_step = int(run["summary"]["step"])
    return [
        e for e in run["evals"]
        if e.get("split") == EXPECTED_FINAL_VAL_SPLIT and int(e["step"]) < final_step
    ]


def final_validation_eval(run: Mapping[str, Any]) -> Dict[str, Any]:
    final_step = int(run["summary"]["step"])
    matches = [
        e for e in run["evals"]
        if e.get("split") == EXPECTED_FINAL_VAL_SPLIT and int(e["step"]) == final_step
    ]
    if len(matches) != 1:
        raise ValueError(f"{run['run_name']}: expected one final validation eval, got {len(matches)}")
    return matches[0]


def final_test_eval(run: Mapping[str, Any]) -> Dict[str, Any]:
    final_step = int(run["summary"]["step"])
    matches = [
        e for e in run["evals"]
        if e.get("split") == EXPECTED_FINAL_TEST_SPLIT and int(e["step"]) == final_step
    ]
    if len(matches) != 1:
        raise ValueError(f"{run['run_name']}: expected one final test eval, got {len(matches)}")
    return matches[0]


def periodic_curve(run: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Compact ordered periodic validation curve for one run."""
    evs = sorted(periodic_evals(run), key=lambda e: int(e["step"]))
    out: List[Dict[str, Any]] = []
    for idx, e in enumerate(evs):
        out.append({
            "eval_index": idx,
            "step": int(e["step"]),
            "tokens_seen": int(e["tokens_seen"]),
            "wall_s_at_eval": float(e["elapsed_s"]),
            "loss": float(e["loss"]),
            "perplexity": float(e["perplexity"]),
            "blocks_evaluated": int(e["blocks_evaluated"]),
            "tokens_evaluated": int(e["tokens_evaluated"]),
        })
    return out


def periodic_mean(run: Mapping[str, Any]) -> float:
    return mean([float(e["loss"]) for e in periodic_evals(run)])


def best_periodic(run: Mapping[str, Any]) -> Dict[str, Any]:
    evs = periodic_evals(run)
    best = min(evs, key=lambda e: (float(e["loss"]), int(e["step"])))
    return {
        "loss": float(best["loss"]),
        "perplexity": float(best["perplexity"]),
        "step": int(best["step"]),
        "tokens_seen": int(best["tokens_seen"]),
        "wall_s_at_eval": float(best["elapsed_s"]),
    }


def training_curve(run: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Training-log records used for tables and figures."""
    rows = sorted(run["metrics"], key=lambda r: int(r["step"]))
    return [
        {
            "step": int(r["step"]),
            "tokens_seen": int(r["tokens_seen"]),
            "train_loss": float(r["train_loss"]),
            "lr": float(r["lr"]),
            "grad_norm": float(r["grad_norm"]),
            "step_time_s": float(r["step_time_s"]),
            "tokens_per_sec": float(r["tokens_per_sec"]),
            "elapsed_s": float(r["elapsed_s"]),
            "ram_rss_mb": float(r["ram_rss_mb"]),
            "vram_allocated_mb": float(r["vram_allocated_mb"]),
            "vram_reserved_mb": float(r["vram_reserved_mb"]),
            "vram_peak_mb": float(r["vram_peak_mb"]),
        }
        for r in rows
    ]


def centered_moving_average(values: Sequence[float], window: int = 5) -> List[float]:
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return []
    half = int(window) // 2
    out: List[float] = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(mean(vals[lo:hi]))
    return out


def build_learning_curves(dataset: Mapping[str, Any]) -> Dict[str, Any]:
    """Per-run periodic curves and descriptive summaries."""
    per_run: Dict[str, Any] = {}
    for arm in ARMS:
        per_run[arm] = {}
        for seed in SEEDS:
            run = get_run(dataset, arm, int(seed))
            curve = periodic_curve(run)
            per_run[arm][str(seed)] = {
                "run_name": run["run_name"],
                "curve": curve,
                "periodic_mean_loss": mean([p["loss"] for p in curve]),
                "best_periodic": best_periodic(run),
                "final_validation": final_validation_eval(run),
                "final_test": final_test_eval(run),
                "final_validation_loss": float(run["summary"]["final_validation_loss"]),
                "final_validation_perplexity": float(run["summary"]["final_validation_perplexity"]),
                "final_test_loss": float(run["summary"]["final_test_loss"]),
            }

    # Average curves across seeds for each arm (same fixed eval grid).
    aggregates: Dict[str, Any] = {}
    for arm in ARMS:
        curves = [per_run[arm][str(s)]["curve"] for s in SEEDS]
        steps = [int(p["step"]) for p in curves[0]]
        assert steps == [int(p["step"]) for p in curves[1]] == [int(p["step"]) for p in curves[2]]
        tokens = [int(p["tokens_seen"]) for p in curves[0]]
        loss_by_eval = [[float(c[i]["loss"]) for c in curves] for i in range(len(steps))]
        wall_by_eval = [[float(c[i]["wall_s_at_eval"]) for c in curves] for i in range(len(steps))]
        aggregates[arm] = {
            "steps": steps,
            "tokens_seen": tokens,
            "loss_mean": [mean(v) for v in loss_by_eval],
            "loss_sd": [sample_sd(v) for v in loss_by_eval],
            "loss_min": [min(v) for v in loss_by_eval],
            "loss_max": [max(v) for v in loss_by_eval],
            "wall_s_mean": [mean(v) for v in wall_by_eval],
            "wall_s_sd": [sample_sd(v) for v in wall_by_eval],
            "wall_s_min": [min(v) for v in wall_by_eval],
            "wall_s_max": [max(v) for v in wall_by_eval],
        }
    return {"per_run": per_run, "by_arm_curve": aggregates}


def build_threshold_crossings(dataset: Mapping[str, Any]) -> Dict[str, Any]:
    """First periodic evaluation at or below each fixed loss threshold."""
    thresholds = list(LOSS_THRESHOLDS)
    per_run: List[Dict[str, Any]] = []
    for arm in ARMS:
        for seed in SEEDS:
            run = get_run(dataset, arm, int(seed))
            curve = periodic_curve(run)
            for threshold in thresholds:
                hit = next((p for p in curve if float(p["loss"]) <= threshold), None)
                per_run.append({
                    "arm": arm,
                    "seed": int(seed),
                    "run_name": run["run_name"],
                    "threshold_nats": float(threshold),
                    "reached": hit is not None,
                    "step": None if hit is None else int(hit["step"]),
                    "tokens_seen": None if hit is None else int(hit["tokens_seen"]),
                    "wall_s_at_eval": None if hit is None else float(hit["wall_s_at_eval"]),
                    "loss_at_crossing": None if hit is None else float(hit["loss"]),
                })
    summary: Dict[str, Any] = {}
    for threshold in thresholds:
        tkey = str(threshold)
        summary[tkey] = {}
        for arm in ARMS:
            rows = [r for r in per_run if r["arm"] == arm and r["threshold_nats"] == threshold]
            reached = [r for r in rows if r["reached"]]
            summary[tkey][arm] = {
                "n_reached": len(reached),
                "n_seeds": len(rows),
                "tokens_seen": summarize_values([r["tokens_seen"] for r in reached]) if reached else None,
                "step": summarize_values([r["step"] for r in reached]) if reached else None,
                "wall_s_at_eval": (
                    summarize_values([r["wall_s_at_eval"] for r in reached]) if reached else None
                ),
            }
    return {
        "note": (
            "First periodic validation evaluation (fixed 1,024-block subset, "
            "evaluations every 1,015,808 tokens) at or below an exploratory "
            "absolute loss threshold. Resolution is one evaluation interval; "
            "thresholds were chosen as a coarse report grid, not a confirmatory endpoint."
        ),
        "thresholds_nats": thresholds,
        "per_run": per_run,
        "summary_by_arm": summary,
    }


def build_train_loss_checkpoints(dataset: Mapping[str, Any]) -> Dict[str, Any]:
    """Nearest logged interval-average training loss to fixed token targets."""
    per_run: Dict[str, Any] = {}
    for arm in ARMS:
        per_run[arm] = {}
        for seed in SEEDS:
            run = get_run(dataset, arm, int(seed))
            curve = training_curve(run)
            by_target: Dict[str, Any] = {}
            for target in TRAIN_LOSS_TOKEN_TARGETS:
                rec = min(curve, key=lambda r: (abs(r["tokens_seen"] - int(target)), r["step"]))
                by_target[str(int(target))] = {
                    "target_tokens": int(target),
                    "logged_step": int(rec["step"]),
                    "logged_tokens_seen": int(rec["tokens_seen"]),
                    "train_loss": float(rec["train_loss"]),
                    "tokens_offset_from_target": int(rec["tokens_seen"] - int(target)),
                }
            per_run[arm][str(seed)] = by_target
    summary: Dict[str, Any] = {}
    for target in TRAIN_LOSS_TOKEN_TARGETS:
        tkey = str(int(target))
        summary[tkey] = {"target_tokens": int(target), "by_arm": {}}
        for arm in ARMS:
            rows = [per_run[arm][str(s)][tkey] for s in SEEDS]
            summary[tkey]["by_arm"][arm] = {
                "mean_train_loss": mean([r["train_loss"] for r in rows]),
                "values": [r["train_loss"] for r in rows],
                "logged_steps": [r["logged_step"] for r in rows],
                "logged_tokens_seen": [r["logged_tokens_seen"] for r in rows],
            }
    final_train = {}
    for arm in ARMS:
        vals = []
        for seed in SEEDS:
            curve = training_curve(get_run(dataset, arm, int(seed)))
            vals.append(float(curve[-1]["train_loss"]))
        final_train[arm] = summarize_values(vals)
    return {"per_run": per_run, "by_target": summary, "final_logged_train_loss": final_train}


def build_training_curves(dataset: Mapping[str, Any]) -> Dict[str, Any]:
    """Per-run training logs plus seed-averaged raw and smoothed curves."""
    per_run: Dict[str, Any] = {}
    for arm in ARMS:
        per_run[arm] = {}
        for seed in SEEDS:
            run = get_run(dataset, arm, int(seed))
            curve = training_curve(run)
            per_run[arm][str(seed)] = {
                "run_name": run["run_name"],
                "curve": curve,
                "final_logged_train_loss": float(curve[-1]["train_loss"]),
            }
    # All runs use the same 153 log points (steps 10..1520 plus 1525).
    by_arm: Dict[str, Any] = {}
    for arm in ARMS:
        curves = [per_run[arm][str(s)]["curve"] for s in SEEDS]
        steps = [r["step"] for r in curves[0]]
        assert steps == [r["step"] for r in curves[1]] == [r["step"] for r in curves[2]]
        tokens = [r["tokens_seen"] for r in curves[0]]
        macros = [
            "train_loss", "lr", "grad_norm", "step_time_s", "tokens_per_sec",
            "elapsed_s", "ram_rss_mb", "vram_allocated_mb", "vram_reserved_mb",
            "vram_peak_mb",
        ]
        agg: Dict[str, Any] = {"steps": steps, "tokens_seen": tokens}
        for key in macros:
            vals_at_i = [[float(c[i][key]) for c in curves] for i in range(len(steps))]
            agg[key + "_mean"] = [mean(v) for v in vals_at_i]
            agg[key + "_min"] = [min(v) for v in vals_at_i]
            agg[key + "_max"] = [max(v) for v in vals_at_i]
        agg["train_loss_mean_smoothed5"] = centered_moving_average(agg["train_loss_mean"], 5)
        by_arm[arm] = agg
    return {"per_run": per_run, "by_arm": by_arm}


def build_compute_run(run: Mapping[str, Any]) -> Dict[str, Any]:
    s = run["summary"]
    curve = training_curve(run)
    step_times = [r["step_time_s"] for r in curve]
    step_tps = [r["tokens_per_sec"] for r in curve]
    wall = float(s["wall_time_seconds"])
    train = float(s["train_time_seconds"])
    evalt = float(s["eval_time_seconds"])
    # By construction evidence: trainer computes train_time_s as elapsed - eval
    # before the final checkpoint/summary; the remainder is final checkpoint
    # serialization/fsync plus summary finalization. Treat as descriptive.
    finalization = wall - train - evalt
    rss = max([r["ram_rss_mb"] for r in curve] + [0.0])
    peak_vram = max(float(s["peak_vram_mb"]), max([r["vram_peak_mb"] for r in curve] + [0.0]))
    max_reserved = max([r["vram_reserved_mb"] for r in curve] + [0.0])
    max_allocated = max([r["vram_allocated_mb"] for r in curve] + [0.0])
    final_ckpt_path = Path(run["run_dir"]) / s["final_checkpoint"]
    return {
        "arm": run["arm"],
        "seed": int(run["seed"]),
        "run_name": run["run_name"],
        "wall_time_seconds": wall,
        "eval_time_seconds": evalt,
        "train_time_non_eval_seconds": train,
        "post_train_finalization_seconds": finalization,
        "overall_tokens_per_sec": float(s["tokens_per_sec_overall"]),
        "median_logged_step_time_s": float(sorted(step_times)[len(step_times) // 2]),
        "median_logged_training_tokens_per_sec": float(sorted(step_tps)[len(step_tps) // 2]),
        "peak_vram_mb": peak_vram,
        "max_vram_allocated_mb": max_allocated,
        "max_vram_reserved_mb": max_reserved,
        "peak_rss_mb": rss,
        "final_checkpoint_bytes": int(final_ckpt_path.stat().st_size) if final_ckpt_path.exists() else None,
        "sampler_time_instrumented_separately": False,
        "sampler_time_note": (
            "The shared loop times sampler.next_ids() inside each training step; "
            "sampler-only wall time was not instrumented separately. "
            "train_time_non_eval_seconds is all non-evaluation wall time "
            "(training steps including sampling/data plus setup, periodic "
            "checkpoints and logging), not pure GPU compute."
        ),
    }


def build_compute_summary(dataset: Mapping[str, Any]) -> Dict[str, Any]:
    per_run = [build_compute_run(get_run(dataset, a, int(s))) for a in ARMS for s in SEEDS]
    keys = [
        "wall_time_seconds", "eval_time_seconds", "train_time_non_eval_seconds",
        "post_train_finalization_seconds", "overall_tokens_per_sec",
        "median_logged_step_time_s", "median_logged_training_tokens_per_sec",
        "peak_vram_mb", "max_vram_allocated_mb", "max_vram_reserved_mb",
        "peak_rss_mb", "final_checkpoint_bytes",
    ]
    by_arm: Dict[str, Any] = {}
    for arm in ARMS:
        rows = [r for r in per_run if r["arm"] == arm]
        by_arm[arm] = {"per_run": rows}
        for key in keys:
            vals = [r[key] for r in rows if r.get(key) is not None]
            by_arm[arm][key] = summarize_values(vals) if vals else None
    return {
        "per_run": per_run,
        "by_arm": by_arm,
        "timing_note": (
            "Runs executed sequentially on one GPU; wall-clock times are "
            "descriptive and subject to host/I/O variation. Sampler-only "
            "compute overhead was not timed separately."
        ),
    }
