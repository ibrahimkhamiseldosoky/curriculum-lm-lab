"""Exposure, sampling-distribution and probe-loss analysis.

Final exposure metrics come from ``summary.sampler_final_stats.exposure``, the
bucket-aware tracker over the 1,033,770 eligible blocks. The generic trainer
``summary.exposure_final`` tracker is kept only as a cross-check (different
denominator / all-block scope).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence

from .load_results import ARMS, BUCKET_NAMES, EXPECTED_DRAWS, EXPECTED_STEPS, SEEDS
from .statistics import mean, sample_sd, summarize_values


def _validate_bucket_exposure(run_name: str, exp: Mapping[str, Any]) -> List[str]:
    errors: List[str] = []
    draws = exp.get("draws_per_bucket", {})
    actual = exp.get("actual_bucket_distribution", {})
    intended = exp.get("intended_bucket_distribution", {})
    total = int(exp.get("total_block_draws", exp.get("total_draws", -1)))
    if total != EXPECTED_DRAWS:
        errors.append(f"{run_name}: total draws {total} != {EXPECTED_DRAWS}")
    if sum(int(draws.get(b, -1)) for b in BUCKET_NAMES) != total:
        errors.append(f"{run_name}: sum(draws_per_bucket) != total draws")
    for b in BUCKET_NAMES:
        expected_actual = float(draws[b]) / float(total) if total > 0 else 0.0
        if abs(float(actual[b]) - expected_actual) > 1e-12:
            errors.append(f"{run_name}: actual[{b}] != draws/total")
        if b not in intended:
            errors.append(f"{run_name}: intended missing {b}")
    if abs(sum(float(intended[b]) for b in BUCKET_NAMES) - 1.0) > 1e-9:
        errors.append(f"{run_name}: intended distribution does not sum to 1")
    l1 = sum(abs(float(intended[b]) - float(actual[b])) for b in BUCKET_NAMES)
    if abs(l1 - float(exp.get("l1_bucket_distribution_error", -1.0))) > 1e-9:
        errors.append(f"{run_name}: L1 error inconsistent")
    max_err = max(abs(float(intended[b]) - float(actual[b])) for b in BUCKET_NAMES)
    if abs(max_err - float(exp.get("max_bucket_distribution_error", -1.0))) > 1e-9:
        errors.append(f"{run_name}: max bucket error inconsistent")
    return errors


def build_exposure_by_run(dataset: Mapping[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for arm in ARMS:
        for seed in SEEDS:
            run = next(r for r in dataset["runs"] if r["arm"] == arm and int(r["seed"]) == int(seed))
            summary = run["summary"]
            exp = summary["sampler_final_stats"]["exposure"]
            generic = summary.get("exposure_final", {})
            bucket_unique = int(exp["unique_blocks_sampled"])
            eligible = int(exp["eligible_blocks"])
            total = int(exp["total_draws"])
            draws = {b: int(exp["draws_per_bucket"][b]) for b in BUCKET_NAMES}
            actual = {b: float(exp["actual_bucket_distribution"][b]) for b in BUCKET_NAMES}
            intended = {b: float(exp["intended_bucket_distribution"][b]) for b in BUCKET_NAMES}
            errs = _validate_bucket_exposure(run["run_name"], exp)
            if int(generic.get("total_draws", -1)) != total:
                errs.append(f"{run['run_name']}: generic exposure total_draws differs")
            if int(generic.get("unique_examples_seen", -1)) != bucket_unique:
                errs.append(f"{run['run_name']}: generic unique_examples_seen differs from bucket tracker")
            row = {
                "run_name": run["run_name"],
                "arm": arm,
                "seed": int(seed),
                "total_draws": total,
                "eligible_blocks": eligible,
                "num_examples_total_including_probes": int(exp["num_examples_total"]),
                "unique_blocks_sampled": bucket_unique,
                "unique_fraction_of_eligible": float(bucket_unique) / float(eligible),
                "never_seen_blocks_eligible": int(exp["examples_never_seen"]),
                "never_seen_fraction": float(exp["never_seen_fraction"]),
                "repeat_draws": int(exp["repeat_draws"]),
                "repeat_rate": float(exp["repeat_rate"]),
                "exposure_entropy_nats": float(exp["exposure_entropy_nats"]),
                "max_exposure": int(exp["max_exposure"]),
                "min_exposure": int(exp["min_exposure"]),
                "mean_exposure": float(exp["mean_exposure"]),
                "max_over_mean_exposure": float(exp["max_over_mean_exposure"]),
                "bucket_exposure_entropy_nats": float(exp["bucket_exposure_entropy_nats"]),
                "l1_bucket_distribution_error": float(exp["l1_bucket_distribution_error"]),
                "max_bucket_distribution_error": float(exp["max_bucket_distribution_error"]),
                "intended_uniform_l1": sum(abs(intended[b] - 0.1) for b in BUCKET_NAMES),
                "actual_uniform_l1": sum(abs(actual[b] - 0.1) for b in BUCKET_NAMES),
                "draws_per_bucket": draws,
                "actual_bucket_distribution": actual,
                "intended_bucket_distribution": intended,
                "intended_minus_actual_abs": {
                    b: abs(intended[b] - actual[b]) for b in BUCKET_NAMES
                },
                "generic_trainer_exposure_crosscheck": {
                    "scope": "all_train_blocks",
                    "total_draws": int(generic.get("total_draws", -1)),
                    "unique_examples_seen": int(generic.get("unique_examples_seen", -1)),
                    "exposure_entropy_nats": float(generic.get("exposure_entropy_nats", float("nan"))),
                },
                "errors": errs,
            }
            rows.append(row)
    return rows


def build_exposure_by_arm(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    scalar_keys = [
        "unique_blocks_sampled", "unique_fraction_of_eligible",
        "never_seen_fraction", "repeat_draws", "repeat_rate",
        "exposure_entropy_nats", "max_exposure", "min_exposure",
        "mean_exposure", "max_over_mean_exposure",
        "bucket_exposure_entropy_nats", "l1_bucket_distribution_error",
        "max_bucket_distribution_error", "intended_uniform_l1",
        "actual_uniform_l1",
    ]
    by_arm: Dict[str, Any] = {}
    for arm in ARMS:
        arm_rows = [r for r in rows if r["arm"] == arm]
        agg: Dict[str, Any] = {"n": len(arm_rows)}
        for key in scalar_keys:
            agg[key] = summarize_values([float(r[key]) for r in arm_rows])
        for dist_key in ("actual_bucket_distribution", "intended_bucket_distribution", "draws_per_bucket"):
            agg[dist_key] = {
                b: summarize_values([float(r[dist_key][b]) for r in arm_rows])
                for b in BUCKET_NAMES
            }
        by_arm[arm] = agg
    return by_arm


def build_exposure_histories(dataset: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Cumulative exposure and intended-schedule snapshots at each eval."""
    rows: List[Dict[str, Any]] = []
    for arm in ARMS:
        for seed in SEEDS:
            run = next(r for r in dataset["runs"] if r["arm"] == arm and int(r["seed"]) == int(seed))
            for rec in run["sampler_history"]:
                exp = rec["sampler_exposure"]
                intended_cum = exp["intended_bucket_distribution"]
                actual_cum = exp["actual_bucket_distribution"]
                current = rec.get("current_distribution") or intended_cum
                l1_cum = sum(abs(float(intended_cum[b]) - float(actual_cum[b])) for b in BUCKET_NAMES)
                current_l1_uniform = sum(abs(float(current[b]) - 0.1) for b in BUCKET_NAMES)
                row = {
                    "run_name": run["run_name"],
                    "arm": arm,
                    "seed": int(seed),
                    "step": int(rec["step"]),
                    "tokens_seen": int(rec["tokens_seen"]),
                    "cumulative_draws": int(exp["total_draws"]),
                    "snapshot_index": int(rec.get("snapshot_index", rec.get("eval_index", len(rows)))),
                    "unique_blocks_sampled": int(exp["unique_blocks_sampled"]),
                    "never_seen_fraction": float(exp["never_seen_fraction"]),
                    "repeat_rate": float(exp["repeat_rate"]),
                    "exposure_entropy_nats": float(exp["exposure_entropy_nats"]),
                    "actual_cumulative_distribution": {
                        b: float(actual_cum[b]) for b in BUCKET_NAMES
                    },
                    "intended_cumulative_distribution": {
                        b: float(intended_cum[b]) for b in BUCKET_NAMES
                    },
                    "current_intended_distribution": {
                        b: float(current[b]) for b in BUCKET_NAMES
                    },
                    "l1_cumulative_intended_vs_actual": float(l1_cum),
                    "current_intended_vs_uniform_l1": float(current_l1_uniform),
                    "progress_fraction": rec.get("progress_fraction"),
                    "lambda": rec.get("lambda"),
                }
                rows.append(row)
    return rows


def summarize_schedule_vs_frequency(
    exposure_rows: Sequence[Mapping[str, Any]],
    history_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Quantify whether each arm changes temporal ordering and/or aggregate frequency."""
    out: Dict[str, Any] = {}
    for arm in ARMS:
        exp_arm = [r for r in exposure_rows if r["arm"] == arm]
        hist_arm = [r for r in history_rows if r["arm"] == arm]
        # Time-average snapshot L1 of instantaneous intended distribution vs uniform.
        per_run_schedule_l1: List[float] = []
        for seed in SEEDS:
            snapshots = [h for h in hist_arm if int(h["seed"]) == int(seed)]
            per_run_schedule_l1.append(mean([float(h["current_intended_vs_uniform_l1"]) for h in snapshots]))
        out[arm] = {
            "temporal_schedule": {
                "mean_snapshot_current_vs_uniform_l1": summarize_values(per_run_schedule_l1),
                "nonzero_schedule": any(v > 1e-9 for v in per_run_schedule_l1),
            },
            "aggregate_bucket_frequency": {
                "intended_uniform_l1": summarize_values(
                    [float(r["intended_uniform_l1"]) for r in exp_arm]
                ),
                "actual_uniform_l1": summarize_values(
                    [float(r["actual_uniform_l1"]) for r in exp_arm]
                ),
                "nonzero_aggregate_departure": any(
                    float(r["intended_uniform_l1"]) > 1e-6 for r in exp_arm
                ),
            },
        }
    # B and C share the same linear schedule shape with mirrored endpoints.
    # Their intended aggregate bucket frequencies are close but not exactly
    # equal (finite odd-horizon lambda grid; see summary below).
    by_arm = build_exposure_by_arm(exposure_rows)
    b_int = by_arm["B"]["intended_bucket_distribution"]
    c_int = by_arm["C"]["intended_bucket_distribution"]
    bc_diffs = [abs(b_int[b]["mean"] - c_int[b]["mean"]) for b in BUCKET_NAMES]
    out["B_vs_C_aggregate_intended_summary"] = {
        "max_abs_bucket_diff": max(bc_diffs),
        "l1_bucket_diff": sum(bc_diffs),
        "nearly_identical": max(bc_diffs) <= 0.001,
        "note": (
            "B and C share the same linear schedule shape with mirrored endpoints. "
            "Because 1,525 steps is finite and odd, the discrete lambda grid is not "
            "exactly symmetric around 0.5, so their intended cumulative bucket "
            "distributions differ by at most ~1.3e-4 per bucket (L1 ~6.6e-4); both "
            "strongly overweight easy/hard extremes and underweight middle buckets."
        ),
    }
    out["interpretation"] = (
        "A uses a constant uniform bucket distribution. B and C impose strong "
        "mirror-image temporal schedules AND, because p_easy is not symmetric "
        "around uniform, their time-averaged bucket frequencies are non-uniform "
        "and nearly identical (tiny finite-horizon asymmetry <=1.3e-4 per bucket). "
        "D starts uniform and makes small model-feedback-driven adjustments; its "
        "time-averaged bucket frequencies remain close to uniform. Thus B/C vs A "
        "changes both ordering and overall bucket frequency, whereas B vs C "
        "differs mainly in temporal direction. Any D effect is mainly adaptive "
        "temporal redistribution, with only small aggregate departure."
    )
    return out


def build_probe_loss_analysis(dataset: Mapping[str, Any]) -> Dict[str, Any]:
    per_run: Dict[str, Any] = {}
    for arm in ARMS:
        per_run[arm] = {}
        for seed in SEEDS:
            run = next(r for r in dataset["runs"] if r["arm"] == arm and int(r["seed"]) == int(seed))
            snapshots = []
            for idx, rec in enumerate(run["sampler_history"]):
                losses = {b: float(rec["probe_losses"][b]) for b in BUCKET_NAMES}
                snapshots.append({
                    "eval_index": idx,
                    "step": int(rec["step"]),
                    "tokens_seen": int(rec["tokens_seen"]),
                    "losses": losses,
                })
            first = snapshots[0]["losses"]
            final = snapshots[-1]["losses"]
            per_run[arm][str(seed)] = {
                "run_name": run["run_name"],
                "snapshots": snapshots,
                "first_eval": snapshots[0],
                "final_eval": snapshots[-1],
                "reduction_first_to_final": {
                    b: float(first[b] - final[b]) for b in BUCKET_NAMES
                },
            }

    by_arm_bucket: Dict[str, Any] = {}
    for arm in ARMS:
        by_arm_bucket[arm] = {}
        for b in BUCKET_NAMES:
            first_vals = [per_run[arm][str(s)]["first_eval"]["losses"][b] for s in SEEDS]
            final_vals = [per_run[arm][str(s)]["final_eval"]["losses"][b] for s in SEEDS]
            red_vals = [per_run[arm][str(s)]["reduction_first_to_final"][b] for s in SEEDS]
            by_arm_bucket[arm][b] = {
                "first_eval_loss": summarize_values(first_vals),
                "final_eval_loss": summarize_values(final_vals),
                "reduction_first_to_final": summarize_values(red_vals),
            }

    # Paired seeds A and D begin with identical uniform draws for the first 62
    # steps, so their probe losses at the first evaluation should match exactly.
    ad_first_eval_equal: Dict[str, Any] = {}
    for seed in SEEDS:
        a = per_run["A"][str(seed)]["first_eval"]["losses"]
        d = per_run["D"][str(seed)]["first_eval"]["losses"]
        max_diff = max(abs(a[b] - d[b]) for b in BUCKET_NAMES)
        ad_first_eval_equal[str(seed)] = {
            "max_abs_difference": float(max_diff),
            "exactly_identical": all(a[b] == d[b] for b in BUCKET_NAMES),
        }
    return {
        "definition": (
            "Probe loss = token-weighted mean next-token NLL (nats/target token) "
            "on the fixed 128 train-only probe blocks per difficulty bucket, "
            "evaluated with dropout disabled at every evaluation."
        ),
        "per_run": per_run,
        "by_arm_bucket": by_arm_bucket,
        "A_vs_D_first_eval_check": ad_first_eval_equal,
    }
