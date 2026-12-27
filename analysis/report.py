"""End-to-end main-experiment analysis driver.

Usage (from repository root, after the 12 main runs are complete/validated)::

    python -m analysis.report

It validates every run independently, builds the paired comparisons and
exposure/adaptive audits, writes the machine-readable dataset
(``results/analysis_main.json``), stable CSV tables
(``results/analysis_main/``), the 12 automated figures
(``results/figures/``) and a markdown summary of computed tables
(``results/analysis_main/summary_tables.md``).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .adaptive_analysis import build_adaptive_analysis
from .comparisons import (
    build_comparisons,
    build_schedule_concentration_analysis,
)
from .exposure_analysis import (
    build_exposure_by_arm,
    build_exposure_by_run,
    build_exposure_histories,
    build_probe_loss_analysis,
    summarize_schedule_vs_frequency,
)
from .load_results import (
    ARMS,
    BUCKET_NAMES,
    SEEDS,
    AnalysisDataError,
    write_csv,
)
from .metrics import (
    build_compute_summary,
    build_learning_curves,
    build_threshold_crossings,
    build_train_loss_checkpoints,
    build_training_curves,
)
from .statistics import mean, sample_sd, summarize_values
from .validate_results import (
    DEFAULT_MATRIX_REPORT,
    DEFAULT_RESULTS_DIR,
    build_validated_dataset,
)

DEFAULT_DATASET_OUT = DEFAULT_RESULTS_DIR / "analysis_main.json"
DEFAULT_TABLES_DIR = DEFAULT_RESULTS_DIR / "analysis_main"
DEFAULT_FIGURES_DIR = DEFAULT_RESULTS_DIR / "figures"


def _fmt(value: Any, digits: int = 6, signed: bool = False) -> str:
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if v != v:  # NaN
        return "NaN"
    if signed:
        return f"{v:+.{digits}f}"
    return f"{v:.{digits}f}"


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join("" if c is None else str(c) for c in row) + " |")
    return "\n".join(lines)


def compute_analysis(dataset: Mapping[str, Any]) -> Dict[str, Any]:
    """Build every derived analysis object from the validated dataset."""
    learning_curves = build_learning_curves(dataset)
    threshold_crossings = build_threshold_crossings(dataset)
    train_loss_checkpoints = build_train_loss_checkpoints(dataset)
    training_curves = build_training_curves(dataset)
    compute = build_compute_summary(dataset)

    exposure_rows = build_exposure_by_run(dataset)
    exposure_errors = [
        f"{row['run_name']}: {err}" for row in exposure_rows for err in row.get("errors", [])
    ]
    exposure_by_arm = build_exposure_by_arm(exposure_rows)
    exposure_history = build_exposure_histories(dataset)
    schedule_vs_frequency = summarize_schedule_vs_frequency(exposure_rows, exposure_history)
    probe_losses = build_probe_loss_analysis(dataset)
    exposure = {
        "rows": exposure_rows,
        "by_arm": exposure_by_arm,
        "history": exposure_history,
        "schedule_vs_frequency": schedule_vs_frequency,
        "probe_losses": probe_losses,
        "audit": {
            "n_exposure_rows": len(exposure_rows),
            "n_consistency_errors": len(exposure_errors),
            "consistency_errors": exposure_errors,
            "all_rows_consistent": len(exposure_errors) == 0,
        },
    }

    adaptive = build_adaptive_analysis(dataset)
    comparisons = build_comparisons(dataset)
    schedule_concentration = build_schedule_concentration_analysis(dataset, comparisons)

    integrity_checks = {
        "exposure_rows_consistent": len(exposure_errors) == 0,
        "adaptive_checks_all_pass": bool(adaptive.get("all_checks_pass")),
        "adaptive_total_fallbacks": int(adaptive.get("total_fallbacks", -1)),
        "adaptive_no_fallbacks": int(adaptive.get("total_fallbacks", -1)) == 0,
        "adaptive_and_a_probe_losses_identical_at_first_eval": all(
            bool(v.get("exactly_identical"))
            for v in probe_losses.get("A_vs_D_first_eval_check", {}).values()
        ),
        "B_C_intended_aggregate_nearly_identical": (
            bool(
                schedule_vs_frequency.get("B_vs_C_aggregate_intended_summary", {})
                .get("nearly_identical", False)
            )
        ),
        "all_expected_6_confirmatory_tests_present": len(comparisons["decision_summary"]["primary_H1_H3"]) == 3
        and len(comparisons["decision_summary"]["H4_learning_efficiency"]) == 3,
    }
    return {
        "learning_curves": learning_curves,
        "threshold_crossings": threshold_crossings,
        "train_loss_checkpoints": train_loss_checkpoints,
        "training_curves": training_curves,
        "compute": compute,
        "exposure": exposure,
        "adaptive": adaptive,
        "comparisons": comparisons,
        "schedule_concentration": schedule_concentration,
        "integrity_checks": integrity_checks,
    }


# ---------------------------------------------------------------------------
# CSV tables
# ---------------------------------------------------------------------------
def _per_run_map(dataset: Mapping[str, Any]) -> Dict[tuple, Mapping[str, Any]]:
    return {(r["arm"], int(r["seed"])): r for r in dataset["runs"]}


def write_tables(
    dataset: Mapping[str, Any],
    analysis: Mapping[str, Any],
    tables_dir: Path,
) -> Dict[str, str]:
    """Write stable, tidy CSV tables derived from the validated dataset."""
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}
    runs = _per_run_map(dataset)
    comp = analysis["comparisons"]

    def _write(name: str, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
        path = tables_dir / name
        write_csv(path, rows, fields)
        written[name] = f"results/analysis_main/{name}"

    # 1. One row per run: primary/secondary, exposure scalars, compute.
    exp_by_run = {
        (r["arm"], int(r["seed"])): r for r in analysis["exposure"]["rows"]
    }
    comp_by_run = {
        (r["arm"], int(r["seed"])): r for r in analysis["compute"]["per_run"]
    }
    lc = analysis["learning_curves"]["per_run"]
    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            run = runs[(arm, seed)]
            s = run["summary"]
            e = exp_by_run[(arm, seed)]
            c = comp_by_run[(arm, seed)]
            rows.append({
                "run_name": run["run_name"],
                "arm": arm,
                "seed": int(seed),
                "status": s["status"],
                "git_commit": run["metadata"]["git"]["commit"],
                "git_dirty": run["metadata"]["git"]["dirty"],
                "model_init_seed": s["model_init_seed"],
                "reconstructed_initial_state_sha256": run["provenance"]["reconstructed_initial_state_sha256"],
                "step": int(s["step"]),
                "tokens_seen": int(s["tokens_seen"]),
                "param_count": int(s["param_count"]),
                "final_validation_loss": float(s["final_validation_loss"]),
                "final_validation_perplexity": float(s["final_validation_perplexity"]),
                "final_test_loss": float(s["final_test_loss"]),
                "periodic_mean_loss": float(lc[arm][str(seed)]["periodic_mean_loss"]),
                "best_periodic_loss": float(lc[arm][str(seed)]["best_periodic"]["loss"]),
                "best_periodic_step": int(lc[arm][str(seed)]["best_periodic"]["step"]),
                "wall_time_seconds": float(s["wall_time_seconds"]),
                "train_time_seconds": float(s["train_time_seconds"]),
                "eval_time_seconds": float(s["eval_time_seconds"]),
                "post_train_finalization_seconds": float(c["post_train_finalization_seconds"]),
                "tokens_per_sec_overall": float(s["tokens_per_sec_overall"]),
                "peak_vram_mb": float(s["peak_vram_mb"]),
                "peak_rss_mb": float(c["peak_rss_mb"]),
                "eligible_blocks": int(e["eligible_blocks"]),
                "total_draws": int(e["total_draws"]),
                "unique_blocks_sampled": int(e["unique_blocks_sampled"]),
                "unique_fraction_of_eligible": float(e["unique_fraction_of_eligible"]),
                "never_seen_fraction": float(e["never_seen_fraction"]),
                "repeat_draws": int(e["repeat_draws"]),
                "repeat_rate": float(e["repeat_rate"]),
                "exposure_entropy_nats": float(e["exposure_entropy_nats"]),
                "bucket_exposure_entropy_nats": float(e["bucket_exposure_entropy_nats"]),
                "max_exposure": int(e["max_exposure"]),
                "min_exposure": int(e["min_exposure"]),
                "mean_exposure": float(e["mean_exposure"]),
                "max_over_mean_exposure": float(e["max_over_mean_exposure"]),
                "l1_bucket_distribution_error": float(e["l1_bucket_distribution_error"]),
                "max_bucket_distribution_error": float(e["max_bucket_distribution_error"]),
                "intended_uniform_l1": float(e["intended_uniform_l1"]),
                "actual_uniform_l1": float(e["actual_uniform_l1"]),
            })
    _write("runs.csv", rows, list(rows[0].keys()))

    # 2. Periodic validation long table.
    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            for p in lc[arm][str(seed)]["curve"]:
                rows.append({"arm": arm, "seed": int(seed), "run_name": lc[arm][str(seed)]["run_name"], **p})
    _write("periodic_validation.csv", rows, [
        "run_name", "arm", "seed", "eval_index", "step", "tokens_seen", "wall_s_at_eval",
        "loss", "perplexity", "blocks_evaluated", "tokens_evaluated",
    ])

    # 3. Primary/secondary per-seed values.
    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            lc_run = lc[arm][str(seed)]
            rows.append({
                "arm": arm,
                "seed": int(seed),
                "run_name": lc_run["run_name"],
                "final_validation_loss": float(lc_run["final_validation_loss"]),
                "final_validation_perplexity": float(lc_run["final_validation_perplexity"]),
                "final_test_loss": float(lc_run["final_test_loss"]),
                "periodic_mean_loss": float(lc_run["periodic_mean_loss"]),
                "best_periodic_loss": float(lc_run["best_periodic"]["loss"]),
                "best_periodic_step": int(lc_run["best_periodic"]["step"]),
                "best_periodic_tokens_seen": int(lc_run["best_periodic"]["tokens_seen"]),
            })
    _write("arm_seed_endpoints.csv", rows, list(rows[0].keys()))

    # 4. Paired contrast summary and per-seed long form.
    summary_rows = []
    per_seed_rows = []
    for endpoint, block in (
        ("primary_final_validation", comp["primary_final_validation"]),
        ("h4_periodic_learning_efficiency", comp["h4_periodic_learning_efficiency"]),
        ("secondary_final_test", comp["secondary_final_test"]),
    ):
        for arm in ("B", "C", "D"):
            c = block["contrasts"][arm]
            summary_rows.append({
                "endpoint": endpoint,
                "metric": block["metric"],
                "contrast": f"{arm}_vs_A",
                "alternative": arm,
                "baseline": "A",
                "hypothesis": c.get("hypothesis", ""),
                "n": c["n"],
                "mean_improvement_nats": c["mean"],
                "sd": c["sd"],
                "se": c["se"],
                "min": c["min"],
                "max": c["max"],
                "t": c["t"],
                "p": c["p"],
                "ci95_low": c["ci95_low"],
                "ci95_high": c["ci95_high"],
                "k_positive": c["k_positive"],
                "k_negative": c["k_negative"],
                "k_zero": c["k_zero"],
                "sign_test_p": c["sign_test_p"],
                "decision": c["decision"],
                "mean_baseline": c["mean_baseline"],
                "mean_alternative": c["mean_alternative"],
            })
            for row in c["per_seed"]:
                per_seed_rows.append({
                    "endpoint": endpoint,
                    "contrast": f"{arm}_vs_A",
                    "seed": int(row["seed"]),
                    "baseline_loss": float(row["baseline_loss"]),
                    "alternative_loss": float(row["alternative_loss"]),
                    "improvement": float(row["improvement"]),
                })
    _write("paired_contrasts.csv", summary_rows, list(summary_rows[0].keys()))
    _write("paired_per_seed.csv", per_seed_rows, list(per_seed_rows[0].keys()))

    # 5. Final bucket distributions long form.
    rows = []
    for e in analysis["exposure"]["rows"]:
        for b in BUCKET_NAMES:
            rows.append({
                "run_name": e["run_name"],
                "arm": e["arm"],
                "seed": e["seed"],
                "bucket": b,
                "bucket_index": int(b.split("_")[1]),
                "draws": int(e["draws_per_bucket"][b]),
                "actual": float(e["actual_bucket_distribution"][b]),
                "intended": float(e["intended_bucket_distribution"][b]),
                "abs_intended_minus_actual": abs(
                    float(e["intended_bucket_distribution"][b]) - float(e["actual_bucket_distribution"][b])
                ),
            })
    _write("bucket_distributions_final.csv", rows, list(rows[0].keys()))

    # 6. Exposure scalars per run.
    fields = [
        "run_name", "arm", "seed", "total_draws", "eligible_blocks",
        "num_examples_total_including_probes", "unique_blocks_sampled",
        "unique_fraction_of_eligible", "never_seen_blocks_eligible",
        "never_seen_fraction", "repeat_draws", "repeat_rate",
        "exposure_entropy_nats", "bucket_exposure_entropy_nats",
        "max_exposure", "min_exposure", "mean_exposure",
        "max_over_mean_exposure", "l1_bucket_distribution_error",
        "max_bucket_distribution_error", "intended_uniform_l1", "actual_uniform_l1",
    ]
    rows = [{k: e[k] for k in fields} for e in analysis["exposure"]["rows"]]
    _write("exposure_final.csv", rows, fields)

    # 7. Exposure history.
    rows = []
    for h in analysis["exposure"]["history"]:
        rows.append({
            "run_name": h["run_name"], "arm": h["arm"], "seed": h["seed"],
            "step": h["step"], "tokens_seen": h["tokens_seen"],
            "snapshot_index": h["snapshot_index"],
            "cumulative_draws": h["cumulative_draws"],
            "unique_blocks_sampled": int(h["unique_blocks_sampled"]),
            "never_seen_fraction": float(h["never_seen_fraction"]),
            "repeat_rate": float(h["repeat_rate"]),
            "exposure_entropy_nats": float(h["exposure_entropy_nats"]),
            "l1_cumulative_intended_vs_actual": h["l1_cumulative_intended_vs_actual"],
            "current_intended_vs_uniform_l1": h["current_intended_vs_uniform_l1"],
            "lambda": h.get("lambda"),
            "progress_fraction": h.get("progress_fraction"),
        })
    _write("exposure_history.csv", rows, list(rows[0].keys()))

    # 8. Probe losses long form.
    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            for snap in analysis["exposure"]["probe_losses"]["per_run"][arm][str(seed)]["snapshots"]:
                for b in BUCKET_NAMES:
                    rows.append({
                        "arm": arm, "seed": int(seed),
                        "eval_index": snap["eval_index"], "step": snap["step"],
                        "tokens_seen": snap["tokens_seen"], "bucket": b,
                        "probe_loss": float(snap["losses"][b]),
                    })
    _write("probe_losses_long.csv", rows, list(rows[0].keys()))

    # 9. Adaptive events long and wide.
    ad = analysis["adaptive"]
    rows = []
    for row in ad["long_rows"]:
        rows.append(row)
    if rows:
        _write("adaptive_events_long.csv", rows, list(rows[0].keys()))
    rows = []
    for ps in ad["per_seed"]:
        for b in BUCKET_NAMES:
            rows.append({
                "seed": ps["seed"], "bucket": b,
                "final_distribution": ps["final_distribution"][b],
                "final_smoothed_progress": ps["final_smoothed_progress"][b],
                "final_probe_loss": ps["final_probe_losses"][b],
                **{
                    f"prob_{k}": v.get(k) if isinstance(v, dict) else None
                    for k in ()
                },
            })
    if rows:
        _write("adaptive_final_distribution.csv", rows, [
            "seed", "bucket", "final_distribution", "final_smoothed_progress", "final_probe_loss",
        ])

    # 10. Compute per run.
    rows = [dict(r) for r in analysis["compute"]["per_run"]]
    _write("compute_runs.csv", rows, list(rows[0].keys()))

    # 11. Train-loss token checkpoints.
    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            for target, rec in analysis["train_loss_checkpoints"]["per_run"][arm][str(seed)].items():
                rows.append({"arm": arm, "seed": int(seed), "target_tokens": int(target), **rec})
    _write("train_loss_checkpoints.csv", rows, [
        "arm", "seed", "target_tokens", "logged_step", "logged_tokens_seen",
        "train_loss", "tokens_offset_from_target",
    ])

    # 12. Threshold crossings.
    rows = [dict(r) for r in analysis["threshold_crossings"]["per_run"]]
    _write("loss_threshold_crossings.csv", rows, list(rows[0].keys()))

    # 13. Schedule deviation/concentration rows.
    rows = [dict(r) for r in analysis["schedule_concentration"]["rows"]]
    _write("schedule_concentration_runs.csv", rows, list(rows[0].keys()))

    # 14. Generation metadata (all 50 records/run; qualitative only).
    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            run = runs[(arm, seed)]
            for g in run["generations"]:
                rows.append({
                    "run_name": run["run_name"], "arm": arm, "seed": int(seed),
                    "step": int(g["step"]), "tokens_seen": int(g["tokens_seen"]),
                    "prompt": g["prompt"], "completion": g["completion"],
                    "n_prompt_tokens": len(g["prompt_ids"]),
                    "n_completion_tokens": len(g["completion_ids"]),
                })
    _write("generations.csv", rows, list(rows[0].keys()))

    # 15. Final probe losses by arm/bucket (summary table).
    rows = []
    probe = analysis["exposure"]["probe_losses"]
    for arm in ARMS:
        for b in BUCKET_NAMES:
            d = probe["by_arm_bucket"][arm][b]
            rows.append({
                "arm": arm, "bucket": b,
                "first_eval_loss_mean": d["first_eval_loss"]["mean"],
                "first_eval_loss_sd": d["first_eval_loss"]["sd"],
                "final_eval_loss_mean": d["final_eval_loss"]["mean"],
                "final_eval_loss_sd": d["final_eval_loss"]["sd"],
                "reduction_mean": d["reduction_first_to_final"]["mean"],
                "reduction_sd": d["reduction_first_to_final"]["sd"],
            })
    _write("probe_loss_by_arm_bucket.csv", rows, list(rows[0].keys()))
    return written


# ---------------------------------------------------------------------------
# Markdown summary tables (computed values only; narrative lives in docs/)
# ---------------------------------------------------------------------------
def build_summary_markdown(
    dataset: Mapping[str, Any], analysis: Mapping[str, Any], figures_manifest: Optional[Mapping[str, Any]]
) -> str:
    comp = analysis["comparisons"]
    ds = comp["decision_summary"]
    out: List[str] = []
    out.append("# Main matrix: computed summary tables\n")
    out.append(
        "Generated programmatically by `python -m analysis.report` from the validated "
        "dataset; these tables feed `docs/main_experiment_report.md`. All losses are "
        "cross-entropy in nats per target token (lower is better); paired improvement "
        "`I_X(s) = L_A(s) - L_X(s)` is positive when arm X is better.\n"
    )
    out.append("## Provenance and inventory\n")
    out.append(f"- Validated runs: {len(dataset['runs'])} / 12; all checks passed: "
               f"{dataset['integrity']['all_checks_passed']}")
    out.append(f"- Expected frozen commit: `{dataset['expected_commit']}`; recorded commits: "
               f"{dataset['provenance']['git_commits']}; dirty values: "
               f"{dataset['provenance']['git_dirty_values']}")
    init = dataset["provenance"].get("initialization", {})
    out.append(f"- Reconstructed initial state hashes by seed: "
               f"`{json.dumps(init.get('initial_state_sha256_by_seed', {}), sort_keys=True)}`")
    out.append(f"- All arms share initial weights per seed: "
               f"{init.get('all_arms_share_initial_weights_per_seed')}")
    out.append("")
    rows = []
    for r in dataset["runs"]:
        s = r["summary"]
        rows.append([
            r["run_name"], r["arm"], r["seed"], s["status"],
            r["metadata"]["git"]["commit"][:7], r["metadata"]["git"]["dirty"],
            _fmt(s["final_validation_loss"], 6), _fmt(s["final_validation_perplexity"], 3),
            _fmt(s["final_test_loss"], 6), _fmt(s["wall_time_seconds"], 1),
            _fmt(s["peak_vram_mb"], 1),
        ])
    out.append(_md_table(
        ["run", "arm", "seed", "status", "commit", "dirty", "final val loss", "val ppl",
         "final test loss", "wall s", "peak VRAM MiB"],
        rows,
    ))

    out.append("\n## Primary endpoint: final full-validation loss (H1–H3)\n")
    rows = []
    for arm in ARMS:
        b = comp["primary_final_validation"]["by_arm"][arm]
        summary = b["summary"]
        rows.append([
            arm, _fmt(b["per_seed"]["101"], 6), _fmt(b["per_seed"]["202"], 6),
            _fmt(b["per_seed"]["303"], 6), _fmt(summary["mean"], 6),
            _fmt(summary["sd"], 6), _fmt(summary["min"], 6), _fmt(summary["max"], 6),
        ])
    out.append(_md_table(
        ["arm", "seed 101", "seed 202", "seed 303", "mean", "SD (n−1)", "min", "max"], rows
    ))
    out.append("\n### H1–H3 paired contrasts vs arm A\n")
    rows = []
    for arm, hyp in (("B", "H1"), ("C", "H2"), ("D", "H3")):
        c = comp["primary_final_validation"]["contrasts"][arm]
        rows.append([
            hyp, f"{arm}−A",
            " / ".join(_fmt(x["improvement"], 6, True) for x in c["per_seed"]),
            _fmt(c["mean"], 6, True), _fmt(c["sd"], 6),
            f"[{_fmt(c['ci95_low'], 6, True)}, {_fmt(c['ci95_high'], 6, True)}]",
            _fmt(c["t"], 3, True), _fmt(c["p"], 4),
            f"{c['k_positive']}/3", _fmt(c["sign_test_p"], 3), c["decision"],
        ])
    out.append(_md_table(
        ["hyp", "contrast", "I(101) / I(202) / I(303)", "mean I", "SD", "95% t CI",
         "t (df=2)", "p", "k improved", "sign-test p", "decision"],
        rows,
    ))
    out.append("\n### Exploratory B vs C (primary endpoint; L_B − L_C, negative favors B)\n")
    bc = comp["primary_final_validation"]["exploratory_B_vs_C"]
    out.append(_md_table(
        ["seeds", "L_B − L_C per seed", "mean", "SD", "95% CI", "t", "p", "B lower k/3"],
        [[
            "101/202/303",
            " / ".join(_fmt(x["B_minus_C"], 6, True) for x in bc["per_seed"]),
            _fmt(bc["mean"], 6, True), _fmt(bc["sd"], 6),
            f"[{_fmt(bc['ci95_low'], 6, True)}, {_fmt(bc['ci95_high'], 6, True)}]",
            _fmt(bc["t"], 3, True), _fmt(bc["p"], 4),
            f"{sum(1 for x in bc['per_seed'] if x['B_minus_C'] < 0)}/3",
        ]],
    ))

    out.append("\n## H4: time-averaged periodic validation loss (24 fixed-subset evals)\n")
    rows = []
    for arm in ARMS:
        b = comp["h4_periodic_learning_efficiency"]["by_arm"][arm]
        summary = b["summary"]
        rows.append([
            arm, _fmt(b["per_seed"]["101"], 6), _fmt(b["per_seed"]["202"], 6),
            _fmt(b["per_seed"]["303"], 6), _fmt(summary["mean"], 6),
            _fmt(summary["sd"], 6), _fmt(summary["min"], 6), _fmt(summary["max"], 6),
        ])
    out.append(_md_table(
        ["arm", "seed 101", "seed 202", "seed 303", "mean", "SD (n−1)", "min", "max"], rows
    ))
    out.append("\n### H4 paired contrasts vs arm A\n")
    rows = []
    for arm, hyp in (("B", "H4_B"), ("C", "H4_C"), ("D", "H4_D")):
        c = comp["h4_periodic_learning_efficiency"]["contrasts"][arm]
        rows.append([
            hyp, f"{arm}−A",
            " / ".join(_fmt(x["improvement"], 6, True) for x in c["per_seed"]),
            _fmt(c["mean"], 6, True), _fmt(c["sd"], 6),
            f"[{_fmt(c['ci95_low'], 6, True)}, {_fmt(c['ci95_high'], 6, True)}]",
            _fmt(c["t"], 3, True), _fmt(c["p"], 4),
            f"{c['k_positive']}/3", _fmt(c["sign_test_p"], 3), c["decision"],
        ])
    out.append(_md_table(
        ["hyp", "contrast", "I(101) / I(202) / I(303)", "mean I", "SD", "95% t CI",
         "t (df=2)", "p", "k improved", "sign-test p", "decision"],
        rows,
    ))
    out.append("\n### Best periodic validation loss by arm (exploratory secondary)\n")
    rows = []
    for arm in ARMS:
        b = comp["h4_periodic_learning_efficiency"]["best_periodic_by_arm"][arm]
        for d in b["per_seed_detail"]:
            rows.append([
                arm, d["seed"], _fmt(d["loss"], 6), _fmt(d["perplexity"], 3),
                d["step"], f"{d['tokens_seen']/1e6:.4f}M", _fmt(d["wall_s_at_eval"], 1),
            ])
    out.append(_md_table(
        ["arm", "seed", "best periodic loss", "ppl", "step", "tokens", "wall s at eval"], rows
    ))

    out.append("\n## Secondary endpoint: final full-test loss\n")
    rows = []
    for arm in ARMS:
        b = comp["secondary_final_test"]["by_arm"][arm]
        summary = b["summary"]
        rows.append([
            arm, _fmt(b["per_seed"]["101"], 6), _fmt(b["per_seed"]["202"], 6),
            _fmt(b["per_seed"]["303"], 6), _fmt(summary["mean"], 6),
            _fmt(summary["sd"], 6),
        ])
    out.append(_md_table(
        ["arm", "seed 101", "seed 202", "seed 303", "mean", "SD (n−1)"], rows
    ))
    rows = []
    for arm in ("B", "C", "D"):
        c = comp["secondary_final_test"]["contrasts"][arm]
        rows.append([
            f"{arm}−A",
            " / ".join(_fmt(x["improvement"], 6, True) for x in c["per_seed"]),
            _fmt(c["mean"], 6, True), _fmt(c["sd"], 6),
            f"[{_fmt(c['ci95_low'], 6, True)}, {_fmt(c['ci95_high'], 6, True)}]",
            _fmt(c["t"], 3, True), _fmt(c["p"], 4),
            f"{c['k_positive']}/3", _fmt(c["sign_test_p"], 3),
            c["decision"],
        ])
    out.append("\n" + _md_table(
        ["contrast", "I(101) / I(202) / I(303)", "mean I", "SD", "95% t CI",
         "t (df=2)", "p", "k improved", "sign-test p", "rule label (descriptive)"],
        rows,
    ))

    out.append("\n## Training loss at fixed token checkpoints (mean across seeds)\n")
    ck = analysis["train_loss_checkpoints"]["by_target"]
    targets = sorted(ck, key=lambda k: int(k))
    rows = []
    for arm in ARMS:
        rows.append([arm] + [_fmt(ck[t]["by_arm"][arm]["mean_train_loss"], 4) for t in targets])
    out.append(_md_table(["arm"] + [f"{int(t)/1e6:g}M tokens" for t in targets], rows))
    out.append("\nFinal logged training loss (step 1525; mean ± SD): " + "; ".join(
        f"{arm} {analysis['train_loss_checkpoints']['final_logged_train_loss'][arm]['mean']:.4f} ± "
        f"{analysis['train_loss_checkpoints']['final_logged_train_loss'][arm]['sd']:.4f}"
        for arm in ARMS
    ))
    out.append("\n### Exploratory loss-threshold crossing times (first periodic eval at/below threshold)\n")
    tc = analysis["threshold_crossings"]["summary_by_arm"]
    rows = []
    for t in analysis["threshold_crossings"]["thresholds_nats"]:
        row = [f"{t:.2f}"]
        for arm in ARMS:
            s = tc[str(t)][arm]
            if s["n_reached"] == 0:
                row.append(f"0/3 (never)")
            else:
                row.append(
                    f"{s['n_reached']}/3; mean {s['tokens_seen']['mean']/1e6:.3f}M tokens "
                    f"(step {s['step']['mean']:.1f}); wall {s['wall_s_at_eval']['mean']/60:.1f} min"
                )
        rows.append(row)
    out.append(_md_table(["loss threshold"] + list(ARMS), rows))

    out.append("\n## Final exposure audit (1,033,770 eligible blocks; 48,800 draws/run)\n")
    keys = [
        ("unique_blocks_sampled", "unique blocks", 1),
        ("unique_fraction_of_eligible", "unique fraction", 6),
        ("never_seen_fraction", "never-seen fraction", 6),
        ("repeat_rate", "repeat rate", 6),
        ("exposure_entropy_nats", "exposure entropy (nats)", 6),
        ("bucket_exposure_entropy_nats", "bucket entropy (nats)", 6),
        ("max_exposure", "max exposure", 1),
        ("max_over_mean_exposure", "max/mean exposure", 2),
        ("l1_bucket_distribution_error", "L1 intended vs actual", 6),
        ("intended_uniform_l1", "intended vs uniform L1", 6),
        ("actual_uniform_l1", "actual vs uniform L1", 6),
    ]
    rows = []
    for key, label, digits in keys:
        row = [label]
        for arm in ARMS:
            s = analysis["exposure"]["by_arm"][arm][key]
            row.append(f"{_fmt(s['mean'], digits)} ± {_fmt(s['sd'], digits)}")
        rows.append(row)
    out.append(_md_table(["metric (mean ± SD across 3 seeds)"] + list(ARMS), rows))

    out.append("\n### Final intended vs actual bucket probabilities (mean across seeds)\n")
    rows = []
    for b in BUCKET_NAMES:
        row = [b]
        for arm in ARMS:
            inten = analysis["exposure"]["by_arm"][arm]["intended_bucket_distribution"][b]["mean"]
            actual = analysis["exposure"]["by_arm"][arm]["actual_bucket_distribution"][b]["mean"]
            row.append(f"{inten:.4f} / {actual:.4f}")
        rows.append(row)
    out.append(_md_table(["bucket (intended / actual)"] + list(ARMS), rows))
    svf = analysis["exposure"]["schedule_vs_frequency"]
    out.append("\nTemporal schedule deviation (mean per-eval L1 of instantaneous intended "
               "distribution vs uniform, mean across seeds): " + "; ".join(
                   f"{arm} {svf[arm]['temporal_schedule']['mean_snapshot_current_vs_uniform_l1']['mean']:.4f}"
                   for arm in ARMS
               ))
    bc_sum = svf.get("B_vs_C_aggregate_intended_summary", {})
    out.append("\nB vs C aggregate intended frequency difference: max per-bucket difference "
               f"{bc_sum.get('max_abs_bucket_diff', float('nan')):.6f}, L1 "
               f"{bc_sum.get('l1_bucket_diff', float('nan')):.6f} (nearly identical finite-horizon "
               "asymmetry; both still far from uniform)")

    out.append("\n## Fixed train-only probe losses (nats/target; 128 blocks = 65,536 targets per bucket/eval)\n")
    probes = analysis["exposure"]["probe_losses"]
    rows = []
    for arm in ARMS:
        for b in BUCKET_NAMES:
            d = probes["by_arm_bucket"][arm][b]
            rows.append([
                arm, b, _fmt(d["first_eval_loss"]["mean"], 4),
                _fmt(d["final_eval_loss"]["mean"], 4),
                _fmt(d["final_eval_loss"]["sd"], 4),
                _fmt(d["reduction_first_to_final"]["mean"], 4),
            ])
    out.append(_md_table(
        ["arm", "bucket", "first eval mean", "final eval mean", "final SD", "reduction (first−final)"],
        rows,
    ))

    out.append("\n## Arm D adaptive trace audit\n")
    rows = []
    for ps in analysis["adaptive"]["per_seed"]:
        rows.append([
            ps["seed"], ps["n_events"], ps["n_baseline"], ps["n_updates"], ps["n_fallback"],
            ps["first_update_step"], ps["last_update_step"],
            _fmt(ps["probability_min_over_run"], 4), _fmt(ps["probability_max_over_run"], 4),
            _fmt(ps["mean_abs_deviation_from_uniform"], 4),
            _fmt(ps["max_abs_deviation_from_uniform"], 4),
            ps["checks"]["snapshot_current_distribution_matches_event"],
        ])
    out.append(_md_table(
        ["seed", "events", "baseline", "updates", "fallbacks", "first update step",
         "last update step", "min prob", "max prob", "mean |p−0.1|", "max |p−0.1|",
         "snapshots match updates"],
        rows,
    ))
    out.append("\nFinal adaptive intended distribution (mean across seeds): " + ", ".join(
        f"{b}={analysis['adaptive']['final_distribution_mean'][b]:.4f}" for b in BUCKET_NAMES
    ))
    out.append("\nA vs D first-evaluation probe-loss equality (identical init + first 62 batches): " +
               "; ".join(
                   f"seed {s}: max |diff|={v['max_abs_difference']:.1e}, identical={v['exactly_identical']}"
                   for s, v in probes["A_vs_D_first_eval_check"].items()
               ))

    out.append("\n## Compute (mean ± SD across 3 seeds; sequential single-GPU runs)\n")
    comp_rows = []
    for arm in ARMS:
        b = analysis["compute"]["by_arm"][arm]
        comp_rows.append([
            arm,
            f"{b['wall_time_seconds']['mean']:.1f} ± {b['wall_time_seconds']['sd']:.1f}",
            f"{b['train_time_non_eval_seconds']['mean']:.1f} ± {b['train_time_non_eval_seconds']['sd']:.1f}",
            f"{b['eval_time_seconds']['mean']:.1f} ± {b['eval_time_seconds']['sd']:.1f}",
            f"{b['post_train_finalization_seconds']['mean']:.2f} ± {b['post_train_finalization_seconds']['sd']:.2f}",
            f"{b['overall_tokens_per_sec']['mean']:.0f} ± {b['overall_tokens_per_sec']['sd']:.0f}",
            f"{b['peak_vram_mb']['mean']:.1f} ± {b['peak_vram_mb']['sd']:.1f}",
            f"{b['max_vram_reserved_mb']['mean']:.1f} ± {b['max_vram_reserved_mb']['sd']:.1f}",
            f"{b['peak_rss_mb']['mean']:.1f} ± {b['peak_rss_mb']['sd']:.1f}",
        ])
    out.append(_md_table(
        ["arm", "wall s", "train/non-eval s", "eval s", "finalization s",
         "overall tok/s", "peak VRAM MiB", "max reserved MiB", "peak RSS MB"],
        comp_rows,
    ))
    out.append("\nNote: sampler-only wall time was not instrumented separately; "
               "train/non-eval includes sampler/data work, setup, periodic checkpoints and logging.")

    out.append("\n## Exploratory schedule deviation / concentration correlations\n")
    sc = analysis["schedule_concentration"]
    rows = []
    for name in (
        "mean_snapshot_intended_vs_uniform_l1",
        "final_intended_vs_uniform_l1",
        "final_intended_vs_actual_l1",
        "final_actual_vs_uniform_l1",
        "unique_fraction_of_eligible",
        "exposure_entropy_nats",
        "max_over_mean_exposure",
    ):
        for ykey in ("primary_improvement_vs_A", "periodic_improvement_vs_A"):
            key = f"{name}__vs__{ykey}"
            c12 = sc["correlations"]["all_12_runs"][key]
            c9 = sc["correlations"]["B_C_D_9_runs"][key]
            rows.append([
                name, ykey,
                _fmt(c12["pearson"].get("r"), 3, True), _fmt(c12["spearman"].get("rho"), 3, True),
                _fmt(c9["pearson"].get("r"), 3, True), _fmt(c9["spearman"].get("rho"), 3, True),
            ])
    out.append(_md_table(
        ["x", "y", "Pearson r (12)", "Spearman ρ (12)", "Pearson r (9)", "Spearman ρ (9)"], rows
    ))
    out.append("\nThese correlations are descriptive only and confounded with arm identity; "
               "n=9 excludes baseline A whose paired improvement is identically zero.")

    out.append("\n## Pre-registered decision summary\n")
    rows = []
    for k, v in ds["primary_H1_H3"].items():
        rows.append([k, v["metric"], f"{v['arm']} vs A", _fmt(v["mean_improvement_nats"], 6, True),
                     _fmt(v["p"], 4), f"{v['k_improved_of_3']}/3", v["decision"]])
    for k, v in ds["H4_learning_efficiency"].items():
        rows.append([k, v["metric"], f"{v['arm']} vs A", _fmt(v["mean_improvement_nats"], 6, True),
                     _fmt(v["p"], 4), f"{v['k_improved_of_3']}/3", v["decision"]])
    out.append(_md_table(
        ["hypothesis", "metric", "contrast", "mean improvement", "p", "k improved", "decision"], rows
    ))
    out.append(f"\nDecision counts across H1–H4: {ds['decision_counts_H1_H4']}")
    out.append(f"\nPractical threshold: {ds['practical_threshold_nats']} nats; alpha={ds['alpha']}; "
               f"t critical (df=2, two-sided 95%) = {ds['t_critical_df2_two_sided_95']:.4f}; n=3 paired seeds. "
               "With n=3, p-values and intervals are exploratory/low-powered.")

    out.append("\n## Integrity checks\n")
    for k, v in analysis["integrity_checks"].items():
        out.append(f"- {k}: {v}")
    out.append(f"- dataset all_checks_passed: {dataset['integrity']['all_checks_passed']}")
    out.append(f"- excluded runs: {dataset['integrity']['excluded_runs']}")
    out.append(f"- unexpected main_ directories: {dataset['integrity']['unexpected_main_directories']}")
    if figures_manifest:
        out.append("\n## Figures\n")
        for f in figures_manifest["figures"]:
            out.append(f"{f['number']}. `{f['path']}` — {f['title']}")
    out.append("")
    return "\n".join(out)


def run_report(
    *,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    matrix_report: Path = DEFAULT_MATRIX_REPORT,
    dataset_out: Path = DEFAULT_DATASET_OUT,
    tables_dir: Path = DEFAULT_TABLES_DIR,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    generate_figures: bool = True,
    check_initial_weights: bool = True,
) -> Dict[str, Any]:
    started = time.time()
    dataset = build_validated_dataset(
        results_dir,
        matrix_report,
        output_path=None,
        check_initial_weights=check_initial_weights,
        strict=True,
    )
    analysis = compute_analysis(dataset)
    failed = [
        k for k, v in analysis["integrity_checks"].items()
        if isinstance(v, bool) and k != "adaptive_total_fallbacks" and not v
    ]
    if int(analysis["integrity_checks"]["adaptive_total_fallbacks"]) != 0:
        failed.append("adaptive_total_fallbacks")
    if failed:
        raise AnalysisDataError(f"analysis integrity checks failed: {failed}")

    figures_manifest = None
    if generate_figures:
        from .plots import build_figures

        figures_manifest = build_figures(dataset, analysis, figures_dir)

    tables_written = write_tables(dataset, analysis, tables_dir)
    summary_md = build_summary_markdown(dataset, analysis, figures_manifest)
    (Path(tables_dir) / "summary_tables.md").write_text(summary_md + "\n", encoding="utf-8")
    tables_written["summary_tables.md"] = "results/analysis_main/summary_tables.md"

    figures_manifest_path = "results/figures/manifest.json" if figures_manifest else None
    if figures_manifest:
        tables_written["figures/manifest.json"] = "results/figures/manifest.json"

    payload = dict(dataset)
    payload.update({
        "schema_version": 1,
        "analysis": analysis,
        "figures_manifest": figures_manifest,
        "tables": tables_written,
        "generated_by": "python -m analysis.report",
        "generation_elapsed_seconds": float(time.time() - started),
        "analysis_integrity_checks": analysis["integrity_checks"],
        "integrity": {
            **dataset["integrity"],
            "analysis_checks_passed": not failed,
            "figures_generated": 0 if figures_manifest is None else int(figures_manifest["n_figures"]),
        },
    })
    dataset_out = Path(dataset_out)
    dataset_out.parent.mkdir(parents=True, exist_ok=True)
    # indent=1 keeps a large machine-readable artifact compact yet diffable.
    dataset_out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return payload


def _console_summary(payload: Mapping[str, Any], out_path: Path) -> None:
    print("Validated main matrix:", len(payload["runs"]), "runs; all checks passed:",
          payload["integrity"]["all_checks_passed"])
    print("Provenance commit:", payload["provenance"]["git_commits"],
          "dirty:", payload["provenance"]["git_dirty_values"])
    init = payload["provenance"].get("initialization", {})
    print("Initial-weight equivalence per seed:", init.get("all_arms_share_initial_weights_per_seed"),
          init.get("initial_state_sha256_by_seed"))
    comp = payload["analysis"]["comparisons"]
    print("\nPrimary final validation losses (mean across seeds):")
    for arm in ARMS:
        s = comp["primary_final_validation"]["by_arm"][arm]["summary"]
        print(f"  {arm}: {s['mean']:.6f} (SD {s['sd']:.6f})")
    print("\nPre-registered decisions:")
    for block in ("primary_H1_H3", "H4_learning_efficiency"):
        for hyp, v in comp["decision_summary"][block].items():
            print(f"  {hyp}: mean {v['mean_improvement_nats']:+.6f} nats, "
                  f"CI [{v['ci95'][0]:+.6f}, {v['ci95'][1]:+.6f}], p={v['p']:.4f}, "
                  f"k={v['k_improved_of_3']}/3, sign p={v['sign_test_p']:.3f} -> {v['decision']}")
    print("\nExploratory B vs C (primary):",
          f"mean B-C {comp['decision_summary']['exploratory_B_vs_C']['primary_mean_B_minus_C']:+.6f}",
          "p=", f"{comp['decision_summary']['exploratory_B_vs_C']['primary_p']:.4f}")
    print("\nAnalysis integrity checks:", payload["analysis"]["integrity_checks"])
    print("Figures:", payload["integrity"]["figures_generated"])
    print("Output:", out_path, f"({out_path.stat().st_size/1024:.1f} KiB)")
    print(f"Elapsed: {payload['generation_elapsed_seconds']:.1f}s")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Run complete validated main-matrix analysis")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--matrix-report", default=str(DEFAULT_MATRIX_REPORT))
    parser.add_argument("--out", default=str(DEFAULT_DATASET_OUT),
                        help="combined validated dataset + analysis JSON")
    parser.add_argument("--tables-dir", default=str(DEFAULT_TABLES_DIR))
    parser.add_argument("--figures-dir", default=str(DEFAULT_FIGURES_DIR))
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--skip-initial-weights", action="store_true",
                        help="skip CPU reconstruction/hash of initial model weights")
    args = parser.parse_args(argv)
    try:
        payload = run_report(
            results_dir=Path(args.results_dir),
            matrix_report=Path(args.matrix_report),
            dataset_out=Path(args.out),
            tables_dir=Path(args.tables_dir),
            figures_dir=Path(args.figures_dir),
            generate_figures=not args.no_figures,
            check_initial_weights=not args.skip_initial_weights,
        )
    except AnalysisDataError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    _console_summary(payload, Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
