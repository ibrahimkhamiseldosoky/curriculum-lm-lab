"""Pre-registered and exploratory contrasts for the main matrix.

Primary endpoint: final full-validation cross-entropy (nats/target token).
H1-H3: arms B, C, D vs A on primary.  H4: arms B, C, D vs A on the
time-averaged periodic validation loss (24 fixed 1,024-block evals).
Secondary: final full-test loss.  Exploratory: B vs C and descriptive trend
analyses.  Decision rules implement protocol v1.0 exactly.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

from .load_results import ARMS, BUCKET_NAMES, SEEDS
from .metrics import (
    best_periodic,
    build_learning_curves,
    final_test_eval,
    final_validation_eval,
    get_run,
    periodic_curve,
    periodic_evals,
    periodic_mean,
)
from .statistics import (
    ALPHA,
    PRACTICAL_THRESHOLD_NATS,
    T_CRIT_DF2_975,
    mean,
    paired_contrast,
    pearson_correlation,
    sample_sd,
    spearman_correlation,
    summarize_differences,
    summarize_values,
)

X_VS_A = ("B", "C", "D")
HYPOTHESIS_BY_ARM = {"B": "H1", "C": "H2", "D": "H3"}
H4_HYPOTHESIS_BY_ARM = {"B": "H4_B", "C": "H4_C", "D": "H4_D"}
METRIC_PRIMARY = "final full-validation cross-entropy (nats/target token)"
METRIC_H4 = "time-averaged periodic validation loss (mean of 24 fixed 1,024-block evals)"
METRIC_TEST = "final full-test cross-entropy (nats/target token)"


def _per_arm_values(dataset: Mapping[str, Any], metric: str) -> Dict[str, Any]:
    """Extract a per-seed metric with per-arm descriptive summaries."""
    out: Dict[str, Any] = {}
    for arm in ARMS:
        values: Dict[str, float] = {}
        for seed in SEEDS:
            run = get_run(dataset, arm, int(seed))
            if metric == "final_validation":
                val = float(final_validation_eval(run)["loss"])
            elif metric == "final_test":
                val = float(final_test_eval(run)["loss"])
            elif metric == "periodic_mean":
                val = float(periodic_mean(run))
            elif metric == "best_periodic":
                val = float(best_periodic(run)["loss"])
            else:
                raise ValueError(f"unknown metric {metric!r}")
            values[str(int(seed))] = val
        vals_list = [values[str(s)] for s in SEEDS]
        out[arm] = {
            "per_seed": values,
            "summary": summarize_values(vals_list),
            "per_seed_list": [
                {"seed": int(s), "value": values[str(s)]} for s in SEEDS
            ],
        }
    return out


def _contrast_block(dataset: Mapping[str, Any], metric: str) -> Dict[str, Any]:
    by_arm = _per_arm_values(dataset, metric)
    contrasts: Dict[str, Any] = {}
    for arm in X_VS_A:
        a_by_seed = {int(s): by_arm["A"]["per_seed"][str(int(s))] for s in SEEDS}
        x_by_seed = {int(s): by_arm[arm]["per_seed"][str(int(s))] for s in SEEDS}
        c = paired_contrast(a_by_seed, x_by_seed, SEEDS, alternative_name=arm, baseline_name="A")
        c["hypothesis"] = HYPOTHESIS_BY_ARM.get(arm, "exploratory")
        c["interpretation"] = (
            "I_X(s) = L_A(s) - L_X(s); positive means arm X has lower (better) loss. "
            "Decision labels apply the frozen protocol rule to this metric."
        )
        c["mean_baseline"] = mean([r["baseline_loss"] for r in c["per_seed"]])
        c["mean_alternative"] = mean([r["alternative_loss"] for r in c["per_seed"]])
        c["mean_improvement_from_per_seed"] = mean([r["improvement"] for r in c["per_seed"]])
        contrasts[arm] = c

    # Exploratory B vs C: report L_B - L_C (negative = B lower/better).
    b = {int(s): by_arm["B"]["per_seed"][str(int(s))] for s in SEEDS}
    c_vals = {int(s): by_arm["C"]["per_seed"][str(int(s))] for s in SEEDS}
    diffs = [b[int(s)] - c_vals[int(s)] for s in SEEDS]
    bc = summarize_differences(diffs)
    bc["contrast"] = "L_B - L_C (negative = B lower/better, positive = C lower/better)"
    bc["exploratory_note"] = (
        "Not part of H1-H4; B and C have nearly identical aggregate intended bucket "
        "frequencies (<=1.3e-4 per-bucket difference) and differ mainly in schedule "
        "direction."
    )
    bc["per_seed"] = [
        {
            "seed": int(s),
            "B_loss": b[int(s)],
            "C_loss": c_vals[int(s)],
            "B_minus_C": b[int(s)] - c_vals[int(s)],
            "C_minus_B": c_vals[int(s)] - b[int(s)],
        }
        for s in SEEDS
    ]
    bc["mean_B_minus_C"] = mean(diffs)
    bc["mean_abs_difference"] = mean([abs(d) for d in diffs])
    bc["k_B_lower"] = sum(1 for d in diffs if d < 0.0)
    bc["k_equal"] = sum(1 for d in diffs if d == 0.0)
    return {
        "by_arm": by_arm,
        "contrasts": contrasts,
        "exploratory_B_vs_C": bc,
    }


def build_comparisons(dataset: Mapping[str, Any]) -> Dict[str, Any]:
    primary = _contrast_block(dataset, "final_validation")
    primary["metric"] = METRIC_PRIMARY

    # H4 uses the same rule on time-averaged periodic validation loss.
    h4 = _contrast_block(dataset, "periodic_mean")
    h4["metric"] = METRIC_H4
    for arm, c in h4["contrasts"].items():
        c["hypothesis"] = H4_HYPOTHESIS_BY_ARM[arm]
    h4["best_periodic_by_arm"] = _per_arm_values(dataset, "best_periodic")
    for arm in ARMS:
        details = []
        for seed in SEEDS:
            run = get_run(dataset, arm, int(seed))
            best = best_periodic(run)
            details.append({"seed": int(seed), **best})
        h4["best_periodic_by_arm"][arm]["per_seed_detail"] = details

    # Secondary full-test metric (same paired statistics/rule, labelled secondary).
    test = _contrast_block(dataset, "final_test")
    test["metric"] = METRIC_TEST
    test["role"] = "secondary / exploratory (not a primary or H4 confirmatory endpoint)"
    for arm, c in test["contrasts"].items():
        c["hypothesis"] = f"secondary_{arm}_vs_A"

    # Decision summary.
    decision_summary: Dict[str, Any] = {"primary_H1_H3": {}, "H4_learning_efficiency": {}}
    for arm in X_VS_A:
        c = primary["contrasts"][arm]
        decision_summary["primary_H1_H3"][HYPOTHESIS_BY_ARM[arm]] = {
            "arm": arm,
            "vs": "A",
            "metric": "primary_final_validation_loss",
            "mean_improvement_nats": c["mean"],
            "sd": c["sd"],
            "t": c["t"],
            "p": c["p"],
            "ci95": [c["ci95_low"], c["ci95_high"]],
            "k_improved_of_3": c["k_positive"],
            "sign_test_p": c["sign_test_p"],
            "practical_threshold_nats": PRACTICAL_THRESHOLD_NATS,
            "decision": c["decision"],
        }
        h = h4["contrasts"][arm]
        decision_summary["H4_learning_efficiency"][H4_HYPOTHESIS_BY_ARM[arm]] = {
            "arm": arm,
            "vs": "A",
            "metric": "time_averaged_periodic_validation_loss",
            "mean_improvement_nats": h["mean"],
            "sd": h["sd"],
            "t": h["t"],
            "p": h["p"],
            "ci95": [h["ci95_low"], h["ci95_high"]],
            "k_improved_of_3": h["k_positive"],
            "sign_test_p": h["sign_test_p"],
            "practical_threshold_nats": PRACTICAL_THRESHOLD_NATS,
            "decision": h["decision"],
        }
    decision_summary["secondary_test"] = {
        arm: {
            "mean_improvement_nats": test["contrasts"][arm]["mean"],
            "p": test["contrasts"][arm]["p"],
            "k_improved_of_3": test["contrasts"][arm]["k_positive"],
            "rule_decision_descriptive": test["contrasts"][arm]["decision"],
        }
        for arm in X_VS_A
    }
    decision_summary["exploratory_B_vs_C"] = {
        "primary_mean_B_minus_C": primary["exploratory_B_vs_C"]["mean_B_minus_C"],
        "primary_p": primary["exploratory_B_vs_C"]["p"],
        "h4_periodic_mean_B_minus_C": h4["exploratory_B_vs_C"]["mean_B_minus_C"],
        "h4_periodic_p": h4["exploratory_B_vs_C"]["p"],
        "secondary_test_mean_B_minus_C": test["exploratory_B_vs_C"]["mean_B_minus_C"],
        "secondary_test_p": test["exploratory_B_vs_C"]["p"],
        "k_B_better_primary": primary["exploratory_B_vs_C"]["k_B_lower"],
        "k_B_better_periodic": h4["exploratory_B_vs_C"]["k_B_lower"],
    }
    # Structural summary of how many confirmatory hypotheses met each decision.
    counts = {"Supported": 0, "Suggestive": 0, "Not supported": 0, "Contrary": 0}
    for block in (primary["contrasts"], h4["contrasts"]):
        for c in block.values():
            counts[c["decision"]] += 1
    decision_summary["decision_counts_H1_H4"] = counts
    decision_summary["practical_threshold_nats"] = PRACTICAL_THRESHOLD_NATS
    decision_summary["alpha"] = ALPHA
    decision_summary["t_critical_df2_two_sided_95"] = T_CRIT_DF2_975
    decision_summary["n_paired_seeds"] = len(SEEDS)
    decision_summary["note"] = (
        "n=3 paired seeds: decision labels follow protocol v1.0 mechanically, but "
        "p-values and intervals are low-powered and exploratory. Interpret effect "
        "sizes, seed consistency and uncertainty together."
    )

    # Curve-derived loss improvements relative to each run's own baseline seed:
    # for each arm, pair periodic mean with A at the same seed.
    paired_curve_improvements: Dict[str, Any] = {}
    for arm in X_VS_A:
        h = h4["contrasts"][arm]
        paired_curve_improvements[arm] = h["per_seed"]

    return {
        "protocol": {
            "version": "1.0",
            "practical_threshold_nats": PRACTICAL_THRESHOLD_NATS,
            "alpha": ALPHA,
            "t_critical_df2_two_sided_95": T_CRIT_DF2_975,
            "n_seeds": len(SEEDS),
            "decision_rule": (
                "Supported: mean>=0.02, all 3 seeds improve, two-sided paired t p<0.05. "
                "Suggestive: all 3 improve and mean>0 but mean<0.02 or p>=0.05. "
                "Contrary: mean<=-0.02 and all 3 worse. Otherwise Not supported."
            ),
        },
        "primary_final_validation": primary,
        "h4_periodic_learning_efficiency": h4,
        "secondary_final_test": test,
        "paired_curve_improvements": paired_curve_improvements,
        "decision_summary": decision_summary,
    }


def _run_exposure_fields(dataset: Mapping[str, Any], arm: str, seed: int) -> Dict[str, float]:
    run = get_run(dataset, arm, int(seed))
    exp = run["summary"]["sampler_final_stats"]["exposure"]
    hist = run["sampler_history"]
    snapshot_l1 = [
        sum(abs(float(h["current_distribution"][b]) - 0.1) for b in BUCKET_NAMES)
        for h in hist
        if h.get("current_distribution") is not None
    ]
    actual = exp["actual_bucket_distribution"]
    intended = exp["intended_bucket_distribution"]
    return {
        "mean_snapshot_intended_vs_uniform_l1": mean(snapshot_l1) if snapshot_l1 else 0.0,
        "max_snapshot_intended_vs_uniform_l1": max(snapshot_l1) if snapshot_l1 else 0.0,
        "final_intended_vs_uniform_l1": sum(abs(float(intended[b]) - 0.1) for b in BUCKET_NAMES),
        "final_actual_vs_uniform_l1": sum(abs(float(actual[b]) - 0.1) for b in BUCKET_NAMES),
        "final_intended_vs_actual_l1": float(exp["l1_bucket_distribution_error"]),
        "unique_fraction_of_eligible": float(exp["unique_blocks_sampled"]) / float(exp["eligible_blocks"]),
        "never_seen_fraction": float(exp["never_seen_fraction"]),
        "repeat_rate": float(exp["repeat_rate"]),
        "exposure_entropy_nats": float(exp["exposure_entropy_nats"]),
        "bucket_exposure_entropy_nats": float(exp["bucket_exposure_entropy_nats"]),
        "max_over_mean_exposure": float(exp["max_over_mean_exposure"]),
    }


def build_schedule_concentration_analysis(
    dataset: Mapping[str, Any], comparisons: Mapping[str, Any]
) -> Dict[str, Any]:
    """Descriptive link between schedule deviation/exposure and loss improvement.

    For each of the 12 runs, compute the paired improvement of its arm relative
    to arm A at the same seed (A's improvement is 0 by definition).  Then
    correlate run-level improvement with schedule deviation and exposure
    concentration descriptors.  These correlations are exploratory, n=12 (or
    n=9 for B/C/D) and confounded with arm identity; they are not causal tests.
    """
    primary_vals = comparisons["primary_final_validation"]["by_arm"]["A"]["per_seed"]
    h4_vals = comparisons["h4_periodic_learning_efficiency"]["by_arm"]["A"]["per_seed"]
    rows: List[Dict[str, Any]] = []
    for arm in ARMS:
        for seed in SEEDS:
            s = str(int(seed))
            p_arm = comparisons["primary_final_validation"]["by_arm"][arm]["per_seed"][s]
            h_arm = comparisons["h4_periodic_learning_efficiency"]["by_arm"][arm]["per_seed"][s]
            exp_fields = _run_exposure_fields(dataset, arm, int(seed))
            rows.append({
                "run_name": get_run(dataset, arm, int(seed))["run_name"],
                "arm": arm,
                "seed": int(seed),
                **exp_fields,
                "primary_final_validation_loss": p_arm,
                "primary_improvement_vs_A": float(primary_vals[s]) - float(p_arm),
                "periodic_mean_loss": h_arm,
                "periodic_improvement_vs_A": float(h4_vals[s]) - float(h_arm),
            })

    def corr_block(subset: Sequence[Mapping[str, Any]], x_key: str, y_key: str) -> Dict[str, Any]:
        xs = [float(r[x_key]) for r in subset]
        ys = [float(r[y_key]) for r in subset]
        return {
            "x": x_key,
            "y": y_key,
            "pearson": pearson_correlation(xs, ys),
            "spearman": spearman_correlation(xs, ys),
        }

    keys = [
        "mean_snapshot_intended_vs_uniform_l1",
        "final_intended_vs_uniform_l1",
        "final_intended_vs_actual_l1",
        "final_actual_vs_uniform_l1",
        "unique_fraction_of_eligible",
        "exposure_entropy_nats",
        "max_over_mean_exposure",
    ]
    y_keys = ["primary_improvement_vs_A", "periodic_improvement_vs_A"]
    all_rows = rows
    non_a_rows = [r for r in rows if r["arm"] != "A"]
    correlations: Dict[str, Any] = {"all_12_runs": {}, "B_C_D_9_runs": {}}
    for x_key in keys:
        for y_key in y_keys:
            correlations["all_12_runs"][f"{x_key}__vs__{y_key}"] = corr_block(all_rows, x_key, y_key)
            correlations["B_C_D_9_runs"][f"{x_key}__vs__{y_key}"] = corr_block(non_a_rows, x_key, y_key)
    return {
        "note": (
            "Exploratory descriptive correlations across run-level values. A's paired "
            "improvement is exactly 0 by definition; B and C share a high, mirror-image "
            "temporal schedule deviation and non-uniform aggregate intended frequencies, "
            "whereas D's schedule deviation is small. Do not interpret correlation as a "
            "causal mechanism without exposure-matched/static-distribution controls."
        ),
        "chosen_scatter_panels": [
            {
                "x": "mean_snapshot_intended_vs_uniform_l1",
                "y": "primary_improvement_vs_A",
                "label": "temporal schedule deviation vs final-validation improvement",
            },
            {
                "x": "mean_snapshot_intended_vs_uniform_l1",
                "y": "periodic_improvement_vs_A",
                "label": "temporal schedule deviation vs periodic-mean improvement",
            },
        ],
        "rows": rows,
        "correlations": correlations,
    }
