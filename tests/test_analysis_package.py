"""Tests for the reproducible main-experiment analysis package.

These tests use a small, fully synthetic 12-run dataset so they do not depend
on the (gitignored) multi-GB experiment results.  The real-run gate is
re-executed by ``python -m analysis.report`` / ``python -m
analysis.validate_results`` against ``results/matrix_main.json``.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest

from analysis import plots
from analysis.load_results import ARMS, BUCKET_NAMES, SEEDS
from analysis.metrics import centered_moving_average
from analysis.report import (
    build_summary_markdown,
    compute_analysis,
    write_tables,
)
from analysis.statistics import (
    PRACTICAL_THRESHOLD_NATS,
    T_CRIT_DF2_975,
    decide_hypothesis,
    paired_contrast,
    pearson_correlation,
    sample_sd,
    sign_test_two_sided,
    spearman_correlation,
    summarize_differences,
    two_sided_t_p_df2,
)

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


# ---------------------------------------------------------------------------
# Statistics and decision rules
# ---------------------------------------------------------------------------
def test_t_p_value_and_critical_value_match_protocol():
    assert two_sided_t_p_df2(0.0) == pytest.approx(1.0)
    # At the tabulated two-sided 5% critical value for df=2, p should be 0.05.
    assert two_sided_t_p_df2(T_CRIT_DF2_975) == pytest.approx(0.05, abs=1e-10)
    assert two_sided_t_p_df2(-T_CRIT_DF2_975) == pytest.approx(0.05, abs=1e-10)
    assert two_sided_t_p_df2(float("inf")) == 0.0
    assert math.isnan(two_sided_t_p_df2(float("nan")))


def test_summarize_differences_and_sign_test():
    diffs = [0.05, 0.03, 0.07]
    s = summarize_differences(diffs)
    assert s["n"] == 3
    assert s["mean"] == pytest.approx(0.05)
    assert s["sd"] == pytest.approx(0.02)
    assert s["se"] == pytest.approx(0.02 / math.sqrt(3))
    assert s["ci95_low"] == pytest.approx(0.05 - T_CRIT_DF2_975 * 0.02 / math.sqrt(3))
    assert s["k_positive"] == 3 and s["k_negative"] == 0 and s["k_zero"] == 0
    assert s["sign_test_p"] == pytest.approx(0.25)
    assert sign_test_two_sided([0.1, -0.2, 0.3, -0.4]) == pytest.approx(1.0)
    # Zero differences are excluded; with one non-zero pair two-sided p=1.
    assert sign_test_two_sided([0.1, 0.0, 0.0]) == pytest.approx(1.0)
    assert sign_test_two_sided([0.0, 0.0, 0.0]) == pytest.approx(1.0)


def test_protocol_decision_rule_boundaries():
    # Supported: mean >= 0.02, all 3 positive, two-sided p < 0.05.
    s = summarize_differences([0.03, 0.032, 0.034])
    assert decide_hypothesis(s) == "Supported"
    # Suggestive: all improve but mean below practical threshold.
    assert decide_hypothesis(summarize_differences([0.01, 0.02, 0.025])) == "Suggestive"
    # Suggestive: all improve with mean > 0, even when p >= 0.05 (n=3).
    assert decide_hypothesis(summarize_differences([0.001, 0.003, 0.002])) == "Suggestive"
    # Not supported: inconsistent signs even with positive mean.
    assert decide_hypothesis(summarize_differences([-0.01, 0.05, 0.09])) == "Not supported"
    # Contrary: mean <= -0.02 and all 3 worse.
    assert decide_hypothesis(summarize_differences([-0.02, -0.03, -0.04])) == "Contrary"
    # Not supported when mean <= -0.02 but not all seeds worse.
    assert decide_hypothesis(summarize_differences([-0.05, -0.05, 0.10])) == "Not supported"
    # Not supported unless all three paired differences are strictly positive.
    assert decide_hypothesis(summarize_differences([0.0, 0.01, 0.02])) == "Not supported"


def test_paired_contrast_orientation_and_improvement():
    a = {101: 2.4, 202: 2.5, 303: 2.6}
    x = {101: 2.38, 202: 2.49, 303: 2.58}
    c = paired_contrast(a, x, SEEDS, alternative_name="B")
    assert c["mean"] == pytest.approx(0.05 / 3.0)
    assert [r["improvement"] for r in c["per_seed"]] == pytest.approx([0.02, 0.01, 0.02])
    assert c["decision"] == "Suggestive"
    assert c["alternative"] == "B" and c["baseline"] == "A"


def test_correlations_match_hand_computed_values():
    xs = [1.0, 2.0, 3.0, 4.0]
    ys = [2.0, 4.0, 6.0, 8.0]
    assert pearson_correlation(xs, ys)["r"] == pytest.approx(1.0)
    assert spearman_correlation(xs, ys)["rho"] == pytest.approx(1.0)
    assert pearson_correlation(xs, [-2.0, -4.0, -6.0, -8.0])["r"] == pytest.approx(-1.0)
    assert pearson_correlation([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])["r"] is None
    assert spearman_correlation([1.0, 2.0], [1.0, 2.0])["rho"] is None


def test_centered_moving_average_endpoints():
    assert centered_moving_average([1, 2, 3, 4, 5], 5) == pytest.approx([2.0, 2.5, 3.0, 3.5, 4.0])
    assert centered_moving_average([], 5) == []


# ---------------------------------------------------------------------------
# Synthetic validated dataset (12 runs, minimal but schema-complete)
# ---------------------------------------------------------------------------
def _bucket_intended(arm: str) -> dict:
    if arm in ("B", "C"):
        # Shared non-uniform aggregate intended distribution.
        raw = [0.127, 0.108, 0.095, 0.087, 0.083, 0.083, 0.087, 0.095, 0.109, 0.126]
    else:
        raw = [0.1] * 10
    total = sum(raw)
    return {b: v / total for b, v in zip(BUCKET_NAMES, raw)}


def _make_run(arm: str, seed: int, final_val: float, final_test: float, base: float,
              intended: dict, draws: dict, probe0: dict) -> dict:
    run_name = f"main_{arm}_seed{seed}_25M"
    n_periodic = 24
    periodic_steps = [62 + 61 * i for i in range(n_periodic)]
    all_eval_steps = periodic_steps + [1525]
    periodic_losses = {}
    for i, step in enumerate(periodic_steps):
        frac = (i + 1) / n_periodic
        periodic_losses[step] = base - 2.4 * (1.0 - math.exp(-2.1 * frac)) - 0.08 * frac
        # Make arm-specific effects visible while keeping ordering stable.
        periodic_losses[step] += {
            "A": 0.0, "B": -0.015 * frac, "C": 0.006 * frac, "D": -0.004 * frac,
        }[arm]
    evals = []
    for step in periodic_steps:
        evals.append({
            "split": "validation", "step": step, "tokens_seen": step * 16384,
            "loss": periodic_losses[step], "perplexity": math.exp(periodic_losses[step]),
            "blocks_evaluated": 1024, "tokens_evaluated": 1024 * 512,
            "elapsed_s": 10.0 + step * 0.016,
        })
    evals.append({
        "split": "validation", "step": 1525, "tokens_seen": 1525 * 16384,
        "loss": final_val, "perplexity": math.exp(final_val),
        "blocks_evaluated": 10558, "tokens_evaluated": 10558 * 512,
        "elapsed_s": 10.0 + 1525 * 0.016 + 5.0,
    })
    evals.append({
        "split": "test", "step": 1525, "tokens_seen": 1525 * 16384,
        "loss": final_test, "perplexity": math.exp(final_test),
        "blocks_evaluated": 10477, "tokens_evaluated": 10477 * 512,
    })

    metrics = []
    for step in list(range(10, 1521, 10)) + [1525]:
        frac = step / 1525.0
        metrics.append({
            "step": step, "tokens_seen": step * 16384,
            "train_loss": 2.55 - 1.2 * (1.0 - math.exp(-2.8 * frac)) + {"A": 0.0, "B": -0.01, "C": 0.004, "D": -0.003}[arm],
            "lr": 3e-4, "grad_norm": 0.7,
            "step_time_s": 0.145, "tokens_per_sec": 113000.0,
            "elapsed_s": 5.0 + step * 0.15,
            "ram_rss_mb": 1380.0, "vram_allocated_mb": 4300.0,
            "vram_reserved_mb": 4900.0, "vram_peak_mb": 4457.0,
        })

    total = 48800
    actual = {b: draws[b] / total for b in BUCKET_NAMES}
    l1 = sum(abs(intended[b] - actual[b]) for b in BUCKET_NAMES)
    max_err = max(abs(intended[b] - actual[b]) for b in BUCKET_NAMES)
    unique = 40000 + seed % 7 + {"A": 0, "B": 2, "C": 1, "D": 3}[arm]
    eligible = 1_033_770
    sampler_final_exposure = {
        "total_draws": total,
        "eligible_blocks": eligible,
        "num_examples_total": 1_035_050,
        "unique_blocks_sampled": unique,
        "examples_never_seen": eligible - unique,
        "never_seen_fraction": (eligible - unique) / eligible,
        "repeat_draws": total - unique,
        "repeat_rate": (total - unique) / total,
        "exposure_entropy_nats": 10.65 + 0.01 * (seed % 3),
        "bucket_exposure_entropy_nats": 2.301 + 0.001 * (seed % 3),
        "max_exposure": 4,
        "min_exposure": 0,
        "mean_exposure": total / eligible,
        "max_over_mean_exposure": 4.0 / (total / eligible),
        "draws_per_bucket": dict(draws),
        "actual_bucket_distribution": actual,
        "intended_bucket_distribution": dict(intended),
        "l1_bucket_distribution_error": l1,
        "max_bucket_distribution_error": max_err,
    }
    summary = {
        "status": "completed",
        "run_name": run_name,
        "arm": arm,
        "seed": seed,
        "model_init_seed": seed,
        "sampler_config": {},
        "git": {"commit": "synthetic", "dirty": False},
        "step": 1525,
        "tokens_seen": 24_985_600,
        "total_steps": 1525,
        "max_tokens": 25_000_000,
        "budget_planned_tokens": 24_985_600,
        "param_count": 10_104_960,
        "final_validation_loss": final_val,
        "final_validation_perplexity": math.exp(final_val),
        "final_test_loss": final_test,
        "wall_time_seconds": 430.0 + {"A": 0, "B": -8, "C": 5, "D": -15}[arm],
        "train_time_seconds": 270.0 + {"A": 0, "B": -4, "C": 3, "D": -8}[arm],
        "eval_time_seconds": 155.0,
        "tokens_per_sec_overall": 24_985_600 / (430.0 + {"A": 0, "B": -8, "C": 5, "D": -15}[arm]),
        "peak_vram_mb": 4457.0,
        "sampler_final_stats": {"type": {"A": "random", "B": "easy_to_hard", "C": "hard_to_easy", "D": "adaptive"}[arm],
                                "exposure": sampler_final_exposure},
        "exposure_final": {
            "total_draws": total,
            "unique_examples_seen": unique,
            "exposure_entropy_nats": 10.3,
        },
        "final_checkpoint": "checkpoints/final.pt",
    }

    sampler_history = []
    for idx, step in enumerate(all_eval_steps):
        frac = idx / (len(all_eval_steps) - 1)
        exp = {
            "total_draws": step * 32,
            "unique_blocks_sampled": int(step * 32 * (1 - 0.65 * frac)),
            "never_seen_fraction": 0.97 + 0.02 * frac,
            "repeat_rate": 0.005 + 0.01 * frac,
            "exposure_entropy_nats": 8.0 + 2.5 * frac,
            "intended_bucket_distribution": dict(intended),
            "actual_bucket_distribution": dict(actual),
        }
        probe = {}
        for b_idx, b in enumerate(BUCKET_NAMES):
            base_b = probe0[b]
            probe[b] = base_b - (0.6 + 0.08 * b_idx) * frac + (0.0 if step != 62 else 0.0)
        # Small arm-specific probe deviation over time (never at first evaluation).
        if step != 62:
            probe["bucket_00"] += {"A": 0.0, "B": -0.01, "C": 0.002, "D": -0.003}[arm] * frac
            probe["bucket_09"] += {"A": 0.0, "B": 0.002, "C": 0.005, "D": 0.001}[arm] * frac
        # Current distribution snapshots: A/B/C schedules, D adaptive trace below.
        if arm in ("B", "C"):
            lam = frac
            if arm == "B":
                current = {b: (1 - lam) * (0.22 if i == 0 else 0.1) + lam * (0.22 if i == 9 else 0.1)
                           for i, b in enumerate(BUCKET_NAMES)}
                # Normalize because illustrative endpoints sum > 1.
                current = {b: 0.1 + (0.12 if (b == "bucket_00" and lam < 0.5) else 0.0)
                           for b in BUCKET_NAMES}
            else:
                current = {b: 0.1 + (0.12 if (b == "bucket_09" and lam < 0.5) else 0.0)
                           for b in BUCKET_NAMES}
        else:
            current = {b: 0.1 for b in BUCKET_NAMES}
        snap = {
            "eval_index": idx,
            "step": step,
            "tokens_seen": step * 16384,
            "probe_losses": probe,
            "sampler_exposure": exp,
            "current_distribution": current,
            "progress_fraction": frac,
            "lambda": frac,
            "last_update": None,
        }
        sampler_history.append(snap)

    # Arm D adaptive trace: baseline at step 62, updates at every later eval.
    if arm == "D":
        for idx, snap in enumerate(sampler_history):
            step = snap["step"]
            is_baseline = step == 62
            if is_baseline:
                dist = {b: 0.1 for b in BUCKET_NAMES}
                raw = {b: 0.0 for b in BUCKET_NAMES}
                smoothed = {b: 0.0 for b in BUCKET_NAMES}
                p_prog = {b: 0.1 for b in BUCKET_NAMES}
                mixed = {b: 0.1 for b in BUCKET_NAMES}
                kind = "baseline"
            else:
                raw = {b: 0.2 + 0.01 * i for i, b in enumerate(BUCKET_NAMES)}
                smoothed = {b: raw[b] * (1 - 0.5 ** idx) for b in BUCKET_NAMES}
                total_s = sum(smoothed.values())
                p_prog = {b: smoothed[b] / total_s for b in BUCKET_NAMES}
                mixed = {b: 0.8 * p_prog[b] + 0.2 * 0.1 for b in BUCKET_NAMES}
                dist = {b: min(0.25, max(0.02, mixed[b])) for b in BUCKET_NAMES}
                ssum = sum(dist.values())
                dist = {b: v / ssum for b, v in dist.items()}
                kind = "update"
            lu = {
                "kind": kind, "step": step, "tokens_seen": step * 16384,
                "probe_losses": dict(snap["probe_losses"]),
                "raw_progress": raw, "smoothed_progress": smoothed,
                "progress_distribution": p_prog, "mixed_distribution": mixed,
                "distribution": dist, "fallback": False, "updated": not is_baseline,
            }
            snap["last_update"] = lu
            snap["current_distribution"] = dict(dist)

    return {
        "run_name": run_name,
        "arm": arm,
        "seed": seed,
        "run_dir": str(Path("results") / run_name),
        "summary": summary,
        "metadata": {"git": {"commit": "synthetic", "dirty": False}},
        "evals": evals,
        "metrics": metrics,
        "sampler_history": sampler_history,
        "sampler_stats": [],
        "generations": [
            {"step": 62, "tokens_seen": 62 * 16384, "prompt": "Once upon a time",
             "completion": "there was a dog.", "prompt_ids": [1, 2], "completion_ids": [3, 4]},
            {"step": 1525, "tokens_seen": 24_985_600, "prompt": "The little dog",
             "completion": "ran in the park.", "prompt_ids": [1, 2], "completion_ids": [3, 4]},
        ],
        "provenance": {
            "reconstructed_initial_state_sha256": f"seed-{seed}-hash",
            "checkpoints": {},
        },
    }


@pytest.fixture(scope="module")
def synthetic_dataset():
    runs = []
    for seed in SEEDS:
        # Shared initial probe losses per seed; A and D first-eval probes must match.
        probe0 = {b: 4.2 + 0.13 * i + 0.001 * seed for i, b in enumerate(BUCKET_NAMES)}
        for arm in ARMS:
            intended = _bucket_intended(arm)
            # Multinomial-like deterministic draws near intended.
            draws = {}
            remaining = 48800
            for i, b in enumerate(BUCKET_NAMES):
                if i == len(BUCKET_NAMES) - 1:
                    draws[b] = remaining
                else:
                    d = int(round(48800 * intended[b]))
                    draws[b] = d
                    remaining -= d
            base = 2.42 + 0.004 * (seed - 101) / 101.0
            # Arm effects; deliberately modest so decisions span rules.
            final_val = base + {"A": 0.0, "B": -0.025, "C": 0.008, "D": -0.006}[arm] + 0.0005 * (seed - 101) / 101.0
            final_test = final_val + 0.002 + {"A": 0.0, "B": 0.0002, "C": -0.0002, "D": 0.0001}[arm]
            runs.append(_make_run(arm, seed, final_val, final_test, base, intended, draws, probe0))
    return {
        "schema_version": 1,
        "runs": runs,
        "integrity": {"all_checks_passed": True, "excluded_runs": [], "unexpected_main_directories": []},
        "expected_commit": "synthetic",
        "provenance": {"git_commits": ["synthetic"], "git_dirty_values": [False],
                       "initialization": {"all_arms_share_initial_weights_per_seed": True,
                                          "initial_state_sha256_by_seed": {str(s): f"seed-{s}-hash" for s in SEEDS}}},
        "matrix_summary": {},
        "status_counts": {},
        "arms": list(ARMS),
        "seeds": list(SEEDS),
    }


def test_compute_analysis_end_to_end(synthetic_dataset):
    analysis = compute_analysis(synthetic_dataset)
    checks = analysis["integrity_checks"]
    assert checks["exposure_rows_consistent"] is True
    assert checks["adaptive_checks_all_pass"] is True
    assert checks["adaptive_total_fallbacks"] == 0
    assert checks["adaptive_no_fallbacks"] is True
    assert checks["adaptive_and_a_probe_losses_identical_at_first_eval"] is True
    assert checks["B_C_intended_aggregate_nearly_identical"] is True
    assert checks["all_expected_6_confirmatory_tests_present"] is True

    comp = analysis["comparisons"]
    primary = comp["decision_summary"]["primary_H1_H3"]
    assert set(primary) == {"H1", "H2", "H3"}
    # Synthetic B consistently improves by 0.025 nats with tiny SD; should be supported.
    assert primary["H1"]["mean_improvement_nats"] == pytest.approx(0.025, abs=0.002)
    assert primary["H1"]["decision"] in ("Supported", "Suggestive")
    # All contrasts report per-seed counts and exact sign test p.
    assert primary["H1"]["k_improved_of_3"] == 3
    assert primary["H1"]["sign_test_p"] == pytest.approx(0.25)
    # H4 time-averaged periodic loss in synthetic arms favors B.
    assert comp["h4_periodic_learning_efficiency"]["contrasts"]["B"]["mean"] > 0
    # Exposure schedule descriptors exist.
    svf = analysis["exposure"]["schedule_vs_frequency"]
    assert svf["B_vs_C_aggregate_intended_summary"]["nearly_identical"] is True
    assert analysis["exposure"]["by_arm"]["B"]["intended_uniform_l1"]["mean"] > 0.05
    assert analysis["exposure"]["by_arm"]["A"]["intended_uniform_l1"]["mean"] == pytest.approx(0.0)
    # Adaptive trace checks.
    assert analysis["adaptive"]["total_fallbacks"] == 0
    assert len(analysis["adaptive"]["per_seed"]) == 3
    assert all(ps["n_updates"] == 24 for ps in analysis["adaptive"]["per_seed"])
    # Schedule concentration correlation structure.
    sc = analysis["schedule_concentration"]
    assert len(sc["rows"]) == 12
    assert "all_12_runs" in sc["correlations"]


def test_write_tables_and_markdown(synthetic_dataset, tmp_path):
    analysis = compute_analysis(synthetic_dataset)
    tables = write_tables(synthetic_dataset, analysis, tmp_path)
    assert len(tables) == 17
    for rel in tables.values():
        name = Path(rel).name
        assert (tmp_path / name).is_file()
        assert (tmp_path / name).stat().st_size > 0
    md = build_summary_markdown(synthetic_dataset, analysis, None)
    assert "Primary endpoint" in md
    assert "H1" in md and "H2" in md and "H3" in md and "H4" in md
    assert "adaptive trace audit" in md
    assert "Pre-registered decision summary" in md


def test_all_12_figures_and_manifest_generate(synthetic_dataset, tmp_path):
    analysis = compute_analysis(synthetic_dataset)
    manifest = plots.build_figures(synthetic_dataset, analysis, tmp_path)
    assert manifest["n_figures"] == 12
    assert manifest["dataset_runs"] == 12
    assert len(plots.FIGURES) == 12
    seen = set()
    for spec, entry in zip(plots.FIGURES, manifest["figures"]):
        assert entry["filename"] == spec["filename"]
        assert entry["number"] == spec["number"]
        path = tmp_path / entry["filename"]
        assert path.is_file() and path.stat().st_size > 10_000
        assert entry["caption"] and entry["source"]
        seen.add(entry["filename"])
    assert len(seen) == 12
    assert (tmp_path / "manifest.json").is_file()
