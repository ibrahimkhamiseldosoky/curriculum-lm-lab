"""Publication-ready automated figures for the main experiment.

Every figure is generated from the validated dataset and derived analysis
objects produced by :mod:`analysis.report`; nothing is hand-edited.  The module
also writes a machine-readable manifest with figure captions and source field
references so the report and figures stay traceable.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from .load_results import ARMS, BUCKET_NAMES, EXPECTED_COMMIT, SEEDS  # noqa: E402
from .statistics import mean, sample_sd  # noqa: E402

ARM_LABELS = {
    "A": "A · Uniform random (baseline)",
    "B": "B · Easy-to-hard",
    "C": "C · Hard-to-easy",
    "D": "D · Adaptive learning progress",
}
ARM_COLORS = {
    "A": "#4B5563",  # slate gray
    "B": "#2563EB",  # blue
    "C": "#D9480F",  # burnt orange
    "D": "#047857",  # green
}
SEED_COLORS = {101: "#1D4ED8", 202: "#B45309", 303: "#6D28D9"}
SEED_MARKERS = {101: "o", 202: "s", 303: "^"}

FIGURE_DPI = 180


def _setup_style() -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "figure.titlesize": 12,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
    })


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _arm_tick_colors(ax: plt.Axes) -> None:
    for tick, arm in zip(ax.get_xticklabels(), ARMS):
        tick.set_color(ARM_COLORS[arm])


# ---------------------------------------------------------------------------
# Figure 1: periodic validation loss by arm and seed
# ---------------------------------------------------------------------------
def fig01_validation_curves_by_seed(dataset, analysis, path: Path) -> None:
    per_run = analysis["learning_curves"]["per_run"]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.0), sharex=True, sharey=True)
    for ax, arm in zip(axes.flat, ARMS):
        for seed in SEEDS:
            curve = per_run[arm][str(seed)]["curve"]
            x = [p["tokens_seen"] / 1e6 for p in curve]
            y = [p["loss"] for p in curve]
            ax.plot(
                x, y, lw=1.35, ms=3.0, marker=SEED_MARKERS[seed],
                color=SEED_COLORS[seed], alpha=0.9, label=f"seed {seed}",
            )
        ax.set_title(ARM_LABELS[arm], color=ARM_COLORS[arm], fontweight="bold")
        ax.grid(True, alpha=0.25)
    axes[1, 0].set_xlabel("Training tokens (millions)")
    axes[1, 1].set_xlabel("Training tokens (millions)")
    axes[0, 0].set_ylabel("Periodic validation loss (nats / target)")
    axes[1, 0].set_ylabel("Periodic validation loss (nats / target)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle(
        "Periodic validation loss on the fixed 1,024-block subset, by arm and seed",
        y=1.045,
    )
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------------------
# Figure 2: periodic validation mean +/- SD by arm
# ---------------------------------------------------------------------------
def fig02_validation_curves_by_arm(dataset, analysis, path: Path) -> None:
    agg = analysis["learning_curves"]["by_arm_curve"]
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    short_labels = {
        "A": "A · Uniform random",
        "B": "B · Easy-to-hard",
        "C": "C · Hard-to-easy",
        "D": "D · Adaptive",
    }
    for arm in ARMS:
        a = agg[arm]
        x = np.asarray(a["tokens_seen"], dtype=float) / 1e6
        mu = np.asarray(a["loss_mean"], dtype=float)
        sd = np.asarray(a["loss_sd"], dtype=float)
        ax.fill_between(x, mu - sd, mu + sd, color=ARM_COLORS[arm], alpha=0.13, linewidth=0)
        ax.plot(
            x, mu, color=ARM_COLORS[arm], lw=2.2, marker="o", ms=3.2,
            label=f"{short_labels[arm]} — 24M mean {mu[-1]:.4f}",
        )
    ax.set_xlabel("Training tokens (millions)")
    ax.set_ylabel("Periodic validation loss (nats / target)")
    ax.set_title("Periodic validation loss by arm: mean ± 1 SD across 3 seeds")
    ax.set_xlim(left=0)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------------------
# Figure 3: periodic validation loss vs wall-clock time
# ---------------------------------------------------------------------------
def fig03_validation_vs_wallclock(dataset, analysis, path: Path) -> None:
    per_run = analysis["learning_curves"]["per_run"]
    agg = analysis["learning_curves"]["by_arm_curve"]
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    for arm in ARMS:
        # Faint individual seed trajectories.
        for seed in SEEDS:
            curve = per_run[arm][str(seed)]["curve"]
            ax.plot(
                [p["wall_s_at_eval"] / 60.0 for p in curve],
                [p["loss"] for p in curve],
                color=ARM_COLORS[arm], alpha=0.16, lw=0.9,
            )
        ax.plot(
            [w / 60.0 for w in agg[arm]["wall_s_mean"]],
            agg[arm]["loss_mean"],
            color=ARM_COLORS[arm], lw=2.2, marker="o", ms=3.0,
            label=f"{ARM_LABELS[arm]} (mean; faint = seeds)",
        )
    ax.set_xlabel("Cumulative wall-clock at evaluation (minutes)")
    ax.set_ylabel("Periodic validation loss (nats / target)")
    ax.set_title("Periodic validation loss vs cumulative wall-clock time")
    ax.set_xlim(left=0)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------------------
# Figure 4: final validation and test loss, paired by seed
# ---------------------------------------------------------------------------
def fig04_final_losses_paired(dataset, analysis, path: Path) -> None:
    comp = analysis["comparisons"]
    specs = [
        ("primary_final_validation", "Final full-validation loss (primary; 10,558 blocks)"),
        ("secondary_final_test", "Final full-test loss (secondary; 10,477 blocks)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.0))
    xs = np.arange(len(ARMS), dtype=float)
    for ax, (key, title) in zip(axes, specs):
        by_arm = comp[key]["by_arm"]
        # Paired seed trajectories.
        for seed in SEEDS:
            vals = [float(by_arm[a]["per_seed"][str(seed)]) for a in ARMS]
            ax.plot(
                xs, vals, color=SEED_COLORS[seed], marker=SEED_MARKERS[seed],
                ms=6.0, lw=1.15, alpha=0.9, label=f"seed {seed}",
            )
        means = [float(by_arm[a]["summary"]["mean"]) for a in ARMS]
        sds = [float(by_arm[a]["summary"]["sd"]) for a in ARMS]
        ax.errorbar(
            xs + 0.10, means, yerr=sds, fmt="D", color="black", ms=5.0,
            capsize=3.0, elinewidth=1.2, label="mean ± SD", zorder=5,
        )
        ax.set_xticks(xs)
        ax.set_xticklabels(ARMS, fontweight="bold")
        _arm_tick_colors(ax)
        ax.set_xlim(-0.35, len(ARMS) - 0.45)
        ax.set_title(title)
        ax.set_ylabel("Cross-entropy loss (nats / target)")
        ax.margins(y=0.18)
    axes[0].legend(loc="best", frameon=True, framealpha=0.92)
    fig.suptitle("Final losses by arm, paired by seed (lines connect identical seeds)", y=1.02)
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------------------
# Figure 5: paired improvement forest plots with 95% CIs
# ---------------------------------------------------------------------------
def fig05_paired_improvements_forest(dataset, analysis, path: Path) -> None:
    comp = analysis["comparisons"]
    panels = [
        (
            "Primary final validation (H1–H3)",
            comp["primary_final_validation"]["contrasts"],
            ["H1 · B vs A", "H2 · C vs A", "H3 · D vs A"],
        ),
        (
            "H4 time-averaged periodic validation",
            comp["h4_periodic_learning_efficiency"]["contrasts"],
            ["H4 · B vs A", "H4 · C vs A", "H4 · D vs A"],
        ),
        (
            "Secondary final test loss (not confirmatory)",
            comp["secondary_final_test"]["contrasts"],
            ["B vs A", "C vs A", "D vs A"],
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))
    for ax, (title, contrasts, row_labels) in zip(axes, panels):
        ys = [2, 1, 0]
        # Shade negligible/opposite zone and draw threshold lines.
        ax.axvspan(-0.02, 0.02, color="#9CA3AF", alpha=0.12, lw=0)
        ax.axvline(0.0, color="black", lw=1.0)
        ax.axvline(0.02, color="#047857", ls="--", lw=1.0)
        ax.axvline(-0.02, color="#B91C1C", ls="--", lw=1.0)
        los, his = [], []
        for y, arm, row_label in zip(ys, ("B", "C", "D"), row_labels):
            c = contrasts[arm]
            m, lo, hi = float(c["mean"]), float(c["ci95_low"]), float(c["ci95_high"])
            los.append(lo)
            his.append(hi)
            ax.errorbar(
                m, y, xerr=[[m - lo], [hi - m]], fmt="o", color=ARM_COLORS[arm],
                ms=6.5, capsize=4, elinewidth=1.8, zorder=4,
            )
            ax.plot([m], [y], marker="o", color=ARM_COLORS[arm], ms=6.5, zorder=5)
        lo_min = min(min(los), -0.02)
        hi_max = max(max(his), 0.02)
        span = max(hi_max - lo_min, 0.02)
        x_left = lo_min - 0.12 * span
        x_right = hi_max + 1.35 * span
        ax.set_xlim(x_left, x_right)
        for y, arm, row_label in zip(ys, ("B", "C", "D"), row_labels):
            c = contrasts[arm]
            txt = (
                f"{float(c['mean']):+.4f} [{float(c['ci95_low']):+.4f}, {float(c['ci95_high']):+.4f}]\n"
                f"p={float(c['p']):.3f}, k={int(c['k_positive'])}/3, {c['decision']}"
            )
            x_text = max(float(c["ci95_high"]), 0.02) + 0.05 * span
            ax.text(x_text, y, txt, va="center", ha="left", fontsize=7.2, color="#111827")
        ax.set_yticks(ys)
        ax.set_yticklabels(row_labels)
        ax.set_ylim(-0.65, 2.65)
        ax.set_title(title)
        ax.set_xlabel("Paired improvement $L_A - L_X$ (nats/target; >0 favors X)")
        ax.grid(axis="x", alpha=0.25)
        ax.grid(axis="y", visible=False)
    handles = [
        Line2D([0], [0], color="black", lw=1.0, label="zero"),
        Line2D([0], [0], color="#047857", ls="--", lw=1.0, label="+0.02 nats practical threshold"),
        Line2D([0], [0], color="#B91C1C", ls="--", lw=1.0, label="−0.02 nats contrary threshold"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(
        "Paired improvements vs arm A (n=3 seeds; error bars: 95% t CI, df=2)",
        y=1.03,
    )
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------------------
# Figure 6: training loss curves and fixed-token checkpoints
# ---------------------------------------------------------------------------
def fig06_training_loss(dataset, analysis, path: Path) -> None:
    tc = analysis["training_curves"]
    checkpoints = analysis["train_loss_checkpoints"]["by_target"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0))

    ax = axes[0]
    for arm in ARMS:
        for seed in SEEDS:
            curve = tc["per_run"][arm][str(seed)]["curve"]
            ax.plot(
                [r["tokens_seen"] / 1e6 for r in curve],
                [r["train_loss"] for r in curve],
                color=ARM_COLORS[arm], alpha=0.13, lw=0.8,
            )
        a = tc["by_arm"][arm]
        ax.plot(
            np.asarray(a["tokens_seen"], dtype=float) / 1e6,
            a["train_loss_mean_smoothed5"],
            color=ARM_COLORS[arm], lw=2.1, label=ARM_LABELS[arm],
        )
    ax.set_xlabel("Training tokens (millions)")
    ax.set_ylabel("Training loss (nats / target, logged interval mean)")
    ax.set_title("Training loss: centered 5-point moving average of seed mean")
    ax.set_xlim(left=0)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    ax = axes[1]
    targets = sorted(int(k) for k in checkpoints)
    x = np.asarray(targets, dtype=float) / 1e6
    offsets = {"A": -0.09, "B": -0.03, "C": 0.03, "D": 0.09}
    for arm in ARMS:
        vals_mean = [mean(checkpoints[str(t)]["by_arm"][arm]["values"]) for t in targets]
        vals_sd = [sample_sd(checkpoints[str(t)]["by_arm"][arm]["values"]) for t in targets]
        ax.errorbar(
            x + offsets[arm], vals_mean, yerr=vals_sd, color=ARM_COLORS[arm],
            marker="o", ms=4.5, lw=1.6, capsize=3, label=ARM_LABELS[arm],
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t/1e6:g}M" for t in targets])
    ax.set_xlabel("Nearest logged token checkpoint")
    ax.set_ylabel("Training loss (nats / target)")
    ax.set_title("Training loss at fixed token checkpoints (mean ± SD, n=3)")
    ax.legend(loc="best", frameon=True, framealpha=0.92)
    fig.suptitle("Training loss across arms (logged every 10 steps; final log at step 1525)", y=1.02)
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------------------
# Figure 7: final actual vs intended bucket distributions
# ---------------------------------------------------------------------------
def fig07_bucket_distributions(dataset, analysis, path: Path) -> None:
    rows = analysis["exposure"]["rows"]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.2), sharey=True)
    xs = np.arange(len(BUCKET_NAMES), dtype=float)
    rng = np.random.default_rng(7)
    for ax, arm in zip(axes.flat, ARMS):
        arm_rows = [r for r in rows if r["arm"] == arm]
        actual_mean = [
            mean([float(r["actual_bucket_distribution"][b]) for r in arm_rows]) for b in BUCKET_NAMES
        ]
        intended_mean = [
            mean([float(r["intended_bucket_distribution"][b]) for r in arm_rows]) for b in BUCKET_NAMES
        ]
        l1_vals = [float(r["l1_bucket_distribution_error"]) for r in arm_rows]
        ax.bar(
            xs, actual_mean, width=0.72, color=ARM_COLORS[arm], alpha=0.58,
            edgecolor=ARM_COLORS[arm], linewidth=0.8, label="Actual (mean of 3 seeds)",
        )
        # Individual seed actual values.
        for i, r in enumerate(arm_rows):
            jitter = (i - 1) * 0.13
            vals = [float(r["actual_bucket_distribution"][b]) for b in BUCKET_NAMES]
            ax.scatter(
                xs + jitter, vals, s=16, facecolors="none", edgecolors="#111827",
                linewidths=0.8, zorder=4,
                label="Individual seeds (actual)" if i == 0 else None,
            )
        ax.plot(
            xs, intended_mean, color="#111827", ls="--", marker="o", ms=3.6,
            lw=1.3, label="Intended cumulative (mean)", zorder=5,
        )
        ax.axhline(0.1, color="#6B7280", ls=":", lw=1.2, label="Uniform 0.1")
        ax.set_title(
            f"{ARM_LABELS[arm]}\nmean L1 intended−actual = {mean(l1_vals):.4f}",
            color=ARM_COLORS[arm],
        )
        ax.set_xticks(xs)
        ax.set_xticklabels([str(i) for i in range(10)])
        ax.set_xlim(-0.55, 9.55)
        ax.grid(axis="x", visible=False)
    axes[1, 0].set_xlabel("Difficulty bucket (0 = easiest … 9 = hardest)")
    axes[1, 1].set_xlabel("Difficulty bucket (0 = easiest … 9 = hardest)")
    axes[0, 0].set_ylabel("Fraction of 48,800 draws")
    axes[1, 0].set_ylabel("Fraction of 48,800 draws")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.015))
    fig.suptitle(
        "Final cumulative bucket distributions: actual vs intended (48,800 draws per run)",
        y=1.065,
    )
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------------------
# Figure 8: cumulative coverage and exposure entropy over training
# ---------------------------------------------------------------------------
def fig08_exposure_trajectory(dataset, analysis, path: Path) -> None:
    history = analysis["exposure"]["history"]
    steps = sorted({int(h["step"]) for h in history})
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.9), sharex=True)
    for ax, key, ylabel, title in (
        (
            axes[0], "coverage", "Fraction of eligible blocks seen at least once",
            "Cumulative eligible-pool coverage",
        ),
        (
            axes[1], "entropy", "Exposure entropy (nats)",
            "Cumulative exposure entropy",
        ),
    ):
        for arm in ARMS:
            mean_vals = []
            for seed in SEEDS:
                vals = []
                for step in steps:
                    match = [
                        h for h in history
                        if h["arm"] == arm and int(h["seed"]) == int(seed) and int(h["step"]) == step
                    ]
                    if not match:
                        vals.append(float("nan"))
                        continue
                    hist_rec = match[0]
                    if key == "coverage":
                        vals.append(1.0 - float(hist_rec["never_seen_fraction"]))
                    else:
                        vals.append(float(hist_rec["exposure_entropy_nats"]))
                mean_vals.append(vals)
                ax.plot(
                    [s * 16384 / 1e6 for s in steps], vals,
                    color=ARM_COLORS[arm], alpha=0.16, lw=0.8,
                )
            arr = np.asarray(mean_vals, dtype=float)
            with np.errstate(invalid="ignore"):
                mu = np.nanmean(arr, axis=0)
            ax.plot(
                [s * 16384 / 1e6 for s in steps], mu,
                color=ARM_COLORS[arm], lw=2.1, label=ARM_LABELS[arm],
            )
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Training tokens (millions)")
        ax.set_xlim(left=0)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=2))
    axes[1].legend(loc="lower right", frameon=True, framealpha=0.92)
    fig.suptitle(
        "Cumulative exposure over 48,800 draws from 1,033,770 eligible blocks (mean; faint = seeds)",
        y=1.02,
    )
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------------------
# Figure 9: arm D adaptive probabilities over time and final distribution
# ---------------------------------------------------------------------------
def fig09_adaptive_probabilities(dataset, analysis, path: Path) -> None:
    adaptive = analysis["adaptive"]
    per_seed = adaptive["per_seed"]
    cmap = plt.get_cmap("viridis")
    bucket_colors = [cmap(i / (len(BUCKET_NAMES) - 1)) for i in range(len(BUCKET_NAMES))]
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 7.6), gridspec_kw={"height_ratios": [1.45, 1.0]})

    ax = axes[0]
    # Event token grid (shared across seeds).
    n_events = len(per_seed[0]["events"])
    event_tokens = [float(per_seed[0]["events"][i]["tokens_seen"]) / 1e6 for i in range(n_events)]
    x_grid = [0.0] + event_tokens
    for bi, b in enumerate(BUCKET_NAMES):
        # Faint individual seeds.
        for ps in per_seed:
            vals = [0.1] + [float(e["distribution"][b]) for e in ps["events"]]
            ax.plot(
                x_grid, vals, color=bucket_colors[bi], alpha=0.16, lw=0.9,
                drawstyle="steps-post",
            )
        mean_vals = [0.1] + [
            mean([float(ps["events"][i]["distribution"][b]) for ps in per_seed])
            for i in range(n_events)
        ]
        ax.plot(
            x_grid, mean_vals, color=bucket_colors[bi], lw=1.9,
            drawstyle="steps-post", label=f"bucket {bi:02d}",
        )
    ax.axhline(0.1, color="#6B7280", ls=":", lw=1.2)
    ax.set_xlim(0, max(x_grid) * 1.01)
    ax.set_xlabel("Training tokens (millions)")
    ax.set_ylabel("Bucket sampling probability")
    ax.set_title(
        "Arm D bucket probabilities returned across the 25 evaluations "
        "(stepwise; faint = seeds, bold = seed mean)"
    )
    ax.legend(title="Difficulty bucket", ncol=2, fontsize=7.0, title_fontsize=7.5, loc="upper right")

    ax = axes[1]
    xs = np.arange(len(BUCKET_NAMES), dtype=float)
    final_mean = [float(adaptive["final_distribution_mean"][b]) for b in BUCKET_NAMES]
    ax.bar(
        xs, final_mean, width=0.72, color=[bucket_colors[i] for i in range(len(BUCKET_NAMES))],
        alpha=0.78, edgecolor="#111827", linewidth=0.6,
    )
    for i, ps in enumerate(per_seed):
        vals = [float(ps["final_distribution"][b]) for b in BUCKET_NAMES]
        ax.scatter(
            xs + (i - 1) * 0.12, vals, s=18, facecolors="white", edgecolors="#111827",
            linewidths=0.9, zorder=4, label=f"seed {ps['seed']}" if i == 0 else None,
        )
    ax.axhline(0.1, color="#6B7280", ls=":", lw=1.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(i) for i in range(10)])
    ax.set_xlabel("Difficulty bucket (0 = easiest … 9 = hardest)")
    ax.set_ylabel("Final intended probability")
    ax.set_title(
        "Arm D final intended distribution (mean across seeds; white markers = individual seeds); "
        "final update at step 1525 affects no further draws"
    )
    ax.set_ylim(0.0, max(max(final_mean), 0.1) * 1.35)
    fig.suptitle("Adaptive learning-progress sampling trace (arm D)", y=1.01)
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------------------
# Figure 10: probe-loss heatmaps by arm, bucket, evaluation
# ---------------------------------------------------------------------------
def fig10_probe_loss_heatmaps(dataset, analysis, path: Path) -> None:
    probe = analysis["exposure"]["probe_losses"]["per_run"]
    # Snapshot grid (25 evals: 24 periodic + final).
    snapshots_ref = probe["A"][str(SEEDS[0])]["snapshots"]
    n_evals = len(snapshots_ref)
    eval_steps = [int(s["step"]) for s in snapshots_ref]
    matrices = {}
    vmin, vmax = float("inf"), float("-inf")
    for arm in ARMS:
        mat = np.zeros((len(BUCKET_NAMES), n_evals), dtype=float)
        for si, seed in enumerate(SEEDS):
            snaps = probe[arm][str(seed)]["snapshots"]
            assert len(snaps) == n_evals
            for ei, snap in enumerate(snaps):
                for bi, b in enumerate(BUCKET_NAMES):
                    mat[bi, ei] += float(snap["losses"][b]) / len(SEEDS)
        matrices[arm] = mat
        vmin = min(vmin, float(mat.min()))
        vmax = max(vmax, float(mat.max()))

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), sharex=True, sharey=True)
    im = None
    for ax, arm in zip(axes.flat, ARMS):
        im = ax.imshow(
            matrices[arm], aspect="auto", origin="lower", cmap="viridis",
            vmin=vmin, vmax=vmax, extent=(0.5, n_evals + 0.5, -0.5, len(BUCKET_NAMES) - 0.5),
        )
        ax.set_title(ARM_LABELS[arm], color=ARM_COLORS[arm], fontweight="bold")
        ax.set_yticks(range(len(BUCKET_NAMES)))
        ax.set_yticklabels([str(i) for i in range(len(BUCKET_NAMES))])
        ax.set_xticks([1, 5, 10, 15, 20, n_evals])
        ax.set_xticklabels([str(v) for v in [1, 5, 10, 15, 20, n_evals]])
        ax.grid(False)
    axes[1, 0].set_xlabel("Evaluation index (1 = step 62 … 24 = step 1465, 25 = final step 1525)")
    axes[1, 1].set_xlabel("Evaluation index (1 = step 62 … 24 = step 1465, 25 = final step 1525)")
    axes[0, 0].set_ylabel("Difficulty bucket (0 = easiest … 9 = hardest)")
    axes[1, 0].set_ylabel("Difficulty bucket (0 = easiest … 9 = hardest)")
    fig.subplots_adjust(right=0.90, top=0.90, hspace=0.25, wspace=0.12)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.018, 0.72])
    cb = fig.colorbar(im, cax=cbar_ax)
    cb.set_label("Probe loss (nats / target)")
    fig.suptitle(
        "Fixed train-only probe losses by difficulty bucket across evaluations (seed mean)",
        y=0.975,
    )
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 11: improvement vs schedule deviation
# ---------------------------------------------------------------------------
def fig11_improvement_vs_schedule(dataset, analysis, path: Path) -> None:
    sc = analysis["schedule_concentration"]
    rows = sc["rows"]
    panels = sc["chosen_scatter_panels"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), sharex=True)
    for ax, panel in zip(axes, panels):
        xkey, ykey = panel["x"], panel["y"]
        for arm in ARMS:
            arm_rows = [r for r in rows if r["arm"] == arm]
            ax.scatter(
                [float(r[xkey]) for r in arm_rows],
                [float(r[ykey]) for r in arm_rows],
                s=60, color=ARM_COLORS[arm], edgecolors="#111827", linewidths=0.7,
                alpha=0.9, label=ARM_LABELS[arm], zorder=4,
            )
            for r in arm_rows:
                ax.annotate(
                    str(r["seed"]),
                    (float(r[xkey]), float(r[ykey])),
                    xytext=(4, 4), textcoords="offset points",
                    fontsize=6.5, color="#374151",
                )
        ax.axhline(0.0, color="black", lw=0.9)
        ax.axhline(0.02, color="#047857", ls="--", lw=1.0)
        ax.axhline(-0.02, color="#B91C1C", ls="--", lw=1.0)
        ax.axhspan(-0.02, 0.02, color="#9CA3AF", alpha=0.08, lw=0)
        all_corr = sc["correlations"]["all_12_runs"][f"{xkey}__vs__{ykey}"]
        bcd_corr = sc["correlations"]["B_C_D_9_runs"][f"{xkey}__vs__{ykey}"]
        r_all = all_corr["pearson"].get("r")
        r_bcd = bcd_corr["pearson"].get("r")
        rho_all = all_corr["spearman"].get("rho")
        rho_bcd = bcd_corr["spearman"].get("rho")
        def fmt(v):
            return "NA" if v is None else f"{float(v):+.2f}"
        ax.set_title(panel["label"])
        ax.set_xlabel("Mean per-evaluation L1(intended bucket dist., uniform)")
        ax.set_ylabel("Paired improvement vs arm A (nats / target)")
        ax.text(
            0.02, 0.97,
            f"Pearson r: all 12 = {fmt(r_all)}, B/C/D = {fmt(r_bcd)}\n"
            f"Spearman ρ: all 12 = {fmt(rho_all)}, B/C/D = {fmt(rho_bcd)}",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#D1D5DB", alpha=0.9),
        )
    axes[0].legend(loc="lower right", fontsize=7.0, frameon=True, framealpha=0.92)
    fig.suptitle(
        "Exploratory: improvement vs temporal schedule deviation (n=12 runs; n=9 for B/C/D)",
        y=1.02,
    )
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------------------
# Figure 12: compute, throughput, and memory
# ---------------------------------------------------------------------------
def fig12_compute(dataset, analysis, path: Path) -> None:
    comp = analysis["compute"]
    per_run = comp["per_run"]
    by_arm = comp["by_arm"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6))
    xs = np.arange(len(ARMS), dtype=float)
    width = 0.36

    # (a) Wall-clock breakdown (mean stacked) with per-seed total dots.
    ax = axes[0, 0]
    components = [
        ("train_time_non_eval_seconds", "Train/non-eval", "#2563EB"),
        ("eval_time_seconds", "Evaluation", "#F59E0B"),
        ("post_train_finalization_seconds", "Final checkpoint/summary", "#9CA3AF"),
    ]
    bottoms = np.zeros(len(ARMS), dtype=float)
    for key, label, color in components:
        vals = np.asarray(
            [mean([float(r[key]) for r in by_arm[arm]["per_run"]]) for arm in ARMS], dtype=float
        )
        ax.bar(xs, vals, bottom=bottoms, width=0.62, color=color, alpha=0.86, label=label)
        bottoms += vals
    for i, arm in enumerate(ARMS):
        totals = [float(r["wall_time_seconds"]) for r in by_arm[arm]["per_run"]]
        ax.scatter(
            [i] * len(totals), totals, s=18, color="#111827", zorder=5,
            label="Individual run totals" if i == 0 else None,
        )
    ax.set_xticks(xs)
    ax.set_xticklabels(ARMS, fontweight="bold")
    _arm_tick_colors(ax)
    ax.set_ylabel("Wall-clock seconds")
    ax.set_title("Wall-clock breakdown (mean across 3 seeds)")
    ax.legend(fontsize=7.0, loc="upper center", ncol=2, frameon=True, framealpha=0.94,
              bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="x", visible=False)

    # (b) Overall throughput mean +/- SD with seed dots.
    ax = axes[0, 1]
    means = [float(by_arm[a]["overall_tokens_per_sec"]["mean"]) for a in ARMS]
    sds = [float(by_arm[a]["overall_tokens_per_sec"]["sd"]) for a in ARMS]
    ax.bar(
        xs, means, width=0.62, color=[ARM_COLORS[a] for a in ARMS], alpha=0.76,
        edgecolor=[ARM_COLORS[a] for a in ARMS],
    )
    ax.errorbar(xs, means, yerr=sds, fmt="none", ecolor="#111827", capsize=4, elinewidth=1.2, zorder=5)
    for i, arm in enumerate(ARMS):
        vals = [float(r["overall_tokens_per_sec"]) for r in by_arm[arm]["per_run"]]
        ax.scatter([i] * len(vals), vals, s=20, color="#111827", zorder=6)
    ax.set_xticks(xs)
    ax.set_xticklabels(ARMS, fontweight="bold")
    _arm_tick_colors(ax)
    ax.set_ylabel("Overall tokens / second")
    ax.set_title("Overall throughput (tokens/s; mean ± SD, dots = seeds)")
    ax.grid(axis="x", visible=False)

    # (c) Peak GPU memory allocated/reserved vs device capacity.
    ax = axes[1, 0]
    peak_alloc = [float(by_arm[a]["peak_vram_mb"]["mean"]) for a in ARMS]
    reserved = [float(by_arm[a]["max_vram_reserved_mb"]["mean"]) for a in ARMS]
    ax.bar(xs - width / 2, peak_alloc, width=width, color=[ARM_COLORS[a] for a in ARMS],
           alpha=0.85, label="Peak allocated")
    ax.bar(xs + width / 2, reserved, width=width, color=[ARM_COLORS[a] for a in ARMS],
           alpha=0.35, hatch="//", edgecolor=[ARM_COLORS[a] for a in ARMS], label="Max reserved")
    ax.axhline(8191.5625, color="#B91C1C", ls="--", lw=1.2, label="Device total (8,191.6 MiB)")
    for i, arm in enumerate(ARMS):
        vals = [float(r["peak_vram_mb"]) for r in by_arm[arm]["per_run"]]
        ax.scatter([i - width / 2] * len(vals), vals, s=16, color="#111827", zorder=5)
    ax.set_xticks(xs)
    ax.set_xticklabels(ARMS, fontweight="bold")
    _arm_tick_colors(ax)
    ax.set_ylabel("GPU memory (MiB)")
    ax.set_title("Peak GPU memory (mean reserved/allocated; dots = seed peaks)")
    ax.legend(fontsize=7.0, loc="lower right", frameon=True, framealpha=0.92)
    ax.set_ylim(0, 9000)
    ax.grid(axis="x", visible=False)

    # (d) Peak host RSS mean +/- SD with seed dots.
    ax = axes[1, 1]
    means = [float(by_arm[a]["peak_rss_mb"]["mean"]) for a in ARMS]
    sds = [float(by_arm[a]["peak_rss_mb"]["sd"]) for a in ARMS]
    ax.bar(xs, means, width=0.62, color=[ARM_COLORS[a] for a in ARMS], alpha=0.76)
    ax.errorbar(xs, means, yerr=sds, fmt="none", ecolor="#111827", capsize=4, elinewidth=1.2, zorder=5)
    for i, arm in enumerate(ARMS):
        vals = [float(r["peak_rss_mb"]) for r in by_arm[arm]["per_run"]]
        ax.scatter([i] * len(vals), vals, s=20, color="#111827", zorder=6)
    ax.set_xticks(xs)
    ax.set_xticklabels(ARMS, fontweight="bold")
    _arm_tick_colors(ax)
    ax.set_ylabel("Peak host RSS (MB)")
    ax.set_title("Peak host RSS (mean ± SD, dots = seeds)")
    ax.grid(axis="x", visible=False)

    fig.suptitle(
        "Compute and memory (runs executed sequentially on one RTX 2070 Super; descriptive)",
        y=1.015,
    )
    fig.tight_layout()
    _save(fig, path)


FIGURES = [
    {
        "number": 1,
        "id": "fig01_validation_curves_by_seed",
        "filename": "fig01_validation_curves_by_seed.png",
        "title": "Periodic validation loss on the fixed 1,024-block subset, by arm and seed",
        "caption": (
            "Periodic validation cross-entropy (nats per target token) on the fixed "
            "1,024-block validation subset (524,288 scored targets) at 24 evaluations "
            "spaced every 1,000,000 training tokens. Each panel is one sampler arm; "
            "lines are individual runs at seeds 101, 202 and 303. Losses are computed "
            "on the same fixed block order; lower is better."
        ),
        "source": [
            "evals.jsonl: records with split='validation' and step < 1525",
            "summary.json: run identity (arm, seed)",
        ],
        "function": fig01_validation_curves_by_seed,
    },
    {
        "number": 2,
        "id": "fig02_validation_curves_by_arm",
        "filename": "fig02_validation_curves_by_arm.png",
        "title": "Periodic validation loss by arm: mean ± 1 SD across 3 seeds",
        "caption": (
            "Seed-averaged periodic validation loss by arm with shaded ±1 SD band across "
            "the three seeds (sample SD). Each legend entry also gives the arm's mean "
            "periodic validation loss at the 24th (last) periodic evaluation, step 1465 "
            "(24.0M tokens); this is not the final full-validation loss at step 1525, "
            "which uses all 10,558 validation blocks."
        ),
        "source": [
            "evals.jsonl: periodic validation records",
            "derived: analysis_main.json learning_curves.by_arm_curve",
        ],
        "function": fig02_validation_curves_by_arm,
    },
    {
        "number": 3,
        "id": "fig03_validation_vs_wallclock",
        "filename": "fig03_validation_vs_wallclock.png",
        "title": "Periodic validation loss vs cumulative wall-clock time",
        "caption": (
            "Periodic validation loss plotted against cumulative wall-clock seconds recorded "
            "at each evaluation (converted to minutes). Faint lines are individual seeds; "
            "bold lines join arm means at each evaluation index. Wall-clock times include all "
            "training, evaluation and I/O work up to that evaluation and are descriptive only; "
            "runs were executed sequentially on one host/GPU."
        ),
        "source": [
            "evals.jsonl: periodic validation records (step, loss, elapsed_s)",
            "derived: analysis_main.json learning_curves.by_arm_curve.wall_s_mean",
        ],
        "function": fig03_validation_vs_wallclock,
    },
    {
        "number": 4,
        "id": "fig04_final_losses_paired",
        "filename": "fig04_final_losses_paired.png",
        "title": "Final validation and test loss by arm, paired by seed",
        "caption": (
            "Left: primary endpoint, final full-validation cross-entropy on all 10,558 "
            "validation blocks at step 1525 (24,985,600 tokens). Right: secondary endpoint, "
            "final full-test cross-entropy on all 10,477 test blocks. Lines connect the three "
            "runs sharing a seed (identical initial weights); black diamonds show mean ± SD. "
            "Note the y-axis starts at the data range (differences are small fractions of a nat)."
        ),
        "source": [
            "summary.json: final_validation_loss, final_test_loss",
            "evals.jsonl: final validation/test records at step 1525",
            "run_metadata.json: seed",
        ],
        "function": fig04_final_losses_paired,
    },
    {
        "number": 5,
        "id": "fig05_paired_improvements_forest",
        "filename": "fig05_paired_improvements_forest.png",
        "title": "Paired improvements vs arm A with 95% confidence intervals",
        "caption": (
            "Paired improvement I_X(s) = L_A(s) − L_X(s) for arms B/C/D vs A at matched seeds "
            "(n=3), positive when X has lower loss. Points are means; error bars are two-sided "
            "95% Student-t CIs with df=2 (t=4.303); annotation gives mean [CI], two-sided paired "
            "t-test p, number of seeds improving (k/3) and the protocol v1.0 decision for the "
            "confirmatory primary (H1–H3) and H4 endpoints. The shaded band and dashed lines "
            "mark ±0.02 nats/target (practical threshold). Right panel is secondary full-test "
            "loss and is reported descriptively; with n=3 all p-values are low-powered."
        ),
        "source": [
            "summary.json: final_validation_loss, final_test_loss",
            "evals.jsonl: 24 periodic validation records for H4 time-averaged loss",
            "derived: analysis_main.json comparisons.*.contrasts",
        ],
        "function": fig05_paired_improvements_forest,
    },
    {
        "number": 6,
        "id": "fig06_training_loss",
        "filename": "fig06_training_loss.png",
        "title": "Training loss curves and fixed-token checkpoints",
        "caption": (
            "Left: training loss, the interval average logged every 10 optimizer steps "
            "(153 records per run; steps 10–1520 plus step 1525), shown as faint individual "
            "seed curves and bold centered 5-point moving averages of the seed mean. Right: "
            "mean ± SD training loss at the log record nearest to 5M, 10M, 15M, 20M and "
            "24.9856M tokens. Training loss is computed on each arm's own sampled training "
            "batches under different current difficulty distributions (e.g. C ends on easy "
            "batches and B on hard batches), so its level is not comparable across arms or "
            "to validation/test cross-entropy and is not a generalization endpoint; only "
            "the shared validation/test losses (figures 1-5) rank arms."
        ),
        "source": [
            "metrics.jsonl: 153 records per run (step, tokens_seen, train_loss)",
            "derived: analysis_main.json training_curves, train_loss_checkpoints",
        ],
        "function": fig06_training_loss,
    },
    {
        "number": 7,
        "id": "fig07_bucket_distributions",
        "filename": "fig07_bucket_distributions.png",
        "title": "Final cumulative bucket distributions: actual vs intended",
        "caption": (
            "Each gradient draw selects one of 10 frozen difficulty buckets "
            "(0 = easiest, 9 = hardest; 103,377 eligible train blocks per bucket) and then "
            "a block uniformly within the bucket. Bars: mean actual fraction of the 48,800 "
            "draws across seeds; hollow markers: individual seeds; dashed black line: intended "
            "cumulative distribution implied by the sampler schedule (dotted: uniform 0.1). "
            "B and C have mirror-image temporal schedules but nearly identical non-uniform "
            "aggregate intended frequencies (tiny finite-horizon asymmetry; both overweight "
            "extreme buckets and underweight middle buckets); D remains close to uniform. "
            "L1 = sum over buckets of |intended − actual|."
        ),
        "source": [
            "summary.json: sampler_final_stats.exposure (draws_per_bucket, actual_bucket_distribution, intended_bucket_distribution)",
            "sampled_ids.jsonl independently recomputed by validate_run",
        ],
        "function": fig07_bucket_distributions,
    },
    {
        "number": 8,
        "id": "fig08_exposure_trajectory",
        "filename": "fig08_exposure_trajectory.png",
        "title": "Cumulative eligible-pool coverage and exposure entropy over training",
        "caption": (
            "Left: fraction of the 1,033,770 eligible train blocks drawn at least once, "
            "cumulative over the 48,800 draws. Right: entropy (nats) of the empirical block "
            "draw-frequency distribution over eligible blocks. Faint lines are seeds; bold "
            "lines are seed means, sampled at each of the 25 evaluation snapshots (24 periodic "
            "evaluations plus final step 1525). All arms draw under the same total budget and "
            "their coverage/entropy trajectories are nearly identical."
        ),
        "source": [
            "sampler_stats.jsonl: sampler.exposure at each evaluation",
            "summary.json: sampler_final_stats.exposure",
        ],
        "function": fig08_exposure_trajectory,
    },
    {
        "number": 9,
        "id": "fig09_adaptive_probabilities",
        "filename": "fig09_adaptive_probabilities.png",
        "title": "Arm D adaptive bucket probabilities across evaluations",
        "caption": (
            "Top: bucket sampling probabilities returned by arm D's adaptive sampler at each "
            "evaluation (step 62 baseline uniform, then updates at steps 123…1465 and 1525; "
            "drawn stepwise; faint = individual seeds, bold = seed mean). The distribution "
            "returned at an evaluation governs subsequent draws, so the final update at step "
            "1525 affects no further draws. Bottom: final intended distribution (bars, seed "
            "mean) with individual seeds (white markers) and uniform 0.1 reference. Updates "
            "use smoothed probe-loss progress (beta=0.5), 20% uniform mixing (alpha=0.2) and "
            "a [0.02, 0.25] floor/cap projection."
        ),
        "source": [
            "sampler_stats.jsonl: sampler.last_update (kind, step, distribution, progress fields) and sampler.current_distribution",
            "run_audit.validate_run: adaptive formula/probability replay",
        ],
        "function": fig09_adaptive_probabilities,
    },
    {
        "number": 10,
        "id": "fig10_probe_loss_heatmaps",
        "filename": "fig10_probe_loss_heatmaps.png",
        "title": "Fixed train-only probe losses by difficulty bucket across evaluations",
        "caption": (
            "Seed-mean next-token NLL (nats per target token) on the frozen train-only probe set "
            "of 128 blocks per difficulty bucket (65,536 scored targets per bucket) at the 24 "
            "periodic evaluations plus final evaluation (25 columns). Probes never enter any "
            "gradient batch and are excluded from the eligible sampling pool; all arms evaluate "
            "the same probe blocks, and arm D additionally uses these losses for its updates. "
            "Colors share one scale across panels (lower = better); bucket 9 is hardest throughout."
        ),
        "source": [
            "sampler_stats.jsonl: probe_losses per evaluation",
            "run_metadata.json: probe fingerprints (seed 9001, 128 blocks/bucket)",
        ],
        "function": fig10_probe_loss_heatmaps,
    },
    {
        "number": 11,
        "id": "fig11_improvement_vs_schedule",
        "filename": "fig11_improvement_vs_schedule.png",
        "title": "Exploratory relationship between schedule deviation and paired improvement",
        "caption": (
            "Each point is one of the 12 runs; x is the mean over evaluations of the L1 distance "
            "between that run's intended bucket distribution and uniform (0.1 per bucket), a "
            "measure of temporal schedule deviation (A=0, B/C large ~0.29, D small). Left y: "
            "paired improvement in final full-validation loss vs the A run of the same seed; "
            "right y: paired improvement in time-averaged periodic validation loss. Dashed lines "
            "mark ±0.02 nats/target; shaded band is |improvement| < 0.02. Pearson r and Spearman "
            "rho are descriptive and confounded with arm identity (n=12, and n=9 for B/C/D); they "
            "are not causal evidence. B/C also have non-uniform aggregate bucket frequencies, "
            "while D remains near uniform."
        ),
        "source": [
            "sampler_stats.jsonl: sampler.current_distribution at each evaluation",
            "summary.json: final_validation_loss",
            "evals.jsonl: periodic validation losses",
            "derived: analysis_main.json comparisons, schedule_concentration",
        ],
        "function": fig11_improvement_vs_schedule,
    },
    {
        "number": 12,
        "id": "fig12_compute",
        "filename": "fig12_compute.png",
        "title": "Compute time, throughput and memory",
        "caption": (
            "Top-left: wall-clock breakdown (mean stacked bars) into non-evaluation training "
            "time (including sampling/data, periodic checkpoints and logging), evaluation time, "
            "and post-training finalization (final checkpoint write/summary); black dots are "
            "individual run totals. Top-right: overall throughput (tokens/s over total wall time; "
            "mean ± SD, dots = seeds). Bottom-left: mean peak allocated and maximum reserved GPU "
            "memory against the 8,191.6 MiB device total; dots are seed peaks. Bottom-right: peak "
            "host RSS mean ± SD. Runs were sequential on one RTX 2070 Super; times are "
            "descriptive and affected by host/IO variation. Sampler-only compute overhead was "
            "not instrumented separately."
        ),
        "source": [
            "summary.json: wall_time_seconds, train_time_seconds, eval_time_seconds, tokens_per_sec_overall, peak_vram_mb",
            "metrics.jsonl: vram_peak_mb, vram_reserved_mb, ram_rss_mb, step_time_s",
            "derived: analysis_main.json compute",
        ],
        "function": fig12_compute,
    },
]


def build_figures(
    dataset: Mapping[str, Any],
    analysis: Mapping[str, Any],
    out_dir: Path,
    *,
    manifest_filename: str = "manifest.json",
) -> Dict[str, Any]:
    """Generate all 12 figures and write a manifest with captions/sources."""
    _setup_style()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: List[Dict[str, Any]] = []
    for spec in FIGURES:
        filename = spec["filename"]
        out_path = out_dir / filename
        spec["function"](dataset, analysis, out_path)
        if not out_path.is_file() or out_path.stat().st_size == 0:
            raise RuntimeError(f"figure not generated: {out_path}")
        entries.append({
            "number": spec["number"],
            "id": spec["id"],
            "filename": filename,
            "path": f"results/figures/{filename}",
            "title": spec["title"],
            "caption": spec["caption"],
            "source": list(spec["source"]),
            "bytes": int(out_path.stat().st_size),
        })
    manifest = {
        "schema_version": 1,
        "protocol": "docs/experiment_protocol.md v1.0 (+ docs/experiment_protocol_addendum.md)",
        "commit": EXPECTED_COMMIT,
        "dataset_runs": len(dataset["runs"]),
        "n_figures": len(entries),
        "note": (
            "All figures are generated programmatically from the independently validated "
            "main-matrix dataset (results/analysis_main.json); no figure is hand-edited. "
            "See each entry for caption and source fields."
        ),
        "figures": entries,
    }
    (out_dir / manifest_filename).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
