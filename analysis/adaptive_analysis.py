"""Arm D adaptive-sampling trace extraction and validation summary."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

from .load_results import BUCKET_NAMES, EXPECTED_PERIODIC_STEPS, EXPECTED_STEPS, SEEDS
from .statistics import mean, sample_sd, summarize_values


def build_adaptive_analysis(dataset: Mapping[str, Any]) -> Dict[str, Any]:
    per_seed: List[Dict[str, Any]] = []
    long_rows: List[Dict[str, Any]] = []
    for seed in SEEDS:
        run = next(r for r in dataset["runs"] if r["arm"] == "D" and int(r["seed"]) == int(seed))
        events: List[Dict[str, Any]] = []
        for snap in run["sampler_history"]:
            lu = snap.get("last_update")
            if lu is None:
                continue
            event = {
                "step": int(lu["step"]),
                "tokens_seen": int(lu["tokens_seen"]),
                "kind": str(lu["kind"]),
                "updated": bool(lu.get("updated", False)),
                "fallback": bool(lu.get("fallback", False)),
                "probe_losses": {b: float(lu["probe_losses"][b]) for b in BUCKET_NAMES},
                "raw_progress": {b: float(lu["raw_progress"][b]) for b in BUCKET_NAMES},
                "smoothed_progress": {b: float(lu["smoothed_progress"][b]) for b in BUCKET_NAMES},
                "progress_distribution": (
                    {b: float(lu["progress_distribution"][b]) for b in BUCKET_NAMES}
                    if lu.get("progress_distribution") is not None else None
                ),
                "mixed_distribution": (
                    {b: float(lu["mixed_distribution"][b]) for b in BUCKET_NAMES}
                    if lu.get("mixed_distribution") is not None else None
                ),
                "distribution": {b: float(lu["distribution"][b]) for b in BUCKET_NAMES},
                "matches_snapshot_current_distribution": (
                    lu["distribution"] == snap.get("current_distribution")
                ),
            }
            events.append(event)
            for b in BUCKET_NAMES:
                long_rows.append({
                    "seed": int(seed),
                    "step": event["step"],
                    "tokens_seen": event["tokens_seen"],
                    "kind": event["kind"],
                    "updated": event["updated"],
                    "fallback": event["fallback"],
                    "bucket": b,
                    "distribution": event["distribution"][b],
                    "progress_distribution": (
                        event["progress_distribution"][b]
                        if event["progress_distribution"] is not None else None
                    ),
                    "mixed_distribution": (
                        event["mixed_distribution"][b]
                        if event["mixed_distribution"] is not None else None
                    ),
                    "smoothed_progress": event["smoothed_progress"][b],
                    "raw_progress": event["raw_progress"][b],
                    "probe_loss": event["probe_losses"][b],
                })
        baseline = [e for e in events if e["kind"] == "baseline"]
        updates = [e for e in events if e["kind"] == "update"]
        all_probs = [p for e in events for p in e["distribution"].values()]
        probabilities_by_bucket: Dict[str, Any] = {}
        for b in BUCKET_NAMES:
            vals = [e["distribution"][b] for e in events]
            probabilities_by_bucket[b] = {
                **summarize_values(vals),
                "final": float(events[-1]["distribution"][b]),
                "min_event_step": int(min(events, key=lambda e: e["distribution"][b])["step"]),
                "max_event_step": int(max(events, key=lambda e: e["distribution"][b])["step"]),
            }
        last = events[-1] if events else None
        checks = {
            "event_count_is_25": len(events) == 25,
            "baseline_is_first_and_count_one": len(baseline) == 1 and events[0]["kind"] == "baseline",
            "baseline_step_62": len(baseline) == 1 and baseline[0]["step"] == EXPECTED_PERIODIC_STEPS[0],
            "baseline_distribution_uniform_0.1": (
                len(baseline) == 1
                and all(abs(baseline[0]["distribution"][b] - 0.1) <= 1e-12 for b in BUCKET_NAMES)
            ),
            "after_baseline_all_update": len(updates) == max(0, len(events) - len(baseline)),
            "update_steps_match_evals": [e["step"] for e in events] == list(EXPECTED_PERIODIC_STEPS) + [EXPECTED_STEPS],
            "first_update_step_123": len(updates) >= 1 and updates[0]["step"] == 123,
            "last_update_step_1525": last is not None and last["step"] == EXPECTED_STEPS,
            "all_updates_marked_updated": all(e["updated"] for e in updates),
            "fallback_count": sum(1 for e in events if e["fallback"]),
            "snapshot_current_distribution_matches_event": all(
                e["matches_snapshot_current_distribution"] for e in events
            ),
        }
        per_seed.append({
            "seed": int(seed),
            "run_name": run["run_name"],
            "events": events,
            "n_events": len(events),
            "n_baseline": len(baseline),
            "n_updates": len(updates),
            "n_fallback": sum(1 for e in events if e["fallback"]),
            "first_update_step": int(updates[0]["step"]) if updates else None,
            "last_update_step": int(updates[-1]["step"]) if updates else None,
            "probability_min_over_run": float(min(all_probs)),
            "probability_max_over_run": float(max(all_probs)),
            "mean_abs_deviation_from_uniform": float(
                mean([abs(p - 0.1) for p in all_probs])
            ),
            "max_abs_deviation_from_uniform": float(max(abs(p - 0.1) for p in all_probs)),
            "final_distribution": dict(last["distribution"]) if last else {},
            "final_smoothed_progress": dict(last["smoothed_progress"]) if last else {},
            "final_probe_losses": dict(last["probe_losses"]) if last else {},
            "probabilities_by_bucket": probabilities_by_bucket,
            "checks": checks,
        })

    # Cross-seed summary at each event and final distribution.
    first_events = [ps["events"][0] for ps in per_seed]
    final_events = [ps["events"][-1] for ps in per_seed]
    mean_final = {b: mean([ps["final_distribution"][b] for ps in per_seed]) for b in BUCKET_NAMES}
    sd_final = {b: sample_sd([ps["final_distribution"][b] for ps in per_seed]) for b in BUCKET_NAMES}
    mean_final_smoothed = {
        b: mean([ps["final_smoothed_progress"][b] for ps in per_seed]) for b in BUCKET_NAMES
    }
    final_sd = {b: sample_sd([ps["final_distribution"][b] for ps in per_seed]) for b in BUCKET_NAMES}
    per_bucket_overall: Dict[str, Any] = {}
    for b in BUCKET_NAMES:
        vals = [e["distribution"][b] for ps in per_seed for e in ps["events"]]
        per_bucket_overall[b] = {
            **summarize_values(vals),
            "final_mean": mean_final[b],
            "final_sd": final_sd[b],
            "final_min": min(ps["final_distribution"][b] for ps in per_seed),
            "final_max": max(ps["final_distribution"][b] for ps in per_seed),
        }
    return {
        "definition": (
            "Arm D updates bucket probabilities after each evaluation using "
            "smoothed probe-loss progress (beta=0.5), 20% uniform mixing "
            "(alpha=0.2), and a [0.02, 0.25] floor/cap projection. The first "
            "evaluation (step 62) records the baseline and keeps uniform; "
            "subsequent evaluations update the distribution used for the next "
            "segment. The final update at step 1525 affects no further draws."
        ),
        "per_seed": per_seed,
        "per_bucket_over_time": per_bucket_overall,
        "final_distribution_mean": mean_final,
        "final_distribution_sd": final_sd,
        "final_smoothed_progress_mean": mean_final_smoothed,
        "long_rows": long_rows,
        "all_checks_pass": all(
            all(bool(v) for k, v in ps["checks"].items() if k != "fallback_count")
            for ps in per_seed
        ),
        "total_fallbacks": sum(ps["n_fallback"] for ps in per_seed),
    }
