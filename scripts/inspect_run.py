"""Inspect a run directory: summary metrics, sampler behaviour, exposure."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from curriculum_lab.evaluation.run_audit import RunValidationError, validate_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a run")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--no-validate", action="store_true", help="skip independent validation")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        raise SystemExit(f"No summary.json in {run_dir}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print(f"run: {summary.get('run_name')}  arm: {summary.get('arm')}  seed: {summary.get('seed')}")
    print(f"status: {summary.get('status')}  step: {summary.get('step')}/{summary.get('total_steps')}  "
          f"tokens: {summary.get('tokens_seen')} / budget {summary.get('max_tokens')}")
    print(f"sampler: {summary.get('sampler_config')}")
    print(f"final validation loss: {summary.get('final_validation_loss')}  "
          f"perplexity: {summary.get('final_validation_perplexity')}")
    print(f"final test loss: {summary.get('final_test_loss')}")
    print(f"best validation loss: {summary.get('best_validation_loss')}")
    print(f"wall: {summary.get('wall_time_seconds'):.1f}s  train: {summary.get('train_time_seconds'):.1f}s  "
          f"eval: {summary.get('eval_time_seconds'):.1f}s  overall tok/s: {summary.get('tokens_per_sec_overall'):.0f}  "
          f"peak VRAM: {summary.get('peak_vram_mb'):.0f} MB")
    stats = summary.get("sampler_final_stats", {})
    print(f"sampler type: {stats.get('type')}  eval_count: {stats.get('eval_count')}  "
          f"update_events: {stats.get('update_events')}")
    if "current_distribution" in stats:
        print("current distribution:", {k: round(v, 5) for k, v in stats["current_distribution"].items()})
    if "last_update" in stats and stats["last_update"] is not None:
        lu = stats["last_update"]
        if lu.get("kind") == "update":
            print("last adaptive update step:", lu.get("step"),
                  "fallback:", lu.get("fallback"))
            print("raw progress:", {k: round(v, 5) for k, v in lu["raw_progress"].items()})
            print("smoothed progress:", {k: round(v, 5) for k, v in lu["smoothed_progress"].items()})
    exp = stats.get("exposure", {})
    if exp:
        print("exposure:")
        print(f"  total draws: {exp['total_block_draws']}  unique blocks: {exp['unique_blocks_sampled']} "
              f"({exp['fraction_examples_seen']:.2%} of eligible)  repeat rate: {exp['repeat_rate']:.4f}")
        print(f"  never seen frac: {exp['never_seen_fraction']:.4f}  exposure entropy: {exp['exposure_entropy_nats']:.4f} nats  "
              f"max/mean: {exp['max_over_mean_exposure']:.3f}")
        print(f"  L1(intended, actual): {exp['l1_bucket_distribution_error']:.4f}  "
              f"max bucket error: {exp['max_bucket_distribution_error']:.4f}")
        print("  bucket   actual    intended  draws")
        for name in stats["bucket_names"]:
            print(f"  {name}  {exp['actual_bucket_distribution'][name]:.4f}  "
                  f"{exp['intended_bucket_distribution'][name]:.4f}  {exp['draws_per_bucket'][name]}")
    if not args.no_validate:
        try:
            report = validate_run(run_dir)
            print(f"independent validation: PASS ({report['probe']['probe_sets_sha1']})")
        except RunValidationError as exc:
            print(f"independent validation: FAIL - {exc}")


if __name__ == "__main__":
    main()
