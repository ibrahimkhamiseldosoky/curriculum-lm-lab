"""Compare two completed runs for exact resume equivalence.

Typical use: compare an uninterrupted run against a run that was deliberately
stopped and resumed from its checkpoint. Model weights, optimizer moments,
sampler state, sampled IDs, logs and final metrics must match.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from curriculum_lab.training.checkpoint import load_checkpoint  # noqa: E402


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _compare_state(a: Any, b: Any, path: str = "state") -> List[str]:
    """Recursively compare tensors/arrays/containers for exact equality."""
    diffs: List[str] = []
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a, b):
            diffs.append(f"{path}: tensor differs")
        return diffs
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray) or a.shape != b.shape or not np.array_equal(a, b):
            diffs.append(f"{path}: ndarray differs")
        return diffs
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            diffs.append(f"{path}: keys differ {sorted(set(a) ^ set(b))}")
            return diffs
        for key in a:
            diffs.extend(_compare_state(a[key], b[key], f"{path}.{key}"))
        return diffs
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            diffs.append(f"{path}: length differs {len(a)} != {len(b)}")
            return diffs
        for i, (x, y) in enumerate(zip(a, b)):
            diffs.extend(_compare_state(x, y, f"{path}[{i}]"))
        return diffs
    if isinstance(a, float) and isinstance(b, float):
        if not (np.isfinite(a) and np.isfinite(b) and abs(a - b) <= 1e-12):
            diffs.append(f"{path}: float differs {a!r} != {b!r}")
        return diffs
    if a != b:
        diffs.append(f"{path}: differs {a!r} != {b!r}")
    return diffs


def compare_runs(run_a: Path, run_b: Path, require_config_equal: bool = False) -> Dict[str, Any]:
    run_a, run_b = Path(run_a), Path(run_b)
    checks: Dict[str, Any] = {}
    ckpt_a = load_checkpoint(run_a / "checkpoints" / "final.pt", map_location="cpu")
    ckpt_b = load_checkpoint(run_b / "checkpoints" / "final.pt", map_location="cpu")

    def record(name: str, diffs: List[str]) -> None:
        checks[name] = {"equal": len(diffs) == 0, "diffs": diffs[:20]}

    record("model_state", _compare_state(ckpt_a["model"], ckpt_b["model"], "model"))
    record("optimizer_state", _compare_state(ckpt_a["optimizer"], ckpt_b["optimizer"], "optimizer"))
    record("scaler_state", _compare_state(ckpt_a["scaler"], ckpt_b["scaler"], "scaler"))
    record("sampler_state", _compare_state(ckpt_a["sampler"], ckpt_b["sampler"], "sampler"))
    record("tracker_state", _compare_state(ckpt_a["tracker"], ckpt_b["tracker"], "tracker"))
    record("rng_state", _compare_state(ckpt_a["rng"], ckpt_b["rng"], "rng"))
    record("step_tokens", [] if (
        int(ckpt_a["step"]) == int(ckpt_b["step"])
        and int(ckpt_a["tokens_seen"]) == int(ckpt_b["tokens_seen"])
    ) else ["step/tokens_seen differ"])

    sampled_a = (run_a / "sampled_ids.jsonl").read_bytes()
    sampled_b = (run_b / "sampled_ids.jsonl").read_bytes()
    checks["sampled_ids_file"] = {"equal": sampled_a == sampled_b, "diffs": [] if sampled_a == sampled_b else ["bytes differ"]}

    evals_a = [e for e in _read_jsonl(run_a / "evals.jsonl") if e["split"] == "validation"]
    evals_b = [e for e in _read_jsonl(run_b / "evals.jsonl") if e["split"] == "validation"]
    eval_diffs = []
    if [e["step"] for e in evals_a] != [e["step"] for e in evals_b]:
        eval_diffs.append("validation eval steps differ")
    else:
        for ea, eb in zip(evals_a, evals_b):
            if abs(float(ea["loss"]) - float(eb["loss"])) > 1e-9:
                eval_diffs.append(f"eval step {ea['step']}: {ea['loss']} != {eb['loss']}")
    record("validation_evals", eval_diffs)

    metrics_a = _read_jsonl(run_a / "metrics.jsonl")
    metrics_b = _read_jsonl(run_b / "metrics.jsonl")
    metric_diffs = []
    if [m["step"] for m in metrics_a] != [m["step"] for m in metrics_b]:
        metric_diffs.append("metric steps differ")
    else:
        for ma, mb in zip(metrics_a, metrics_b):
            if abs(float(ma["train_loss"]) - float(mb["train_loss"])) > 1e-6:
                metric_diffs.append(f"step {ma['step']}: train_loss differs")
    record("metrics", metric_diffs)

    summary_a = json.loads((run_a / "summary.json").read_text(encoding="utf-8"))
    summary_b = json.loads((run_b / "summary.json").read_text(encoding="utf-8"))
    metric_keys = (
        "seed", "step", "total_steps", "tokens_seen", "final_validation_loss",
        "final_validation_perplexity", "final_test_loss", "best_validation_loss",
    )
    summary_diffs = []
    for key in metric_keys:
        va, vb = summary_a.get(key), summary_b.get(key)
        if isinstance(va, float) and isinstance(vb, float):
            if abs(va - vb) > 1e-9:
                summary_diffs.append(f"{key}: {va} != {vb}")
        elif va != vb:
            summary_diffs.append(f"{key}: {va!r} != {vb!r}")
    if summary_a.get("sampler_final_stats") != summary_b.get("sampler_final_stats"):
        summary_diffs.append("sampler_final_stats differ")
    record("summary_metrics", summary_diffs)

    if require_config_equal:
        record("full_config", [] if ckpt_a.get("config") == ckpt_b.get("config") else ["configs differ"])

    all_equal = all(c["equal"] for c in checks.values())
    return {"equal": all_equal, "run_a": str(run_a), "run_b": str(run_b), "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two runs for exact equivalence")
    parser.add_argument("--run-a", required=True)
    parser.add_argument("--run-b", required=True)
    parser.add_argument("--require-config-equal", action="store_true")
    args = parser.parse_args()
    report = compare_runs(Path(args.run_a), Path(args.run_b), require_config_equal=args.require_config_equal)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["equal"] else 1)


if __name__ == "__main__":
    main()
