"""Independent audit of a completed training run.

The validator trusts nothing from ``summary.json``: it re-reads the run config,
the frozen difficulty artifacts, the sampled block IDs, validation records,
probe losses, sampler state and final checkpoint, then recomputes exposure
statistics and sampler distributions from scratch.

``validate_run(run_dir)`` raises ``RunValidationError`` on the first failed
check and returns a compact report on success.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..config import ROOT, load_yaml, project_path
from ..samplers.probabilities import (
    apply_floor_cap,
    mix_with_uniform,
    normalize_weights,
    progress_to_distribution,
    validate_distribution,
)
from ..samplers.probes import (
    is_sha1_hex,
    load_frozen_difficulty,
)
from ..training.checkpoint import load_checkpoint

REQUIRED_FILES = (
    "run_config.yaml",
    "run_metadata.json",
    "environment.json",
    "model_info.json",
    "summary.json",
    "metrics.jsonl",
    "evals.jsonl",
    "sampler_stats.jsonl",
    "sampled_ids.jsonl",
)
JSONL_NAMES = ("metrics.jsonl", "evals.jsonl", "sampler_stats.jsonl", "sampled_ids.jsonl")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class RunValidationError(Exception):
    """Raised when a run fails an independent validation check."""


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise RunValidationError(message)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_sha256(value: Any) -> str:
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RunValidationError(f"{path.name} line {i} is not valid JSON: {exc}") from exc
        _require(isinstance(rec, dict), f"{path.name} line {i} must be a JSON object")
        out.append(rec)
    return out


def _close(a: float, b: float, tol: float = 1e-9) -> bool:
    return math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a) - float(b)) <= tol


def _close_dict(got: Mapping[str, float], expected: Mapping[str, float], tol: float = 1e-9) -> bool:
    if set(got) != set(expected):
        return False
    return all(_close(got[k], expected[k], tol) for k in expected)


def _expected_eval_schedule(
    total_steps: int, tokens_per_step: int, eval_interval: int
) -> List[Tuple[int, int, bool]]:
    """Replicates the shared loop's eval trigger from the public config."""
    out: List[Tuple[int, int, bool]] = []
    next_eval = eval_interval
    for step in range(1, total_steps + 1):
        tokens = step * tokens_per_step
        is_final = step == total_steps
        if is_final or tokens >= next_eval:
            out.append((step, tokens, is_final))
            while next_eval <= tokens:
                next_eval += eval_interval
    return out


def _exposure_from_ids(
    ids: np.ndarray,
    bucket_names: Sequence[str],
    bucket_of_block: np.ndarray,
    eligible_mask: np.ndarray,
    num_examples: int,
) -> Dict[str, Any]:
    """Recompute every exposure statistic from a flat ID array."""
    k = len(bucket_names)
    if ids.size == 0:
        counts = np.zeros(num_examples, dtype=np.int64)
        bucket_draws = np.zeros(k, dtype=np.int64)
        total = 0
    else:
        counts = np.bincount(ids, minlength=num_examples).astype(np.int64)
        bucket_draws = np.bincount(bucket_of_block[ids], minlength=k).astype(np.int64)
        total = int(ids.size)
    eligible_counts = counts[eligible_mask]
    n_elig = int(eligible_mask.sum())
    actual = bucket_draws.astype(np.float64) / float(total) if total > 0 else np.zeros(k)
    n_unique = int((eligible_counts > 0).sum())
    if total > 0:
        freq = eligible_counts[eligible_counts > 0].astype(np.float64) / float(total)
        entropy = float(-(freq * np.log(freq)).sum())
        nz = actual[actual > 0]
        bucket_entropy = float(-(nz * np.log(nz)).sum())
        max_exp = int(eligible_counts.max())
        mean_exp = float(total) / float(n_elig)
        max_over_mean = float(max_exp / mean_exp) if mean_exp > 0 else 0.0
        repeat = int(total - n_unique)
    else:
        entropy = 0.0
        bucket_entropy = 0.0
        max_exp = 0
        mean_exp = 0.0
        max_over_mean = 0.0
        repeat = 0
    return {
        "counts": counts,
        "bucket_draws": bucket_draws,
        "total_draws": total,
        "unique_blocks_sampled": n_unique,
        "fraction_examples_seen": float(n_unique) / float(n_elig) if n_elig else 0.0,
        "repeat_draws": repeat,
        "repeat_rate": float(repeat) / float(total) if total else 0.0,
        "never_seen_fraction": 1.0 - float(n_unique) / float(n_elig) if n_elig else 1.0,
        "examples_seen_once": int((eligible_counts == 1).sum()),
        "examples_never_seen": int((eligible_counts == 0).sum()),
        "exposure_entropy_nats": entropy,
        "max_exposure": max_exp,
        "min_exposure": int(eligible_counts.min()) if n_elig else 0,
        "mean_exposure": mean_exp,
        "max_over_mean_exposure": max_over_mean,
        "bucket_exposure_entropy_nats": bucket_entropy,
        "actual_bucket_distribution": {
            name: float(actual[i]) for i, name in enumerate(bucket_names)
        },
        "draws_per_bucket": {
            name: int(bucket_draws[i]) for i, name in enumerate(bucket_names)
        },
    }


def _check_exposure(
    reported: Mapping[str, Any],
    expected: Mapping[str, Any],
    bucket_names: Sequence[str],
    prefix: str,
) -> None:
    _require(reported.get("scope") == "eligible_blocks", f"{prefix}: exposure scope mismatch")
    _require(
        int(reported.get("eligible_blocks", -1)) == int(expected.get("eligible_blocks", -2))
        if "eligible_blocks" in expected
        else True,
        f"{prefix}: eligible_blocks mismatch",
    )
    _require(
        int(reported["total_block_draws"]) == int(expected["total_draws"]),
        f"{prefix}: total_block_draws {reported['total_block_draws']} != {expected['total_draws']}",
    )
    _require(int(reported["total_draws"]) == int(expected["total_draws"]), f"{prefix}: total_draws mismatch")
    _require(
        reported["draws_per_bucket"] == expected["draws_per_bucket"],
        f"{prefix}: draws_per_bucket differs from sampled IDs",
    )
    _require(
        int(reported["unique_blocks_sampled"]) == int(expected["unique_blocks_sampled"]),
        f"{prefix}: unique_blocks_sampled mismatch",
    )
    _require(
        int(reported["repeat_draws"]) == int(expected["repeat_draws"]), f"{prefix}: repeat_draws mismatch"
    )
    _require(_close(reported["repeat_rate"], expected["repeat_rate"]), f"{prefix}: repeat_rate mismatch")
    _require(
        _close(reported["never_seen_fraction"], expected["never_seen_fraction"]),
        f"{prefix}: never_seen_fraction mismatch",
    )
    _require(
        _close(reported["exposure_entropy_nats"], expected["exposure_entropy_nats"]),
        f"{prefix}: exposure_entropy_nats mismatch",
    )
    _require(int(reported["max_exposure"]) == int(expected["max_exposure"]), f"{prefix}: max_exposure mismatch")
    _require(int(reported["min_exposure"]) == int(expected["min_exposure"]), f"{prefix}: min_exposure mismatch")
    _require(_close(reported["mean_exposure"], expected["mean_exposure"]), f"{prefix}: mean_exposure mismatch")
    _require(
        _close(reported["max_over_mean_exposure"], expected["max_over_mean_exposure"]),
        f"{prefix}: max_over_mean_exposure mismatch",
    )
    _require(
        _close_dict(reported["actual_bucket_distribution"], expected["actual_bucket_distribution"]),
        f"{prefix}: actual_bucket_distribution differs from sampled IDs",
    )
    _require(
        _close(
            reported["bucket_exposure_entropy_nats"], expected["bucket_exposure_entropy_nats"]
        ),
        f"{prefix}: bucket_exposure_entropy_nats mismatch",
    )
    _require(
        int(reported["examples_never_seen"]) == int(expected["examples_never_seen"]),
        f"{prefix}: examples_never_seen mismatch",
    )


def _check_intended_distribution(
    reported: Mapping[str, Any],
    expected_probs: np.ndarray,
    bucket_names: Sequence[str],
    prefix: str,
    floor: Optional[float] = None,
    cap: Optional[float] = None,
) -> None:
    intended = validate_distribution(list(reported.values()), size=len(bucket_names), name=prefix)
    _require(
        np.allclose(intended, expected_probs, atol=1e-9, rtol=0.0),
        f"{prefix}: intended_bucket_distribution differs from independent expectation",
    )
    if floor is not None:
        _require(float(intended.min()) >= floor - 1e-9, f"{prefix}: intended below probability floor")
    if cap is not None:
        _require(float(intended.max()) <= cap + 1e-9, f"{prefix}: intended above probability cap")


def _curriculum_endpoints(k: int, kappa: float, floor: float, cap: float) -> Tuple[np.ndarray, np.ndarray]:
    ranks = np.arange(k, dtype=np.float64) / float(k - 1)
    p_easy = apply_floor_cap(normalize_weights(np.exp(-kappa * ranks)), floor, cap)
    return p_easy, p_easy[::-1].copy()


def _expected_curriculum_intended(
    total_steps: int,
    draws_per_step: int,
    micro_batch_size: int,
    grad_accum: int,
    initial: np.ndarray,
    final: np.ndarray,
) -> np.ndarray:
    """Average of the per-call interpolation distributions over all draws."""
    total_planned = total_steps * draws_per_step
    mass = np.zeros(initial.size, dtype=np.float64)
    for step in range(1, total_steps + 1):
        base = (step - 1) * draws_per_step
        for j in range(grad_accum):
            before = base + j * micro_batch_size
            prog = min(1.0, max(0.0, float(before) / float(total_planned)))
            mass += float(micro_batch_size) * ((1.0 - prog) * initial + prog * final)
    return mass / float(total_planned)


def validate_run(
    run_dir: Path,
    expected_config: Optional[Mapping[str, Any]] = None,
    check_checkpoint: bool = True,
) -> Dict[str, Any]:
    """Validate one completed run directory and return a summary report."""
    run_dir = Path(run_dir)
    _require(run_dir.is_dir(), f"Run directory not found: {run_dir}")
    for name in REQUIRED_FILES:
        _require((run_dir / name).is_file(), f"Missing required run file: {name}")
    _require((run_dir / "checkpoints" / "final.pt").is_file(), "Missing checkpoints/final.pt")

    cfg = load_yaml(run_dir / "run_config.yaml")
    metadata = _read_json(run_dir / "run_metadata.json")
    environment = _read_json(run_dir / "environment.json")
    model_info = _read_json(run_dir / "model_info.json")
    summary = _read_json(run_dir / "summary.json")
    metrics = _read_jsonl(run_dir / "metrics.jsonl")
    evals = _read_jsonl(run_dir / "evals.jsonl")
    sampler_stats = _read_jsonl(run_dir / "sampler_stats.jsonl")
    sampled_records = _read_jsonl(run_dir / "sampled_ids.jsonl")

    # ---------------------------------------------------------------- identity / metadata
    _require(summary.get("status") == "completed", f"Run status is {summary.get('status')!r}, not 'completed'")
    _require(metadata.get("schema_version") == 1, "Unsupported run_metadata schema")
    _require(metadata.get("run_name") == run_dir.name, "run_metadata run_name differs from directory name")
    _require(summary.get("run_name") == run_dir.name, "summary run_name differs from directory name")
    _require(metadata.get("full_config") == cfg, "run_metadata full_config differs from run_config.yaml")
    _require(metadata.get("config_sha256") == _canonical_sha256(cfg), "metadata config_sha256 mismatch")
    _require(summary.get("arm") == cfg.get("name") == metadata.get("arm"), "Arm mismatch across files")
    _require(
        int(summary.get("seed")) == int(cfg["training"]["seed"]) == int(metadata.get("seed")),
        "Seed mismatch across files",
    )
    _require(
        summary.get("sampler_config") == cfg["sampler"] == metadata.get("sampler_config"),
        "Sampler config mismatch across files",
    )
    _require(
        int(summary.get("model_init_seed")) == int(metadata.get("model_init_seed")),
        "model_init_seed mismatch",
    )
    _require(
        summary.get("sampler_type", cfg["sampler"]["type"]) == cfg["sampler"]["type"]
        if "sampler_type" in summary
        else True,
        "sampler_type mismatch",
    )
    _require(
        metadata.get("model_config_sha256") == _canonical_sha256(model_info["config"]),
        "model config hash mismatch",
    )
    if expected_config is not None:
        _require(cfg == expected_config, "run_config.yaml differs from expected config/overrides")
    # Provenance: git, hardware/software, dataset/tokenizer/frozen hashes.
    git = metadata.get("git") or {}
    _require(isinstance(git.get("commit"), str) and len(git["commit"]) == 40, "Missing git commit in run metadata")
    _require(isinstance(git.get("dirty"), bool), "Missing git dirty flag in run metadata")
    for key in ("python", "platform", "torch", "numpy", "cuda_available", "gpu"):
        _require(key in metadata.get("environment", {}), f"environment metadata missing {key!r}")
    _require(metadata.get("environment") == environment, "environment.json differs from metadata environment")
    _require(metadata.get("probe_config") == (cfg.get("probe") or cfg["training"].get("probe") or {}),
             "probe_config mismatch")
    _require(summary.get("sampled_ids_sha256") == _sha256_file(run_dir / "sampled_ids.jsonl"),
             "sampled_ids.jsonl hash mismatch in summary")
    _require(summary.get("run_metadata_sha256") == _sha256_file(run_dir / "run_metadata.json"),
             "run_metadata.json hash mismatch in summary")
    fps = metadata["fingerprints"]
    diff_meta = fps["difficulty"]
    for key in ("buckets_file_sha256", "probes_file_sha256"):
        value = diff_meta.get(key)
        _require(isinstance(value, str) and bool(_SHA256_RE.fullmatch(value)),
                 f"metadata difficulty.{key} missing/invalid")
    if (cfg["training"].get("difficulty") or {}).get("meta_path"):
        value = diff_meta.get("meta_file_sha256")
        _require(isinstance(value, str) and bool(_SHA256_RE.fullmatch(value)),
                 "metadata difficulty.meta_file_sha256 missing/invalid")
    # Dataset/tokenizer provenance recorded in run_metadata.json.
    ds_fp = fps.get("dataset")
    tok_fp = fps.get("tokenizer")
    _require(isinstance(ds_fp, Mapping) and isinstance(tok_fp, Mapping),
             "metadata dataset/tokenizer fingerprints missing")
    _require(ds_fp.get("revision") == cfg["data"]["dataset"].get("revision"),
             "metadata dataset revision mismatch")
    _require(tok_fp.get("name") == cfg["data"]["tokenizer"]["name"],
             "metadata tokenizer name mismatch")
    manifests_dir = project_path(cfg["data"]["paths"]["manifests_dir"])
    tok_manifest_path = manifests_dir / "tokenizer_manifest.json"
    tok_dir = project_path(cfg["data"]["paths"]["tokenizer_dir"]) / str(cfg["data"]["tokenizer"]["name"])
    tok_files_present = (tok_dir / "tokenizer.json").exists() or (tok_dir / "tokenizer_config.json").exists()
    if tok_files_present or tok_manifest_path.exists():
        for key in ("tokenizer_json_sha256", "tokenizer_config_sha256"):
            value = tok_fp.get(key)
            _require(isinstance(value, str) and bool(_SHA256_RE.fullmatch(value)),
                     f"metadata tokenizer.{key} missing/invalid")
    else:
        for key in ("tokenizer_json_sha256", "tokenizer_config_sha256"):
            value = tok_fp.get(key)
            _require(value is None or (isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))),
                     f"metadata tokenizer.{key} invalid")
    if tok_manifest_path.exists():
        tok_manifest = _read_json(tok_manifest_path)
        _require(tok_fp.get("tokenizer_json_sha256") == tok_manifest.get("tokenizer_sha256"),
                 "metadata tokenizer hash differs from tokenizer_manifest.json")
    if (tok_dir / "tokenizer.json").exists():
        _require(tok_fp.get("tokenizer_json_sha256") == _sha256_file(tok_dir / "tokenizer.json"),
                 "metadata tokenizer.json hash differs from saved tokenizer")
    if (tok_dir / "tokenizer_config.json").exists():
        _require(tok_fp.get("tokenizer_config_sha256") == _sha256_file(tok_dir / "tokenizer_config.json"),
                 "metadata tokenizer_config.json hash differs from saved tokenizer")
    packing_manifest_path = manifests_dir / "packing_manifest.json"
    packing_fp = (ds_fp.get("packing") or {}).get("splits") or {}
    if packing_manifest_path.exists():
        raw_packing = _read_json(packing_manifest_path)
        for split_name, split_entry in (raw_packing.get("splits") or {}).items():
            recorded = packing_fp.get(split_name)
            _require(
                isinstance(recorded, Mapping)
                and recorded.get("num_blocks") == split_entry.get("num_blocks")
                and recorded.get("blocks_sha256") == split_entry.get("blocks_sha256"),
                f"metadata packing fingerprint for split {split_name!r} differs from packing manifest",
            )
    else:
        for split_name, recorded in packing_fp.items():
            _require(
                isinstance(recorded, Mapping)
                and isinstance(recorded.get("blocks_sha256"), str)
                and bool(_SHA256_RE.fullmatch(recorded["blocks_sha256"])),
                f"metadata packing hash invalid for split {split_name!r}",
            )

    # ---------------------------------------------------------------- shared settings
    model_cfg = cfg["model"]
    training = cfg["training"]
    context = int(model_cfg["context_length"])
    batch = training["batch"]
    micro_bs = int(batch["micro_batch_size"])
    grad_accum = int(batch["grad_accum_steps"])
    tokens_per_step = micro_bs * grad_accum * context
    draws_per_step = micro_bs * grad_accum
    max_tokens = int(training["budget"]["max_tokens"])
    total_steps = max_tokens // tokens_per_step
    planned_tokens = total_steps * tokens_per_step
    _require(total_steps > 0, "Budget is smaller than one training step")
    _require(int(summary["step"]) == total_steps, "summary step differs from floor(budget/tokens_per_step)")
    _require(int(summary["total_steps"]) == total_steps, "summary total_steps mismatch")
    _require(int(summary["tokens_seen"]) == planned_tokens, "summary tokens_seen != planned tokens")
    _require(int(summary["max_tokens"]) == max_tokens, "summary max_tokens mismatch")
    _require(int(summary["budget_requested_tokens"]) == max_tokens, "budget_requested_tokens mismatch")
    _require(int(summary["budget_planned_tokens"]) == planned_tokens, "budget_planned_tokens mismatch")
    _require(int(summary["tokens_unused_from_budget"]) == max_tokens - planned_tokens,
             "tokens_unused_from_budget mismatch")
    _require(int(summary["tokens_per_step"]) == tokens_per_step, "tokens_per_step mismatch")
    _require(int(summary["micro_batch_size"]) == micro_bs, "micro_batch_size mismatch")
    _require(int(summary["grad_accum_steps"]) == grad_accum, "grad_accum_steps mismatch")
    _require(int(summary["context_length"]) == context, "context_length mismatch")
    _require(int(summary["param_count"]) == int(model_info["param_count"]), "param_count mismatch")
    _require(int(summary["peak_vram_mb"]) >= 0, "invalid peak_vram_mb")
    _require(float(summary["wall_time_seconds"]) > 0, "invalid wall_time_seconds")

    # ---------------------------------------------------------------- frozen difficulty / probes
    num_examples = int(diff_meta["num_blocks"]) if "num_blocks" in diff_meta else None
    difficulty_cfg = training.get("difficulty")
    _require(isinstance(difficulty_cfg, Mapping), "training.difficulty config missing")
    probe_cfg = cfg.get("probe") or training.get("probe") or {}
    meta_path = project_path(difficulty_cfg["meta_path"]) if difficulty_cfg.get("meta_path") else None
    frozen_meta = _read_json(meta_path) if meta_path is not None else {}
    if num_examples is None:
        train_meta_candidate = project_path(cfg["data"]["paths"]["processed_dir"]) / "train_blocks_meta.json"
        if train_meta_candidate.exists():
            num_examples = int(_read_json(train_meta_candidate)["num_blocks"])
        elif frozen_meta:
            num_examples = int(frozen_meta["counts"]["blocks"])
        else:
            raise RunValidationError("Cannot determine number of train blocks")
    _require(int(diff_meta.get("num_blocks", num_examples)) == num_examples,
             "metadata num_blocks mismatch")
    loaded = load_frozen_difficulty(num_examples, difficulty_cfg, probe_cfg)
    buckets = loaded["buckets"]
    probes = loaded["probe_sets"]
    probe_mask = np.zeros(num_examples, dtype=bool)
    for ids in probes.values():
        probe_mask[ids] = True
    eligible_mask = ~probe_mask
    bucket_names = sorted(buckets)
    k = len(bucket_names)
    bucket_of_block = np.full(num_examples, -1, dtype=np.int32)
    for idx, name in enumerate(bucket_names):
        bucket_of_block[buckets[name]] = idx
    _require(bool(np.all(bucket_of_block >= 0)), "Frozen buckets do not cover all train blocks")
    eligible_counts = np.array(
        [int((~probe_mask[buckets[name]]).sum()) for name in bucket_names], dtype=np.int64
    )
    _require(bool(np.all(eligible_counts > 0)), "A bucket has no eligible blocks after probe exclusion")
    num_eligible = int(eligible_counts.sum())
    uniform_eligible = eligible_counts.astype(np.float64) / float(num_eligible)

    bucket_sha1 = loaded["candidate_buckets_sha1"]
    probe_sha1 = loaded["probe_sets_sha1"]
    _require(bucket_sha1 == difficulty_cfg.get("candidate_buckets_sha1"),
             "candidate_buckets_sha1 in run config differs from frozen artifacts")
    _require(probe_sha1 == difficulty_cfg.get("probe_sets_sha1"),
             "probe_sets_sha1 in run config differs from frozen artifacts")
    if frozen_meta:
        _require(bucket_sha1 == frozen_meta["fingerprints"]["candidate_buckets_sha1"],
                 "frozen bucket fingerprint differs from difficulty meta")
        _require(probe_sha1 == frozen_meta["fingerprints"]["probe_sets_sha1"],
                 "probe fingerprint differs from difficulty meta")
    _require(diff_meta["candidate_buckets_sha1"] == bucket_sha1, "metadata candidate_buckets_sha1 mismatch")
    _require(diff_meta["probe_sets_sha1"] == probe_sha1, "metadata probe_sets_sha1 mismatch")
    _require(int(diff_meta["probe_seed"]) == int(loaded["probe_seed"]), "metadata probe_seed mismatch")
    _require(
        int(diff_meta["probe_blocks_per_bucket"]) == int(loaded["probe_blocks_per_bucket"]),
        "metadata probe_blocks_per_bucket mismatch",
    )
    _require(
        int(metadata["budget"]["total_steps"]) == total_steps
        and int(metadata["budget"]["planned_tokens"]) == planned_tokens,
        "metadata budget mismatch",
    )
    _require(
        _sha256_file(meta_path) == diff_meta.get("meta_file_sha256") if meta_path is not None
        else diff_meta.get("meta_file_sha256") is None,
        "difficulty meta file hash differs from metadata",
    )
    _require(
        diff_meta["buckets_file_sha256"] == _sha256_file(project_path(difficulty_cfg["buckets_path"])),
        "difficulty buckets file hash differs from metadata",
    )
    _require(
        diff_meta["probes_file_sha256"] == _sha256_file(project_path(difficulty_cfg["probes_path"])),
        "difficulty probes file hash differs from metadata",
    )
    # Data/tokenizer provenance when the manifests exist on this machine.
    proc = project_path(cfg["data"]["paths"]["processed_dir"])
    train_meta_path = proc / "train_blocks_meta.json"
    if train_meta_path.exists():
        train_meta = _read_json(train_meta_path)
        _require(int(train_meta["num_blocks"]) == num_examples, "train meta block count differs from difficulty map")
    ds_fp = fps.get("dataset", {})
    if ds_fp.get("packing", {}).get("splits"):
        for split in ("train", "validation", "test"):
            _require(split in ds_fp["packing"]["splits"], f"packing fingerprint missing split {split}")
    summary_probe_sha = summary.get("probe_sets_sha1")
    _require(summary_probe_sha == probe_sha1, "summary probe_sets_sha1 mismatch")
    _require(summary.get("probe_candidate_buckets_sha1") == bucket_sha1,
             "summary probe_candidate_buckets_sha1 mismatch")
    _require(int(summary.get("probe_seed")) == int(loaded["probe_seed"]), "summary probe_seed mismatch")
    _require(
        summary.get("probe_blocks_selected_per_bucket") == int(loaded["probe_blocks_per_bucket"]),
        "summary probe selection count mismatch",
    )
    _require(
        summary.get("probe_blocks_per_bucket")
        == {name: int(len(ids)) for name, ids in probes.items()},
        "summary per-bucket probe block counts mismatch",
    )

    # ---------------------------------------------------------------- metrics log
    _require(len(metrics) >= 1, "metrics.jsonl is empty")
    prev_step = 0
    for rec in metrics:
        step = int(rec["step"])
        _require(step > prev_step, "metrics.jsonl steps are not strictly increasing")
        _require(step <= total_steps, "metrics.jsonl step exceeds total_steps")
        _require(int(rec["tokens_seen"]) == step * tokens_per_step, "metrics tokens_seen mismatch")
        _require(math.isfinite(float(rec["train_loss"])) and float(rec["train_loss"]) > 0,
                 "metrics train_loss is not finite/positive")
        _require(math.isfinite(float(rec["lr"])) and float(rec["lr"]) >= 0, "metrics lr invalid")
        prev_step = step
    _require(prev_step == total_steps, "metrics.jsonl does not reach total_steps")
    log_every = int(training.get("logging", {}).get("interval_steps", 10))
    expected_metric_steps = list(range(log_every, total_steps + 1, log_every))
    if not expected_metric_steps or expected_metric_steps[-1] != total_steps:
        expected_metric_steps.append(total_steps)
    _require([int(r["step"]) for r in metrics] == expected_metric_steps,
             "metrics.jsonl steps do not match the logging cadence")

    # ---------------------------------------------------------------- sampled IDs / probe exclusion
    _require(len(sampled_records) == total_steps, "sampled_ids.jsonl must contain one record per step")
    per_step_ids: List[np.ndarray] = []
    flat_ids: List[np.ndarray] = []
    for idx, rec in enumerate(sampled_records, start=1):
        _require(int(rec["step"]) == idx, f"sampled_ids.jsonl step {rec['step']} out of order")
        _require(int(rec["tokens_seen"]) == idx * tokens_per_step, "sampled_ids tokens_seen mismatch")
        raw_ids = rec["ids"]
        _require(isinstance(raw_ids, list) and len(raw_ids) == draws_per_step,
                 f"sampled_ids step {idx}: expected {draws_per_step} IDs")
        _require(all(isinstance(x, int) and not isinstance(x, bool) for x in raw_ids),
                 f"sampled_ids step {idx}: non-integer ID in log")
        arr = np.asarray(raw_ids, dtype=np.int64)
        _require(int(arr.min()) >= 0 and int(arr.max()) < num_examples,
                 f"sampled_ids step {idx}: ID out of range")
        _require(not bool(probe_mask[arr].any()),
                 f"sampled_ids step {idx}: probe block used in gradient training")
        per_step_ids.append(arr)
        flat_ids.append(arr)
    all_ids = np.concatenate(flat_ids) if flat_ids else np.zeros(0, dtype=np.int64)
    _require(all_ids.size == total_steps * draws_per_step,
             "sampled_ids total draws mismatch")
    _require(all_ids.size == planned_tokens // context,
             "sampled_ids total draws != tokens/context")

    # ---------------------------------------------------------------- evals
    eval_cfg = training["evaluation"]
    eval_interval = int(eval_cfg["interval_tokens"])
    expected_evals = _expected_eval_schedule(total_steps, tokens_per_step, eval_interval)
    val_records = [e for e in evals if e.get("split") == "validation"]
    test_records = [e for e in evals if e.get("split") == "test"]
    _require(len(val_records) == len(expected_evals), "validation eval count mismatch")
    max_val_blocks = eval_cfg.get("max_validation_blocks")
    final_max_val_blocks = eval_cfg.get("final_max_validation_blocks", max_val_blocks)
    n_val_blocks = None
    val_meta_path = proc / "validation_blocks_meta.json"
    if val_meta_path.exists():
        n_val_blocks = int(_read_json(val_meta_path)["num_blocks"])
    for rec, (exp_step, exp_tokens, is_final) in zip(val_records, expected_evals):
        _require(int(rec["step"]) == exp_step and int(rec["tokens_seen"]) == exp_tokens,
                 f"validation eval at step {rec['step']}/{rec['tokens_seen']} != expected {exp_step}/{exp_tokens}")
        loss = float(rec["loss"])
        _require(math.isfinite(loss) and loss > 0, "validation loss is not finite/positive")
        _require(_close(rec["perplexity"], math.exp(min(loss, 100.0)), tol=1e-6), "validation perplexity mismatch")
        _require(int(rec["blocks_evaluated"]) == int(rec["tokens_evaluated"]) // context,
                 "validation tokens_evaluated != blocks_evaluated * context")
        limit = final_max_val_blocks if is_final else max_val_blocks
        if limit is None:
            if n_val_blocks is not None:
                _require(int(rec["blocks_evaluated"]) == n_val_blocks, "full validation block count mismatch")
        else:
            expected_blocks = None
            if n_val_blocks is not None:
                idx = np.linspace(0, n_val_blocks - 1, num=int(limit))
                expected_blocks = int(np.unique(np.round(idx).astype(np.int64)).size)
            if expected_blocks is not None:
                _require(int(rec["blocks_evaluated"]) == expected_blocks, "validation block subset size mismatch")
    final_val = val_records[-1]
    _require(_close(summary["final_validation_loss"], final_val["loss"], tol=1e-9),
             "summary final_validation_loss differs from evals.jsonl")
    _require(_close(summary["final_validation_perplexity"], final_val["perplexity"], tol=1e-6),
             "summary final_validation_perplexity differs from evals.jsonl")
    best_val = min(float(r["loss"]) for r in val_records)
    _require(_close(summary["best_validation_loss"], best_val, tol=1e-9),
             "summary best_validation_loss differs from evals.jsonl")
    run_test = bool(eval_cfg.get("run_test_at_end", True))
    if run_test:
        _require(len(test_records) == 1, "expected exactly one final test evaluation")
        trec = test_records[0]
        _require(int(trec["step"]) == total_steps and int(trec["tokens_seen"]) == planned_tokens,
                 "test evaluation is not at the final step")
        _require(_close(summary["final_test_loss"], trec["loss"], tol=1e-9),
                 "summary final_test_loss differs from evals.jsonl")
        test_meta_path = proc / "test_blocks_meta.json"
        max_test = eval_cfg.get("max_test_blocks")
        if test_meta_path.exists() and max_test is None:
            n_test = int(_read_json(test_meta_path)["num_blocks"])
            _require(int(trec["blocks_evaluated"]) == n_test,
                     "full test block count mismatch")
    else:
        _require(len(test_records) == 0, "unexpected test eval when run_test_at_end is false")
        _require(summary.get("final_test_loss") is None, "final_test_loss should be null")

    # ---------------------------------------------------------------- generations / resume log consistency
    gen_log_path = run_dir / "generations.jsonl"
    sample_prompts = list(training.get("logging", {}).get("sample_prompts") or [])
    if sample_prompts:
        _require(gen_log_path.is_file(), "generations.jsonl is missing")
        gens = _read_jsonl(gen_log_path)
        expected_gen_steps: List[int] = []
        for exp_step, _, _ in expected_evals:
            expected_gen_steps.extend([exp_step] * len(sample_prompts))
        _require([int(g.get("step", -1)) for g in gens] == expected_gen_steps,
                 "generations.jsonl steps do not match one record per prompt per eval "
                 "(duplicate or missing records; resume log truncation failed?)")
        for g in gens:
            _require(int(g.get("tokens_seen")) == int(g["step"]) * tokens_per_step,
                     "generation tokens_seen mismatch")
            _require(isinstance(g.get("prompt"), str) and isinstance(g.get("completion"), str),
                     "generation record malformed")
            _require(isinstance(g.get("completion_ids"), list),
                     "generation completion_ids missing")
    elif gen_log_path.exists():
        _require(len(_read_jsonl(gen_log_path)) == 0,
                 "generations.jsonl should be empty when sample_prompts is empty")

    # ---------------------------------------------------------------- sampler stats / exposure
    _require(len(sampler_stats) == len(expected_evals),
             "sampler_stats.jsonl count does not match validation evals")
    sampler_cfg = cfg["sampler"]
    sampler_type = sampler_cfg["type"]
    _require(sampler_type in ("random", "easy_to_hard", "hard_to_easy", "adaptive"),
             f"Unsupported M4 sampler type in run config: {sampler_type}")
    final_sampler_stats = summary["sampler_final_stats"]
    _require(final_sampler_stats.get("type") == sampler_type, "summary sampler type mismatch")
    _require(final_sampler_stats.get("candidate_buckets_sha1") == bucket_sha1,
             "summary sampler candidate_buckets_sha1 mismatch")
    _require(final_sampler_stats.get("probe_sets_sha1") == probe_sha1,
             "summary sampler probe_sets_sha1 mismatch")
    _require(final_sampler_stats.get("bucket_names") == bucket_names, "summary bucket_names mismatch")
    _require(
        final_sampler_stats.get("eligible_bucket_sizes")
        == {name: int(eligible_counts[i]) for i, name in enumerate(bucket_names)},
        "summary eligible bucket sizes mismatch",
    )
    _require(int(final_sampler_stats.get("num_eligible_blocks")) == num_eligible,
             "summary num_eligible_blocks mismatch")
    _require(int(final_sampler_stats.get("num_probe_blocks")) == int(probe_mask.sum()),
             "summary num_probe_blocks mismatch")
    if sampler_type == "random":
        floor = cap = None
    elif sampler_type in ("easy_to_hard", "hard_to_easy"):
        floor = float(sampler_cfg.get("probability_floor", 0.02))
        cap = float(sampler_cfg.get("probability_cap", 0.25))
    else:
        floor = float(sampler_cfg.get("probability_floor", 0.02))
        cap = float(sampler_cfg.get("probability_cap", 0.25))

    # Per-eval exposure and probe-loss checks, plus sampler-type reconstruction.
    final_exposure = final_sampler_stats["exposure"]
    reconstructed_final_dist = np.full(k, 1.0 / float(k), dtype=np.float64)
    adaptive_last_losses: Optional[np.ndarray] = None
    adaptive_smoothed = np.zeros(k, dtype=np.float64)
    adaptive_current = np.full(k, 1.0 / float(k), dtype=np.float64)
    adaptive_updates = 0
    eval_distributions: List[Tuple[int, np.ndarray]] = []
    for eval_index, (rec, (exp_step, exp_tokens, _)) in enumerate(
        zip(sampler_stats, expected_evals), start=1
    ):
        _require(int(rec["step"]) == exp_step and int(rec["tokens_seen"]) == exp_tokens,
                 f"sampler_stats record step {rec['step']} != expected eval {exp_step}")
        _require(rec.get("probe_sets_sha1") == probe_sha1, "sampler_stats probe fingerprint mismatch")
        _require(rec.get("probe_candidate_buckets_sha1") == bucket_sha1,
                 "sampler_stats candidate bucket fingerprint mismatch")
        _require(int(rec.get("probe_seed")) == int(loaded["probe_seed"]),
                 "sampler_stats probe_seed mismatch")
        prob_records = rec.get("probe_losses")
        _require(isinstance(prob_records, Mapping) and set(prob_records) == set(bucket_names),
                 f"sampler_stats step {exp_step}: probe_losses buckets mismatch")
        probe_loss_values = {}
        for name in bucket_names:
            entry = prob_records[name]
            if isinstance(entry, Mapping):
                _require(int(entry["blocks_evaluated"]) == int(loaded["probe_blocks_per_bucket"]),
                         f"probe bucket {name} blocks_evaluated mismatch")
                _require(int(entry["tokens_evaluated"]) == int(loaded["probe_blocks_per_bucket"]) * context,
                         f"probe bucket {name} tokens_evaluated mismatch")
                value = float(entry["loss"])
            else:
                value = float(entry)
            _require(math.isfinite(value) and value > 0,
                     f"probe bucket {name} loss is not finite/positive")
            probe_loss_values[name] = value
        losses_arr = np.array([probe_loss_values[name] for name in bucket_names], dtype=np.float64)

        prefix_ids = np.concatenate(per_step_ids[: int(exp_step)])
        expected_exp = _exposure_from_ids(
            prefix_ids, bucket_names, bucket_of_block, eligible_mask, num_examples
        )
        expected_exp["eligible_blocks"] = num_eligible
        sstats = rec["sampler"]
        _check_exposure(sstats["exposure"], expected_exp, bucket_names, f"sampler_stats step {exp_step}")

        if sampler_type == "random":
            _require(sstats.get("sampling") == "uniform_eligible_blocks_with_replacement",
                     "random sampler exposure method mismatch")
            cur = validate_distribution(
                list(sstats["current_distribution"].values()), size=k, name="random current_distribution"
            )
            _require(np.allclose(cur, uniform_eligible, atol=1e-12), "random current distribution != uniform eligible")
            reconstructed_final_dist = cur.copy()
        elif sampler_type in ("easy_to_hard", "hard_to_easy"):
            kappa = float(sampler_cfg.get("kappa", 2.0))
            schedule = str(sampler_cfg.get("schedule", "linear"))
            _require(schedule == "linear", "unsupported curriculum schedule in config")
            p_easy, p_hard = _curriculum_endpoints(k, kappa, floor, cap)
            if sampler_type == "easy_to_hard":
                initial, final = p_easy, p_hard
            else:
                initial, final = p_hard, p_easy
            _require(sstats.get("direction") == sampler_type, "curriculum direction mismatch")
            _require(_close_dict(sstats["initial_distribution"], dict(zip(bucket_names, initial))),
                     "curriculum initial_distribution mismatch")
            _require(_close_dict(sstats["final_distribution"], dict(zip(bucket_names, final))),
                     "curriculum final_distribution mismatch")
            total_planned = total_steps * draws_per_step
            draws_done = int(exp_step) * draws_per_step
            lambda_exp = min(1.0, max(0.0, float(draws_done) / float(total_planned)))
            _require(_close(sstats.get("lambda"), lambda_exp, tol=1e-12), "curriculum lambda mismatch")
            _require(_close(sstats.get("progress_fraction"), lambda_exp, tol=1e-12),
                     "curriculum progress_fraction mismatch")
            cur_exp = (1.0 - lambda_exp) * initial + lambda_exp * final
            cur = validate_distribution(
                list(sstats["current_distribution"].values()), size=k, name="curriculum current_distribution"
            )
            _require(np.allclose(cur, cur_exp, atol=1e-9), "curriculum current_distribution mismatch")
            _require(float(cur.min()) >= floor - 1e-9 and float(cur.max()) <= cap + 1e-9,
                     "curriculum distribution violates floor/cap")
            reconstructed_final_dist = cur.copy()
        else:
            beta = float(sampler_cfg.get("progress_smoothing_beta", 0.5))
            alpha = float(sampler_cfg.get("uniform_mix_alpha", 0.2))
            _require(int(sstats.get("eval_count")) == eval_index, "adaptive eval_count mismatch")
            _require(float(sstats.get("progress_smoothing_beta")) == beta, "adaptive beta mismatch")
            _require(float(sstats.get("uniform_mix_alpha")) == alpha, "adaptive alpha mismatch")
            _require(float(sstats.get("probability_floor")) == floor, "adaptive floor mismatch")
            _require(float(sstats.get("probability_cap")) == cap, "adaptive cap mismatch")
            last_update = sstats.get("last_update")
            _require(isinstance(last_update, Mapping), "adaptive last_update missing")
            _require(int(last_update.get("step")) == exp_step, "adaptive last_update.step mismatch")
            if adaptive_last_losses is None:
                _require(adaptive_updates == 0 and last_update.get("kind") == "baseline",
                         "adaptive first eval must be baseline")
                _require(last_update.get("updated") is False, "adaptive baseline marked updated")
                _require(_close_dict(last_update["probe_losses"], dict(zip(bucket_names, losses_arr))),
                         "adaptive baseline probe_losses mismatch")
                exp_raw = np.zeros(k)
                exp_smoothed = np.zeros(k)
                exp_cur = np.full(k, 1.0 / float(k))
                exp_fallback = False
            else:
                adaptive_updates += 1
                with np.errstate(over="ignore", invalid="ignore"):
                    raw = adaptive_last_losses - losses_arr
                raw = np.nan_to_num(raw, nan=0.0, posinf=1e6, neginf=-1e6)
                raw = np.clip(raw, -1e6, 1e6)
                with np.errstate(over="ignore", invalid="ignore"):
                    adaptive_smoothed = beta * adaptive_smoothed + (1.0 - beta) * raw
                adaptive_smoothed = np.nan_to_num(
                    adaptive_smoothed, nan=0.0, posinf=1e6, neginf=-1e6
                )
                adaptive_smoothed = np.clip(adaptive_smoothed, -1e6, 1e6)
                exp_raw = raw
                exp_smoothed = adaptive_smoothed.copy()
                p_prog = progress_to_distribution(exp_smoothed)
                exp_fallback = not bool(np.any(exp_smoothed > 0.0))
                mixed = mix_with_uniform(p_prog, alpha)
                exp_cur = apply_floor_cap(mixed, floor, cap)
                adaptive_current = exp_cur.copy()
                _require(last_update.get("kind") == "update" and last_update.get("updated") is True,
                         "adaptive update record malformed")
                _require(bool(last_update["fallback"]) == exp_fallback, "adaptive fallback flag mismatch")
                _require(_close_dict(last_update["progress_distribution"], dict(zip(bucket_names, p_prog))),
                         "adaptive progress_distribution mismatch")
                _require(_close_dict(last_update["mixed_distribution"], dict(zip(bucket_names, mixed))),
                         "adaptive mixed_distribution mismatch")
            adaptive_last_losses = losses_arr
            _require(int(sstats["update_events"]) == adaptive_updates, "adaptive update_events mismatch")
            _require(_close_dict(last_update["raw_progress"], dict(zip(bucket_names, exp_raw))),
                     "adaptive raw_progress mismatch")
            _require(_close_dict(last_update["smoothed_progress"], dict(zip(bucket_names, exp_smoothed))),
                     "adaptive smoothed_progress mismatch")
            _require(_close_dict(sstats["smoothed_progress"], dict(zip(bucket_names, exp_smoothed))),
                     "adaptive smoothed_progress stats mismatch")
            _require(_close_dict(last_update["distribution"], dict(zip(bucket_names, exp_cur))),
                     "adaptive last_update distribution mismatch")
            _require(_close_dict(sstats["current_probs"] if "current_probs" in sstats else sstats["current_distribution"],
                                 dict(zip(bucket_names, exp_cur))),
                     "adaptive current distribution mismatch")
            _require(_close_dict(sstats["last_probe_losses"], dict(zip(bucket_names, losses_arr))),
                     "adaptive last_probe_losses mismatch")
            cur = validate_distribution(
                list(sstats["current_distribution"].values()), size=k, name="adaptive current_distribution"
            )
            _require(float(cur.min()) >= floor - 1e-9 and float(cur.max()) <= cap + 1e-9,
                     "adaptive distribution violates floor/cap")
            _require(abs(float(cur.sum()) - 1.0) <= 1e-9, "adaptive distribution not normalised")
            reconstructed_final_dist = exp_cur.copy()
        eval_distributions.append(
            (exp_step, validate_distribution(
                list(sstats["current_distribution"].values()), size=k,
                name=f"logged current_distribution at step {exp_step}",
            ))
        )

    # Final sampler stats must equal the last logged record (same final state).
    _require(final_sampler_stats == sampler_stats[-1]["sampler"],
             "summary sampler_final_stats differs from final sampler_stats.jsonl record")
    _check_exposure(final_exposure, _exposure_from_ids(
        all_ids, bucket_names, bucket_of_block, eligible_mask, num_examples
    ), bucket_names, "summary exposure")
    _require(int(final_exposure["eligible_blocks"]) == num_eligible, "exposure eligible_blocks mismatch")
    _require(_close_dict(final_exposure["actual_bucket_distribution"], {
        name: float((np.bincount(bucket_of_block[all_ids], minlength=k)[i]) / float(all_ids.size))
        for i, name in enumerate(bucket_names)
    }), "summary actual_bucket_distribution differs from sampled IDs")
    # intended_minus_actual / error fields must match the reported actual/intended pair.
    actual = validate_distribution(
        list(final_exposure["actual_bucket_distribution"].values()), size=k, name="actual bucket distribution"
    )
    intended = validate_distribution(
        list(final_exposure["intended_bucket_distribution"].values()), size=k,
        name="intended bucket distribution",
    )
    diff = intended - actual
    _require(_close_dict(final_exposure["intended_minus_actual_abs"], {
        name: float(abs(diff[i])) for i, name in enumerate(bucket_names)
    }), "intended_minus_actual_abs inconsistent with actual/intended distributions")
    _require(_close(final_exposure["l1_bucket_distribution_error"], float(np.abs(diff).sum())),
             "l1_bucket_distribution_error inconsistent")
    _require(_close(final_exposure["max_bucket_distribution_error"], float(np.abs(diff).max())),
             "max_bucket_distribution_error inconsistent")

    # Independently compute the intended distribution averaged over all draws.
    if sampler_type == "random":
        expected_intended = uniform_eligible
    elif sampler_type in ("easy_to_hard", "hard_to_easy"):
        kappa = float(sampler_cfg.get("kappa", 2.0))
        p_easy, p_hard = _curriculum_endpoints(k, kappa, floor, cap)
        initial, final = (p_easy, p_hard) if sampler_type == "easy_to_hard" else (p_hard, p_easy)
        expected_intended = _expected_curriculum_intended(
            total_steps, draws_per_step, micro_bs, grad_accum, initial, final
        )
    else:
        mass = np.zeros(k, dtype=np.float64)
        for step in range(1, total_steps + 1):
            applicable = [dist for (estep, dist) in eval_distributions if estep < step]
            dist = applicable[-1] if applicable else np.full(k, 1.0 / float(k))
            mass += float(draws_per_step) * dist
        expected_intended = mass / float(total_steps * draws_per_step)
    _check_intended_distribution(
        final_exposure["intended_bucket_distribution"], expected_intended, bucket_names,
        "summary intended_bucket_distribution", floor=floor, cap=cap,
    )
    _require(summary["exposure_final"]["total_draws"] == int(all_ids.size),
             "legacy exposure_final total_draws differs from sampled IDs")
    _require(summary["exposure_final"]["unique_examples_seen"] == int(np.unique(all_ids).size),
             "legacy exposure_final unique_examples_seen differs from sampled IDs")
    if sampler_type == "adaptive":
        _require(_close_dict(final_sampler_stats["current_distribution"],
                             dict(zip(bucket_names, reconstructed_final_dist))),
                 "adaptive final current_distribution mismatch")
        _require(_close_dict(final_sampler_stats["smoothed_progress"],
                             dict(zip(bucket_names, adaptive_smoothed))),
                 "adaptive final smoothed_progress mismatch")
        _require(int(final_sampler_stats["update_events"]) == adaptive_updates,
                 "adaptive final update_events mismatch")
        _require(int(final_sampler_stats["eval_count"]) == len(expected_evals),
                 "adaptive final eval_count mismatch")
    if sampler_type in ("easy_to_hard", "hard_to_easy"):
        last_sched = sampler_stats[-1]["sampler"]
        draws_done = total_steps * draws_per_step
        total_planned = total_steps * draws_per_step
        _require(_close(float(last_sched["lambda"]), 1.0, tol=1e-12),
                 "curriculum should finish schedule at final eval")
        _require(draws_done == total_planned, "curriculum planned draws mismatch")
        _require(_close_dict(last_sched["current_distribution"],
                             last_sched["final_distribution"], tol=1e-9),
                 "curriculum final distribution should equal final endpoint")
    if sampler_type == "random":
        _require(final_sampler_stats.get("sampling") == "uniform_eligible_blocks_with_replacement",
                 "random sampling method mismatch")
        _require(summary.get("sampler_final_stats", {}).get("type") == "random", "random type mismatch")

    # ---------------------------------------------------------------- final checkpoint
    ckpt = load_checkpoint(run_dir / "checkpoints" / "final.pt", map_location="cpu")
    _require(int(ckpt["step"]) == total_steps, "checkpoint step mismatch")
    _require(int(ckpt["tokens_seen"]) == planned_tokens, "checkpoint tokens_seen mismatch")
    _require(int(ckpt["total_steps"]) == total_steps, "checkpoint total_steps mismatch")
    _require(ckpt.get("probe_sets_sha1") == probe_sha1, "checkpoint probe fingerprint mismatch")
    _require(ckpt.get("probe_candidate_buckets_sha1") == bucket_sha1,
             "checkpoint candidate bucket fingerprint mismatch")
    _require(int(ckpt.get("probe_seed")) == int(loaded["probe_seed"]), "checkpoint probe_seed mismatch")
    _require(int(ckpt.get("probe_blocks_per_bucket")) == int(loaded["probe_blocks_per_bucket"]),
             "checkpoint probe_blocks_per_bucket mismatch")
    _require(ckpt.get("config") == cfg, "checkpoint config differs from run_config.yaml")
    _require(ckpt.get("config_sha256") == metadata["config_sha256"], "checkpoint config hash mismatch")
    _require(ckpt["sampler"]["type"] == sampler_type, "checkpoint sampler type mismatch")
    _require(int(ckpt["sampler"]["examples_returned"]) == int(all_ids.size),
             "checkpoint sampler examples_returned differs from sampled IDs")
    _require(int(ckpt["sampler"]["total_draws_planned"]) == int(all_ids.size),
             "checkpoint sampler total_draws_planned mismatch")
    _require(isinstance(ckpt["sampler"].get("rng_state"), Mapping),
             "checkpoint sampler RNG state missing")
    if sampler_type == "random":
        _require(ckpt["sampler"].get("config") == {"type": "random"},
                 "checkpoint random sampler config mismatch")
    elif sampler_type in ("easy_to_hard", "hard_to_easy"):
        kappa = float(sampler_cfg.get("kappa", 2.0))
        expected_ckpt_cfg = {
            "type": sampler_type,
            "kappa": kappa,
            "probability_floor": floor,
            "probability_cap": cap,
            "schedule": "linear",
        }
        _require(ckpt["sampler"].get("config") == expected_ckpt_cfg,
                 "checkpoint curriculum sampler config mismatch")
        # The static curriculum state is (RNG, examples_returned, schedule
        # horizon); all are checked above, and the final distribution was
        # independently reconstructed from the logged eval schedule.
        _require(int(ckpt["sampler"]["examples_returned"])
                 == int(ckpt["sampler"]["total_draws_planned"]),
                 "finished curriculum must have consumed the whole schedule horizon")
    ckpt_exposure = ckpt["sampler"]["exposure"]
    _require(int(ckpt_exposure["total_draws"]) == int(all_ids.size),
             "checkpoint sampler exposure total_draws mismatch")
    ckpt_bucket_draws = {name: int(v) for name, v in zip(
        ckpt_exposure["bucket_names"], ckpt_exposure["bucket_draws"])}
    _require(ckpt_bucket_draws == final_exposure["draws_per_bucket"],
             "checkpoint exposure draws_per_bucket mismatch")
    ckpt_intended = np.asarray(ckpt_exposure["intended_mass"], dtype=np.float64) / float(all_ids.size)
    _require(np.allclose(
        ckpt_intended,
        [final_exposure["intended_bucket_distribution"][name] for name in bucket_names],
        atol=1e-9, rtol=0.0,
    ), "checkpoint exposure intended distribution mismatch")
    ckpt_sampler_counts = np.asarray(ckpt_exposure["counts"], dtype=np.int64)
    _require(np.array_equal(ckpt_sampler_counts, np.bincount(all_ids, minlength=num_examples)),
             "checkpoint sampler exposure counts differ from sampled IDs")
    ckpt_counts = np.asarray(ckpt["tracker"]["counts"], dtype=np.int64)
    _require(ckpt_counts.shape == (num_examples,), "checkpoint tracker counts shape mismatch")
    _require(np.array_equal(ckpt_counts, np.bincount(all_ids, minlength=num_examples)),
             "checkpoint tracker counts differ from sampled IDs")
    if sampler_type == "adaptive":
        expected_adaptive_cfg = {
            "type": "adaptive",
            "progress_smoothing_beta": float(sampler_cfg.get("progress_smoothing_beta", 0.5)),
            "uniform_mix_alpha": float(sampler_cfg.get("uniform_mix_alpha", 0.2)),
            "probability_floor": floor,
            "probability_cap": cap,
        }
        _require(ckpt["sampler"].get("config") == expected_adaptive_cfg,
                 "checkpoint adaptive sampler config mismatch")
        _require(np.allclose(np.asarray(ckpt["sampler"]["current_probs"], dtype=np.float64),
                             reconstructed_final_dist, atol=1e-9),
                 "checkpoint adaptive current_probs mismatch")
        _require(int(ckpt["sampler"]["update_events"]) == adaptive_updates,
                 "checkpoint adaptive update_events mismatch")
        _require(int(ckpt["sampler"]["eval_count"]) == len(expected_evals),
                 "checkpoint adaptive eval_count mismatch")
        _require(ckpt["sampler"].get("last_update") == final_sampler_stats.get("last_update"),
                 "checkpoint adaptive last_update mismatch")
    if summary.get("final_checkpoint") != "checkpoints/final.pt":
        _require((run_dir / str(summary.get("final_checkpoint"))).is_file(),
                 "summary final_checkpoint path missing")

    # ---------------------------------------------------------------- report
    exposure_report = {
        k_name: final_exposure[k_name]
        for k_name in (
            "scope", "num_examples_total", "eligible_blocks", "total_block_draws", "total_draws",
            "draws_per_bucket", "actual_bucket_distribution", "intended_bucket_distribution",
            "l1_bucket_distribution_error", "max_bucket_distribution_error",
            "unique_blocks_sampled", "fraction_examples_seen", "repeat_draws", "repeat_rate",
            "never_seen_fraction", "examples_seen_once", "examples_never_seen",
            "exposure_entropy_nats", "max_exposure", "min_exposure", "mean_exposure",
            "max_over_mean_exposure", "bucket_exposure_entropy_nats",
        )
    }
    return {
        "valid": True,
        "run_dir": str(run_dir),
        "run_name": run_dir.name,
        "arm": summary.get("arm"),
        "seed": int(summary["seed"]),
        "sampler_type": sampler_type,
        "status": summary["status"],
        "step": int(summary["step"]),
        "tokens_seen": int(summary["tokens_seen"]),
        "budget_requested_tokens": int(summary["max_tokens"]),
        "final_validation_loss": float(summary["final_validation_loss"]),
        "final_validation_perplexity": float(summary["final_validation_perplexity"]),
        "final_test_loss": summary.get("final_test_loss"),
        "best_validation_loss": float(summary["best_validation_loss"]),
        "wall_time_seconds": float(summary["wall_time_seconds"]),
        "train_time_seconds": float(summary["train_time_seconds"]),
        "eval_time_seconds": float(summary["eval_time_seconds"]),
        "tokens_per_sec_overall": float(summary["tokens_per_sec_overall"]),
        "peak_vram_mb": float(summary["peak_vram_mb"]),
        "sampler_type_logged": sampler_type,
        "exposure": exposure_report,
        "probe": {
            "candidate_buckets_sha1": bucket_sha1,
            "probe_sets_sha1": probe_sha1,
            "probe_seed": int(loaded["probe_seed"]),
            "probe_blocks_per_bucket": int(loaded["probe_blocks_per_bucket"]),
        },
        "git": git,
        "fingerprints": fps,
        "paths": {
            "summary": str(run_dir / "summary.json"),
            "final_checkpoint": str(run_dir / "checkpoints" / "final.pt"),
        },
    }


__all__ = ["RunValidationError", "validate_run"]
