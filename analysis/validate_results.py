"""Independent validation and assembly of the confirmatory main-matrix dataset.

The loader never trusts the matrix report or ``summary.json`` alone:

* every expected run directory is re-validated with
  :func:`curriculum_lab.evaluation.run_audit.validate_run` (config hashes,
  dataset/tokenizer/difficulty fingerprints, sampled IDs, probe exclusion,
  evaluation records, sampler probability replay, exposure recomputation,
  adaptive formula replay and final-checkpoint state);
* run/seed provenance, frozen sampler configs, protocol schedule and retained
  checkpoint set are checked independently;
* the deterministic initial model weights are reconstructed on CPU for each
  seed and hashed, proving that arms in one seed group start identically;
* failed, incomplete or unexpected directories are recorded with reasons and
  never enter the analysis dataset.

The output is one machine-readable JSON object containing every validated
run's raw logs plus compact provenance/validation records.  Derived metrics,
contrasts, audits and plots are built only from this object.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .load_results import (
    ADDENDUM_PATH,
    ARMS,
    BUCKET_NAMES,
    EXPECTED_BUDGET_TOKENS,
    EXPECTED_CANDIDATE_BUCKETS_SHA1,
    EXPECTED_CHECKPOINT_INTERVAL_TOKENS,
    EXPECTED_COMMIT,
    EXPECTED_DATASET_REVISION,
    EXPECTED_DIFFICULTY_FILE_SHA256,
    EXPECTED_DRAWS,
    EXPECTED_DRAWS_PER_STEP,
    EXPECTED_ELIGIBLE_BLOCKS,
    EXPECTED_ENVIRONMENT,
    EXPECTED_FINAL_TEST_SPLIT,
    EXPECTED_FINAL_VAL_BLOCKS,
    EXPECTED_FINAL_VAL_SPLIT,
    EXPECTED_FINAL_VAL_TOKENS_EVALUATED,
    EXPECTED_GENERATION_PROMPTS,
    EXPECTED_PACKED_BLOCKS_SHA256,
    EXPECTED_PARAM_COUNT,
    EXPECTED_PERIODIC_BLOCKS,
    EXPECTED_PERIODIC_EVALS,
    EXPECTED_PERIODIC_STEPS,
    EXPECTED_PERIODIC_TOKENS_EVALUATED,
    EXPECTED_PER_BUCKET_BLOCKS,
    EXPECTED_PER_BUCKET_ELIGIBLE,
    EXPECTED_PERSISTED_PERIODIC_CHECKPOINT_STEPS,
    EXPECTED_PLANNED_TOKENS,
    EXPECTED_PROBE_BLOCKS_PER_BUCKET,
    EXPECTED_PROBE_NUM_BLOCKS,
    EXPECTED_PROBE_SEED,
    EXPECTED_PROBE_SETS_SHA1,
    EXPECTED_SAMPLER_CONFIG,
    EXPECTED_STEPS,
    EXPECTED_TEST_BLOCKS,
    EXPECTED_TEST_BLOCKS_PACKED,
    EXPECTED_TEST_TOKENS_EVALUATED,
    EXPECTED_TOKENIZER_SHA256,
    EXPECTED_TOKENS,
    EXPECTED_TOKENS_PER_STEP,
    EXPECTED_TRAIN_BLOCKS,
    EXPECTED_VAL_BLOCKS,
    REPO_ROOT,
    REQUIRED_RUN_FILES,
    SEEDS,
    AnalysisDataError,
    expected_run_names,
    list_main_run_directories,
    load_json,
    load_matrix_report,
    load_run_files,
    run_name_for,
)

DEFAULT_MATRIX_REPORT = REPO_ROOT / "results" / "matrix_main.json"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_DATASET_OUT = REPO_ROOT / "results" / "validated_main_dataset.json"
# SHA-256 of the shared resolved model-config dict, checked against every run.
EXPECTED_MODEL_CONFIG_SHA256 = (
    "48a2895c297fa2bd53f34294a8bc3395a9875e415572facb09fabc1a3b0570b4"
)
EXPECTED_PROBE_CANDIDATE_BUCKETS_SHA1 = EXPECTED_CANDIDATE_BUCKETS_SHA1
EXPECTED_SAMPLER_TYPE = {
    "A": "random",
    "B": "easy_to_hard",
    "C": "hard_to_easy",
    "D": "adaptive",
}
VALID_STATUSES = ("completed_validated", "resumed_completed_validated")


def _close(a: float, b: float, tol: float = 1e-9) -> bool:
    return math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a) - float(b)) <= tol


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def initial_state_sha256(seed: int, model_cfg: Mapping[str, Any]) -> str:
    """Reconstruct the CPU initial weights exactly as Trainer does and hash them.

    ``Trainer.__init__`` calls ``set_global_seed(seed)``, builds ``GPT`` from
    the shared config and calls ``model.init_weights(generator=gen)`` where
    ``gen = torch.Generator(device="cpu").manual_seed(model_init_seed)``.  The
    model config contains only tensor shapes/initialization rules and does not
    affect RNG state before ``init_weights`` is called.
    """
    repo_root = Path(REPO_ROOT)
    src = str(repo_root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import torch  # local import keeps the rest of the module importable without torch
    from curriculum_lab.model.transformer import GPT, GPTConfig

    cfg_obj = GPTConfig.from_dict(dict(model_cfg))
    model = GPT(cfg_obj)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    model.init_weights(generator=gen)
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        t = tensor.detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("ascii"))
        h.update(str(t.dtype).encode("ascii"))
        h.update(t.numpy().tobytes())
    del model
    return h.hexdigest()


def _check_periodic_evals(
    run_name: str, evals: Sequence[Mapping[str, Any]], errors: List[str]
) -> None:
    periodic = [
        e for e in evals
        if e.get("split") == EXPECTED_FINAL_VAL_SPLIT and int(e.get("step", -1)) < EXPECTED_STEPS
    ]
    steps = [int(e["step"]) for e in periodic]
    if len(periodic) != EXPECTED_PERIODIC_EVALS:
        errors.append(f"{run_name}: periodic eval count {len(periodic)} != {EXPECTED_PERIODIC_EVALS}")
    if steps != list(EXPECTED_PERIODIC_STEPS):
        errors.append(f"{run_name}: periodic eval steps differ from protocol grid")
    last_elapsed = -math.inf
    for e in periodic:
        step = int(e["step"])
        for key, expected in (
            ("blocks_evaluated", EXPECTED_PERIODIC_BLOCKS),
            ("tokens_evaluated", EXPECTED_PERIODIC_TOKENS_EVALUATED),
        ):
            if int(e.get(key, -1)) != expected:
                errors.append(f"{run_name}: periodic step {step} {key}={e.get(key)} != {expected}")
        loss = float(e.get("loss", float("nan")))
        ppl = float(e.get("perplexity", float("nan")))
        if not (math.isfinite(loss) and loss > 0.0):
            errors.append(f"{run_name}: periodic step {step} invalid loss {loss}")
        if math.isfinite(loss) and math.isfinite(ppl) and not _close(ppl, math.exp(loss), 1e-6):
            errors.append(f"{run_name}: periodic step {step} perplexity != exp(loss)")
        elapsed = e.get("elapsed_s")
        if elapsed is None or not math.isfinite(float(elapsed)) or float(elapsed) <= 0.0:
            errors.append(f"{run_name}: periodic step {step} invalid elapsed_s {elapsed!r}")
        else:
            if float(elapsed) < last_elapsed - 1e-6:
                errors.append(f"{run_name}: periodic elapsed_s decreases at step {step}")
            last_elapsed = float(elapsed)
        if int(e.get("tokens_seen", -1)) != step * EXPECTED_TOKENS_PER_STEP:
            errors.append(f"{run_name}: periodic step {step} tokens_seen mismatch")


def _check_final_evals(
    run_name: str,
    summary: Mapping[str, Any],
    evals: Sequence[Mapping[str, Any]],
    errors: List[str],
) -> None:
    final_step = int(summary.get("step", -1))
    val = [
        e for e in evals
        if e.get("split") == EXPECTED_FINAL_VAL_SPLIT and int(e.get("step", -1)) == final_step
    ]
    test = [
        e for e in evals
        if e.get("split") == EXPECTED_FINAL_TEST_SPLIT and int(e.get("step", -1)) == final_step
    ]
    if len(val) != 1:
        errors.append(f"{run_name}: expected exactly one final validation record, found {len(val)}")
    else:
        v = val[0]
        if int(v.get("blocks_evaluated", -1)) != EXPECTED_FINAL_VAL_BLOCKS:
            errors.append(f"{run_name}: final validation blocks {v.get('blocks_evaluated')}")
        if int(v.get("tokens_evaluated", -1)) != EXPECTED_FINAL_VAL_TOKENS_EVALUATED:
            errors.append(f"{run_name}: final validation tokens {v.get('tokens_evaluated')}")
        if int(v.get("tokens_seen", -1)) != EXPECTED_TOKENS:
            errors.append(f"{run_name}: final validation tokens_seen {v.get('tokens_seen')}")
        if not _close(float(v.get("loss", float("nan"))), float(summary["final_validation_loss"]), 1e-12):
            errors.append(f"{run_name}: final validation loss differs from summary")
        if not _close(
            float(v.get("perplexity", float("nan"))),
            float(summary["final_validation_perplexity"]),
            1e-6,
        ):
            errors.append(f"{run_name}: final validation perplexity differs from summary")
        if not _close(
            float(v.get("perplexity", float("nan"))),
            math.exp(float(summary["final_validation_loss"])),
            1e-6,
        ):
            errors.append(f"{run_name}: final validation perplexity != exp(loss)")
        if v.get("elapsed_s") is not None:
            el = float(v["elapsed_s"])
            if not math.isfinite(el) or el <= 0.0:
                errors.append(f"{run_name}: final validation invalid elapsed_s {el!r}")
    if len(test) != 1:
        errors.append(f"{run_name}: expected exactly one final test record, found {len(test)}")
    else:
        t = test[0]
        if int(t.get("blocks_evaluated", -1)) != EXPECTED_TEST_BLOCKS:
            errors.append(f"{run_name}: final test blocks {t.get('blocks_evaluated')}")
        if int(t.get("tokens_evaluated", -1)) != EXPECTED_TEST_TOKENS_EVALUATED:
            errors.append(f"{run_name}: final test tokens {t.get('tokens_evaluated')}")
        if int(t.get("tokens_seen", -1)) != EXPECTED_TOKENS:
            errors.append(f"{run_name}: final test tokens_seen {t.get('tokens_seen')}")
        if not _close(float(t.get("loss", float("nan"))), float(summary["final_test_loss"]), 1e-12):
            errors.append(f"{run_name}: final test loss differs from summary")
        if not _close(
            float(t.get("perplexity", float("nan"))),
            math.exp(float(summary["final_test_loss"])),
            1e-6,
        ):
            errors.append(f"{run_name}: final test perplexity != exp(loss)")


def _check_metrics(
    run_name: str, metrics: Sequence[Mapping[str, Any]], summary: Mapping[str, Any], errors: List[str]
) -> None:
    steps = [int(r.get("step", -1)) for r in metrics]
    expected_steps = list(range(10, 1521, 10)) + [EXPECTED_STEPS]
    if steps != expected_steps:
        errors.append(f"{run_name}: metrics.jsonl log grid differs from expected 153 records")
    last_elapsed = -math.inf
    for r in metrics:
        step = int(r["step"])
        if int(r.get("tokens_seen", -1)) != step * EXPECTED_TOKENS_PER_STEP:
            errors.append(f"{run_name}: metric step {step} tokens_seen mismatch")
            break
        for key in ("train_loss", "grad_norm", "lr", "step_time_s", "tokens_per_sec", "elapsed_s"):
            val = float(r.get(key, float("nan")))
            if not math.isfinite(val):
                errors.append(f"{run_name}: metric step {step} non-finite {key}")
        val = float(r.get("elapsed_s", float("nan")))
        if math.isfinite(val) and val < last_elapsed - 1e-6:
            errors.append(f"{run_name}: metric elapsed_s decreases at step {step}")
            break
        if math.isfinite(val):
            last_elapsed = val
    if metrics and float(metrics[-1]["elapsed_s"]) > float(summary["wall_time_seconds"]) + 1e-6:
        errors.append(f"{run_name}: final logged elapsed_s exceeds summary wall time")


def _check_checkpoints(run_dir: Path, run_name: str, errors: List[str]) -> Dict[str, Any]:
    ckpt_dir = Path(run_dir) / "checkpoints"
    found = sorted(p.name for p in ckpt_dir.glob("*.pt"))
    expected = sorted(
        ["final.pt"] + [f"step_{step:07d}.pt" for step in EXPECTED_PERSISTED_PERIODIC_CHECKPOINT_STEPS]
    )
    if found != expected:
        errors.append(f"{run_name}: retained checkpoints {found} != expected {expected}")
    sizes = {p.name: int(p.stat().st_size) for p in sorted(ckpt_dir.glob("*.pt"))}
    return {"expected": expected, "found": found, "sizes_bytes": sizes, "matches": found == expected}


def _check_generations(
    run_name: str, generations: Sequence[Mapping[str, Any]], errors: List[str]
) -> None:
    expected_steps = list(EXPECTED_PERIODIC_STEPS) + [EXPECTED_STEPS]
    prompts = list(EXPECTED_GENERATION_PROMPTS)
    if len(generations) != 2 * len(expected_steps):
        errors.append(
            f"{run_name}: generations count {len(generations)} != {2 * len(expected_steps)}"
        )
    grouped: Dict[int, List[str]] = {}
    for g in generations:
        grouped.setdefault(int(g.get("step", -1)), []).append(str(g.get("prompt")))
        for key in ("prompt", "prompt_ids", "completion_ids", "completion"):
            if key not in g:
                errors.append(f"{run_name}: generation record missing {key}")
                break
        if not str(g.get("completion", "")):
            errors.append(f"{run_name}: generation record has empty completion")
    if sorted(grouped) != expected_steps:
        errors.append(f"{run_name}: generation steps differ from validation grid")
    for step, seen in grouped.items():
        if sorted(seen) != sorted(prompts):
            errors.append(f"{run_name}: generation prompts at step {step} differ: {sorted(seen)}")


def _build_sampler_history(
    run_name: str, sampler_stats: Sequence[Mapping[str, Any]], errors: List[str]
) -> List[Dict[str, Any]]:
    """Flatten sampler_stats into per-evaluation snapshots used by audits/plots."""
    history: List[Dict[str, Any]] = []
    expected_steps = list(EXPECTED_PERIODIC_STEPS) + [EXPECTED_STEPS]
    steps = [int(rec.get("step", -1)) for rec in sampler_stats]
    if steps != expected_steps:
        errors.append(f"{run_name}: sampler_stats steps {steps[:3]}... differ from eval grid")
    for idx, rec in enumerate(sampler_stats):
        step = int(rec["step"])
        sampler = rec["sampler"]
        raw_probe = rec["probe_losses"]
        probe_flat: Dict[str, float] = {}
        for b in BUCKET_NAMES:
            if b not in raw_probe:
                errors.append(f"{run_name}: sampler_stats step {step} probe missing {b}")
                continue
            p = raw_probe[b]
            loss = float(p["loss"]) if isinstance(p, Mapping) else float(p)
            if not (math.isfinite(loss) and loss > 0.0):
                errors.append(f"{run_name}: sampler_stats step {step} {b} invalid probe loss {loss}")
            probe_flat[b] = loss
            if isinstance(p, Mapping):
                if int(p.get("blocks_evaluated", EXPECTED_PROBE_BLOCKS_PER_BUCKET)) != EXPECTED_PROBE_BLOCKS_PER_BUCKET:
                    errors.append(f"{run_name}: sampler_stats step {step} {b} probe block count")
                if int(p.get("tokens_evaluated", 128 * 512)) != EXPECTED_PROBE_BLOCKS_PER_BUCKET * 512:
                    errors.append(f"{run_name}: sampler_stats step {step} {b} probe token count")
        exp = sampler.get("exposure") or {}
        if int(exp.get("total_draws", -1)) != step * EXPECTED_DRAWS_PER_STEP:
            errors.append(
                f"{run_name}: sampler exposure total_draws {exp.get('total_draws')} != step*32 at step {step}"
            )
        history.append({
            "eval_index": idx,
            "step": step,
            "tokens_seen": int(rec["tokens_seen"]),
            "probe_losses": probe_flat,
            "probe_details": raw_probe,
            "sampler_type": sampler.get("type"),
            "examples_returned": sampler.get("examples_returned"),
            "total_draws_planned": sampler.get("total_draws_planned"),
            "progress_fraction": sampler.get("progress_fraction"),
            "lambda": sampler.get("lambda"),
            "current_distribution": {
                b: float(sampler["current_distribution"][b]) for b in BUCKET_NAMES
            } if sampler.get("current_distribution") else None,
            "sampler_exposure": exp,
            "trainer_exposure": rec.get("exposure"),
            "last_update": sampler.get("last_update"),
            "initial_distribution": sampler.get("initial_distribution"),
            "final_distribution": sampler.get("final_distribution"),
            "last_probe_losses": sampler.get("last_probe_losses"),
            "smoothed_progress": sampler.get("smoothed_progress"),
            "update_events": sampler.get("update_events"),
            "eval_count": sampler.get("eval_count"),
        })
    return history


def validate_one_run(
    run_dir: Path,
    arm: str,
    seed: int,
    *,
    run_auditor: Optional[Any] = None,
    check_initial_weights: bool = True,
) -> Tuple[Optional[Dict[str, Any]], List[str], Dict[str, Any]]:
    """Independently validate one expected run and assemble its dataset record.

    Returns ``(record, errors, validation_report)``.  ``record`` is ``None``
    when any check fails; all errors are returned for the report.
    """
    run_dir = Path(run_dir)
    run_name = run_name_for(arm, int(seed))
    errors: List[str] = []
    if run_dir.name != run_name:
        errors.append(f"{run_name}: directory name mismatch: {run_dir.name}")
    if run_auditor is None:
        src = str(REPO_ROOT / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        from curriculum_lab.evaluation.run_audit import RunValidationError, validate_run

        run_auditor = validate_run
    try:
        validation = run_auditor(run_dir)
    except Exception as exc:  # RunValidationError or I/O error: exclude with reason
        return None, [f"{run_name}: independent run validation failed: {type(exc).__name__}: {exc}"], {
            "valid": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    if not validation.get("valid"):
        errors.append(f"{run_name}: validator returned valid={validation.get('valid')!r}")

    try:
        data = load_run_files(run_dir)
    except AnalysisDataError as exc:
        errors.append(f"{run_name}: cannot load run artifacts: {exc}")
        return None, errors, validation

    summary = data["summary"]
    metadata = data["metadata"]
    cfg = data["config"]
    model_info = data["model_info"]
    evals = data["evals"]
    metrics = data["metrics"]
    sampler_stats = data["sampler_stats"]
    generations = data["generations"]

    # ---------------------------------------------------------------- identity/provenance
    if summary.get("status") != "completed":
        errors.append(f"{run_name}: summary status {summary.get('status')!r} != completed")
    if summary.get("run_name") != run_name:
        errors.append(f"{run_name}: summary run_name {summary.get('run_name')!r}")
    if summary.get("arm") != arm or metadata.get("arm") != arm or cfg.get("name") != arm:
        errors.append(f"{run_name}: arm identity mismatch")
    if int(summary.get("seed", -1)) != seed or int(metadata.get("seed", -1)) != seed:
        errors.append(f"{run_name}: seed identity mismatch")
    if int(cfg.get("seed", -1)) != seed or int(cfg["training"].get("seed", -1)) != seed:
        errors.append(f"{run_name}: config seed mismatch")
    if cfg["training"].get("model_init_seed") is not None:
        errors.append(f"{run_name}: model_init_seed is not null (protocol uses run seed)")
    if int(summary.get("model_init_seed", -1)) != seed or int(metadata.get("model_init_seed", -1)) != seed:
        errors.append(f"{run_name}: recorded model_init_seed != run seed")
    if int(model_info.get("model_init_seed", -1)) != seed:
        errors.append(f"{run_name}: model_info init seed mismatch")
    if int(model_info.get("param_count", -1)) != EXPECTED_PARAM_COUNT:
        errors.append(f"{run_name}: model_info param count mismatch")

    git = metadata.get("git") or {}
    if git.get("commit") != EXPECTED_COMMIT:
        errors.append(f"{run_name}: metadata commit {git.get('commit')!r} != frozen main commit {EXPECTED_COMMIT}")
    if git.get("dirty") is not False:
        errors.append(f"{run_name}: metadata dirty flag is {git.get('dirty')!r}")
    sgit = summary.get("git") or {}
    if sgit.get("commit") != EXPECTED_COMMIT or sgit.get("dirty") is not False:
        errors.append(f"{run_name}: summary git provenance {sgit!r} differs from expected clean commit")
    if (validation.get("git") or {}).get("commit") != EXPECTED_COMMIT or (validation.get("git") or {}).get("dirty") is not False:
        errors.append(f"{run_name}: validation report git provenance differs")

    # Environment provenance (static fields, ignoring per-run timestamp).
    env = metadata.get("environment") or {}
    if env.get("python") is None or not str(env.get("python", "")).startswith(EXPECTED_ENVIRONMENT["python_prefix"]):
        errors.append(f"{run_name}: unexpected Python {env.get('python')!r}")
    if env.get("torch") != EXPECTED_ENVIRONMENT["torch"]:
        errors.append(f"{run_name}: unexpected torch {env.get('torch')!r}")
    if str(env.get("cuda_version")) != EXPECTED_ENVIRONMENT["cuda_version"]:
        errors.append(f"{run_name}: unexpected CUDA {env.get('cuda_version')!r}")
    if env.get("numpy") != EXPECTED_ENVIRONMENT["numpy"]:
        errors.append(f"{run_name}: unexpected numpy {env.get('numpy')!r}")
    if not env.get("cuda_available"):
        errors.append(f"{run_name}: CUDA was not available")
    gpu = env.get("gpu") or {}
    if gpu.get("name") != EXPECTED_ENVIRONMENT["gpu_name"]:
        errors.append(f"{run_name}: unexpected GPU {gpu.get('name')!r}")
    if not _close(float(gpu.get("total_memory_mb", -1.0)), EXPECTED_ENVIRONMENT["gpu_total_memory_mb"], 1e-6):
        errors.append(f"{run_name}: unexpected GPU memory {gpu.get('total_memory_mb')!r}")

    # Fingerprints: dataset / tokenizer / difficulty / probes / model config.
    fps = metadata.get("fingerprints") or {}
    ds_fp = fps.get("dataset") or {}
    if ds_fp.get("revision") != EXPECTED_DATASET_REVISION:
        errors.append(f"{run_name}: dataset revision mismatch")
    packing = (ds_fp.get("packing") or {}).get("splits") or {}
    for split_name, expected_blocks, expected_hash in (
        ("train", EXPECTED_TRAIN_BLOCKS, EXPECTED_PACKED_BLOCKS_SHA256["train"]),
        ("validation", EXPECTED_VAL_BLOCKS, EXPECTED_PACKED_BLOCKS_SHA256["validation"]),
        ("test", EXPECTED_TEST_BLOCKS_PACKED, EXPECTED_PACKED_BLOCKS_SHA256["test"]),
    ):
        got = packing.get(split_name) or {}
        if int(got.get("num_blocks", -1)) != expected_blocks:
            errors.append(f"{run_name}: packing {split_name} num_blocks mismatch")
        if got.get("blocks_sha256") != expected_hash:
            errors.append(f"{run_name}: packing {split_name} blocks hash mismatch")
    tok_fp = fps.get("tokenizer") or {}
    if tok_fp.get("tokenizer_json_sha256") != EXPECTED_TOKENIZER_SHA256:
        errors.append(f"{run_name}: tokenizer.json hash mismatch")
    diff_fp = fps.get("difficulty") or {}
    for key, expected in EXPECTED_DIFFICULTY_FILE_SHA256.items():
        if diff_fp.get(key) != expected:
            errors.append(f"{run_name}: difficulty fingerprint {key} mismatch")
    if diff_fp.get("candidate_buckets_sha1") != EXPECTED_CANDIDATE_BUCKETS_SHA1:
        errors.append(f"{run_name}: candidate bucket fingerprint mismatch")
    if diff_fp.get("probe_sets_sha1") != EXPECTED_PROBE_SETS_SHA1:
        errors.append(f"{run_name}: probe set fingerprint mismatch")
    if int(diff_fp.get("probe_seed", -1)) != EXPECTED_PROBE_SEED:
        errors.append(f"{run_name}: probe seed mismatch")
    if int(diff_fp.get("probe_blocks_per_bucket", -1)) != EXPECTED_PROBE_BLOCKS_PER_BUCKET:
        errors.append(f"{run_name}: probe blocks per bucket mismatch")
    if int(diff_fp.get("num_blocks", -1)) != EXPECTED_TRAIN_BLOCKS:
        errors.append(f"{run_name}: difficulty num_blocks mismatch")
    if metadata.get("model_config_sha256") != EXPECTED_MODEL_CONFIG_SHA256:
        errors.append(f"{run_name}: model_config_sha256 mismatch")
    if model_info.get("param_count") != EXPECTED_PARAM_COUNT:
        errors.append(f"{run_name}: model param count mismatch")
    if summary.get("probe_sets_sha1") != EXPECTED_PROBE_SETS_SHA1:
        errors.append(f"{run_name}: summary probe fingerprint mismatch")
    if summary.get("probe_candidate_buckets_sha1") != EXPECTED_CANDIDATE_BUCKETS_SHA1:
        errors.append(f"{run_name}: summary candidate bucket fingerprint mismatch")

    # Budget/schedule/frozen config checks not already covered by validate_run.
    training_cfg = cfg.get("training") or {}
    if int(summary.get("step", -1)) != EXPECTED_STEPS:
        errors.append(f"{run_name}: summary step {summary.get('step')} != {EXPECTED_STEPS}")
    if int(summary.get("tokens_seen", -1)) != EXPECTED_TOKENS:
        errors.append(f"{run_name}: summary tokens_seen {summary.get('tokens_seen')} != {EXPECTED_TOKENS}")
    if int(summary.get("total_steps", -1)) != EXPECTED_STEPS:
        errors.append(f"{run_name}: total_steps mismatch")
    if int(summary.get("max_tokens", -1)) != EXPECTED_BUDGET_TOKENS:
        errors.append(f"{run_name}: max_tokens mismatch")
    if int(summary.get("budget_planned_tokens", -1)) != EXPECTED_PLANNED_TOKENS:
        errors.append(f"{run_name}: budget_planned_tokens mismatch")
    if int(summary.get("param_count", -1)) != EXPECTED_PARAM_COUNT:
        errors.append(f"{run_name}: summary param_count mismatch")
    if int(training_cfg.get("budget", {}).get("max_tokens", -1)) != EXPECTED_BUDGET_TOKENS:
        errors.append(f"{run_name}: config max_tokens mismatch")
    eval_cfg = training_cfg.get("evaluation") or {}
    if int(eval_cfg.get("interval_tokens", -1)) != 1_000_000:
        errors.append(f"{run_name}: config evaluation interval mismatch")
    if int(eval_cfg.get("max_validation_blocks", -1)) != EXPECTED_PERIODIC_BLOCKS:
        errors.append(f"{run_name}: config periodic validation blocks mismatch")
    if eval_cfg.get("final_max_validation_blocks") is not None:
        errors.append(f"{run_name}: final max validation blocks is not null")
    if eval_cfg.get("max_test_blocks") is not None:
        errors.append(f"{run_name}: max test blocks is not null")
    if eval_cfg.get("run_test_at_end") is not True:
        errors.append(f"{run_name}: run_test_at_end is not true")
    ck_cfg = training_cfg.get("checkpoint") or {}
    if int(ck_cfg.get("interval_tokens", -1)) != EXPECTED_CHECKPOINT_INTERVAL_TOKENS:
        errors.append(f"{run_name}: checkpoint interval mismatch")
    if int(ck_cfg.get("keep_last", -1)) != 3:
        errors.append(f"{run_name}: checkpoint keep_last mismatch")
    probe_cfg = cfg.get("probe") or training_cfg.get("probe") or {}
    if int(probe_cfg.get("seed", -1)) != EXPECTED_PROBE_SEED:
        errors.append(f"{run_name}: probe.seed mismatch")
    if int(probe_cfg.get("blocks_per_bucket", -1)) != EXPECTED_PROBE_BLOCKS_PER_BUCKET:
        errors.append(f"{run_name}: probe.blocks_per_bucket mismatch")

    # Sampler config is the only arm-specific setting; frozen exact values.
    sampler_cfg = cfg.get("sampler") or {}
    if sampler_cfg != EXPECTED_SAMPLER_CONFIG[arm]:
        errors.append(
            f"{run_name}: sampler config {sampler_cfg!r} != frozen {EXPECTED_SAMPLER_CONFIG[arm]!r}"
        )
    if metadata.get("sampler_config") != sampler_cfg or summary.get("sampler_config") != sampler_cfg:
        errors.append(f"{run_name}: sampler config mismatch across config/metadata/summary")
    if metadata.get("sampler_type") != EXPECTED_SAMPLER_TYPE[arm]:
        errors.append(f"{run_name}: metadata sampler_type mismatch")
    if summary.get("sampler_final_stats", {}).get("type") != EXPECTED_SAMPLER_TYPE[arm]:
        errors.append(f"{run_name}: summary sampler_final_stats type mismatch")
    # Mask sampler config to verify that all non-sampler config differs only by identity fields.
    shared_cfg = json.loads(json.dumps(cfg))
    for key in ("name", "description", "run_name", "sampler", "seed"):
        shared_cfg.pop(key, None)
    shared_cfg["training"].pop("seed", None)
    # ---------------------------------------------------------------- eval/log structure
    _check_periodic_evals(run_name, evals, errors)
    _check_final_evals(run_name, summary, evals, errors)
    _check_metrics(run_name, metrics, summary, errors)
    generation_count_expected = 2 * (EXPECTED_PERIODIC_EVALS + 1)
    if len(generations) != generation_count_expected:
        errors.append(f"{run_name}: generations count {len(generations)} != {generation_count_expected}")
    sampler_history = _build_sampler_history(run_name, sampler_stats, errors)
    if len(evals) != EXPECTED_PERIODIC_EVALS + 2:
        errors.append(f"{run_name}: eval record count {len(evals)} != {EXPECTED_PERIODIC_EVALS + 2}")
    checkpoint_info = _check_checkpoints(run_dir, run_name, errors)

    # Exposure final tracker invariants (validator recomputes from IDs; here we
    # check the bucket tracker vs generic trainer tracker cross-check).
    exp = (summary.get("sampler_final_stats") or {}).get("exposure") or {}
    generic_exp = summary.get("exposure_final") or {}
    if int(exp.get("total_draws", -1)) != EXPECTED_DRAWS:
        errors.append(f"{run_name}: bucket exposure total draws mismatch")
    if int(exp.get("eligible_blocks", -1)) != EXPECTED_ELIGIBLE_BLOCKS:
        errors.append(f"{run_name}: bucket exposure eligible_blocks mismatch")
    if int(exp.get("num_examples_total", -1)) != EXPECTED_TRAIN_BLOCKS:
        errors.append(f"{run_name}: bucket exposure num_examples_total mismatch")
    if int(exp.get("unique_blocks_sampled", -1)) != int(generic_exp.get("unique_examples_seen", -2)):
        errors.append(f"{run_name}: bucket-vs-generic exposure unique count differs")
    if int(exp.get("total_draws", -1)) != int(generic_exp.get("total_draws", -2)):
        errors.append(f"{run_name}: bucket-vs-generic exposure total draws differs")
    for b in BUCKET_NAMES:
        if b not in (exp.get("draws_per_bucket") or {}):
            errors.append(f"{run_name}: bucket exposure missing {b}")

    # Initial-weight reconstruction (per seed) only if the static checks pass.
    init_hash: Optional[str] = None
    if check_initial_weights:
        try:
            init_hash = initial_state_sha256(seed, model_info["config"])
        except Exception as exc:
            errors.append(f"{run_name}: initial-weight reconstruction failed: {type(exc).__name__}: {exc}")

    # Non-fatal diagnostic harmonization for _check_generations (steps/prompts).
    gen_errors: List[str] = []
    _check_generations(run_name, generations, gen_errors)
    errors.extend(gen_errors)

    provenance = {
        "run_name": run_name,
        "arm": arm,
        "seed": int(seed),
        "run_dir": str(run_dir),
        "git_commit": git.get("commit"),
        "git_dirty": git.get("dirty"),
        "summary_git_commit": sgit.get("commit"),
        "summary_git_dirty": sgit.get("dirty"),
        "config_sha256": metadata.get("config_sha256"),
        "model_config_sha256": metadata.get("model_config_sha256"),
        "sampled_ids_sha256": summary.get("sampled_ids_sha256"),
        "run_metadata_sha256": summary.get("run_metadata_sha256"),
        "probe_sets_sha1": summary.get("probe_sets_sha1"),
        "probe_candidate_buckets_sha1": summary.get("probe_candidate_buckets_sha1"),
        "probe_seed": summary.get("probe_seed"),
        "probe_blocks_per_bucket": summary.get("probe_blocks_per_bucket"),
        "probe_blocks_selected_per_bucket": summary.get("probe_blocks_selected_per_bucket"),
        "param_count": summary.get("param_count"),
        "model_init_seed": summary.get("model_init_seed"),
        "reconstructed_initial_state_sha256": init_hash,
        "environment": env,
        "fingerprints": fps,
        "model_config": model_info.get("config"),
        "checkpoints": checkpoint_info,
        "validation_report": validation,
    }

    if errors:
        return None, errors, validation

    record = {
        "run_name": run_name,
        "arm": arm,
        "seed": int(seed),
        "run_dir": str(run_dir),
        "summary": summary,
        "metadata": metadata,
        "config": cfg,
        "shared_config": shared_cfg,
        "environment": data["environment"],
        "model_info": model_info,
        "evals": evals,
        "metrics": metrics,
        "sampler_stats": sampler_stats,
        "sampler_history": sampler_history,
        "generations": generations,
        "provenance": provenance,
    }
    return record, [], validation


def _check_cross_run_invariants(
    runs: Sequence[Mapping[str, Any]], errors: List[str]
) -> Dict[str, Any]:
    """Checks that must hold across the full 12-run matrix."""
    if len(runs) != len(ARMS) * len(SEEDS):
        errors.append(f"validated run count {len(runs)} != 12")
    by_key = {(r["arm"], int(r["seed"])): r for r in runs}

    # Shared non-sampler configuration within each seed group.
    for seed in SEEDS:
        group = [by_key[(a, seed)] for a in ARMS if (a, seed) in by_key]
        if len(group) == len(ARMS):
            base = group[0]["shared_config"]
            for r in group[1:]:
                if r["shared_config"] != base:
                    errors.append(f"seed {seed}: non-sampler config differs between {group[0]['arm']} and {r['arm']}")
            model_cfgs = [json.dumps(r["model_info"]["config"], sort_keys=True) for r in group]
            if len(set(model_cfgs)) != 1:
                errors.append(f"seed {seed}: model config differs across arms")
            init_hashes = {r["provenance"]["reconstructed_initial_state_sha256"] for r in group}
            if len(init_hashes) != 1 or None in init_hashes:
                errors.append(f"seed {seed}: reconstructed initial weights differ across arms: {init_hashes}")

    # Initial hashes distinct across seeds (deterministic seeding).
    per_seed_hash: Dict[str, str] = {}
    for seed in SEEDS:
        group = [by_key[(a, seed)] for a in ARMS if (a, seed) in by_key]
        if group:
            per_seed_hash[str(seed)] = str(group[0]["provenance"]["reconstructed_initial_state_sha256"])
    if len(set(per_seed_hash.values())) != len(SEEDS):
        errors.append(f"initial-state hashes are not distinct across seeds: {per_seed_hash}")

    # Frozen dataset/tokenizer/difficulty fingerprints identical across all runs.
    for key_path, label in (
        (("dataset", "revision"), "dataset revision"),
        (("dataset", "packing"), "packing hashes"),
        (("tokenizer",), "tokenizer hashes"),
        (("difficulty",), "difficulty hashes"),
    ):
        values = set()
        for r in runs:
            cur: Any = r["metadata"]["fingerprints"]
            for k in key_path:
                cur = cur.get(k) if isinstance(cur, Mapping) else None
            values.add(json.dumps(cur, sort_keys=True))
        if len(values) != 1:
            errors.append(f"{label} differs across runs")
    # Identical environment versions/hardware across all runs.
    env_fields = ("python", "platform", "torch", "cuda_version", "numpy", "gpu")
    for field in env_fields:
        vals = {json.dumps(r["environment"].get(field), sort_keys=True, default=str) for r in runs}
        if len(vals) != 1:
            # Python build string should be identical; record mismatch if not.
            errors.append(f"environment field {field!r} differs across runs: {vals}")
    # Same git commit/dirty across runs.
    commits = {(r["metadata"]["git"]["commit"], r["metadata"]["git"]["dirty"]) for r in runs}
    if commits != {(EXPECTED_COMMIT, False)}:
        errors.append(f"run provenance set differs: {commits}")

    init_groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in runs:
        init_groups.setdefault(str(r["seed"]), []).append({
            "arm": r["arm"],
            "initial_state_sha256": r["provenance"]["reconstructed_initial_state_sha256"],
        })
    return {
        "all_arms_share_initial_weights_per_seed": all(
            len({x["initial_state_sha256"] for x in group}) == 1 for group in init_groups.values()
        ),
        "initial_state_sha256_by_seed": per_seed_hash,
        "initial_state_groups": init_groups,
        "shared_commit": EXPECTED_COMMIT,
        "shared_dirty": False,
        "note": (
            "Initial weights were reconstructed on CPU with GPT(shared model config) and "
            "init_weights(torch.Generator('cpu').manual_seed(seed)); sorted state_dict "
            "name/shape/dtype/bytes were SHA-256 hashed for each seed. All four arms in "
            "every seed group match exactly; seed groups differ."
        ),
    }


def build_validated_dataset(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    matrix_report_path: Path = DEFAULT_MATRIX_REPORT,
    *,
    output_path: Optional[Path] = None,
    run_auditor: Optional[Any] = None,
    check_initial_weights: bool = True,
    strict: bool = True,
) -> Dict[str, Any]:
    """Validate and load the complete frozen main matrix.

    Raises :class:`AnalysisDataError` if any expected run is missing, invalid,
    incomplete, or fails the cross-run checks (unless ``strict=False``, in
    which case invalid runs are listed under ``excluded_runs`` and only valid
    runs are returned).
    """
    results_dir = Path(results_dir)
    matrix_report_path = Path(matrix_report_path)
    matrix = load_matrix_report(matrix_report_path)
    summary = matrix.get("summary") or {}
    errors: List[str] = []

    # ------------------------------------------------------------ matrix report checks
    if summary.get("total_jobs") != 12:
        errors.append(f"matrix report total_jobs {summary.get('total_jobs')} != 12")
    if summary.get("finished_jobs") != 12:
        errors.append(f"matrix report finished_jobs {summary.get('finished_jobs')} != 12")
    if summary.get("complete_valid") != 12:
        errors.append(f"matrix report complete_valid {summary.get('complete_valid')} != 12")
    if summary.get("failed_or_incomplete") != 0:
        errors.append(
            f"matrix report failed_or_incomplete {summary.get('failed_or_incomplete')} != 0"
        )
    if summary.get("pending_jobs") != 0:
        errors.append(f"matrix report pending_jobs {summary.get('pending_jobs')} != 0")
    if summary.get("all_valid") is not True:
        errors.append("matrix report summary.all_valid is not true")

    jobs = matrix.get("results") or []
    jobs_by_name: Dict[str, Mapping[str, Any]] = {}
    excluded: List[Dict[str, Any]] = []
    for job in jobs:
        name = str(job.get("run_name", ""))
        if name in jobs_by_name:
            errors.append(f"duplicate matrix job for {name}")
        jobs_by_name[name] = job
        status = job.get("status")
        if status not in VALID_STATUSES:
            excluded.append({
                "run_name": name,
                "arm": job.get("arm"),
                "seed": job.get("seed"),
                "reason": f"matrix job status is {status!r}, not completed/validated",
            })
            errors.append(f"{name}: matrix job status {status!r}")
        elif (job.get("validation") or {}).get("valid") is not True:
            excluded.append({
                "run_name": name,
                "arm": job.get("arm"),
                "seed": job.get("seed"),
                "reason": "matrix report validation.valid is not true",
            })
            errors.append(f"{name}: matrix report validation is not valid")

    expected_names = set(expected_run_names())
    for name in sorted(expected_names - set(jobs_by_name)):
        errors.append(f"matrix report missing expected job {name}")
    extra_jobs = sorted(set(jobs_by_name) - expected_names)
    if extra_jobs:
        errors.append(f"matrix report contains unexpected jobs: {extra_jobs}")

    # ------------------------------------------------------------ per-run validation
    runs: List[Dict[str, Any]] = []
    validations: Dict[str, Any] = {}
    for seed in SEEDS:
        for arm in ARMS:
            name = run_name_for(arm, seed)
            run_dir = results_dir / name
            job = jobs_by_name.get(name) or {}
            if not run_dir.is_dir():
                errors.append(f"{name}: run directory missing at {run_dir}")
                validations[name] = {"valid": False, "error": "run directory missing"}
                excluded.append({"run_name": name, "arm": arm, "seed": seed, "reason": "run directory missing"})
                continue
            record, run_errors, validation = validate_one_run(
                run_dir,
                arm,
                seed,
                run_auditor=run_auditor,
                check_initial_weights=check_initial_weights,
            )
            validations[name] = validation
            if job.get("run_dir") and Path(job["run_dir"]).resolve() != run_dir.resolve():
                errors.append(f"{name}: matrix report run_dir differs from expected results dir")
            if record is None:
                errors.extend(run_errors)
                excluded.append({
                    "run_name": name,
                    "arm": arm,
                    "seed": seed,
                    "reason": "; ".join(run_errors) or "run failed validation",
                })
                continue
            if job.get("arm") != arm:
                errors.append(f"{name}: matrix report arm mismatch")
            if job.get("seed") is not None and int(job["seed"]) != seed:
                errors.append(f"{name}: matrix report seed mismatch")
            runs.append(record)

    # Unexpected directories in results/ (never silently ignored).
    unexpected_dirs: List[Dict[str, Any]] = []
    if results_dir.is_dir():
        for p in list_main_run_directories(results_dir):
            if p.name not in expected_names:
                unexpected_dirs.append({
                    "directory": p.name,
                    "reason": "main_-prefixed directory not in frozen expected run set",
                })

    if len(runs) == len(expected_names):
        cross = _check_cross_run_invariants(runs, errors)
    else:
        cross = {}

    # Matrix/run validation consistency for final losses etc.
    for r in runs:
        job = jobs_by_name.get(r["run_name"]) or {}
        val = job.get("validation") or {}
        s = r["summary"]
        for key in ("final_validation_loss", "final_test_loss", "wall_time_seconds", "step", "tokens_seen"):
            if key in val and not _close(float(val[key]), float(s[key]), 1e-9):
                errors.append(f"{r['run_name']}: matrix validation {key} differs from summary")

    if excluded:
        errors.append(f"excluded/invalid runs: {[e['run_name'] for e in excluded]}")
    if unexpected_dirs:
        errors.append(f"unexpected main_ directories: {[u['directory'] for u in unexpected_dirs]}")

    dataset = {
        "schema_version": 1,
        "description": (
            "Validated dataset for the frozen curriculum-lm-lab confirmatory main matrix "
            "(protocol v1.0 + pre-main addendum). Contains only runs that passed independent "
            "validate_run plus cross-run provenance/config/initial-weight checks."
        ),
        "protocol_path": "docs/experiment_protocol.md",
        "addendum_path": ADDENDUM_PATH,
        "matrix_report_path": str(matrix_report_path),
        "results_dir": str(results_dir),
        "matrix_summary": summary,
        "expected_commit": EXPECTED_COMMIT,
        "arms": list(ARMS),
        "seeds": list(SEEDS),
        "status_counts": dict(Counter(
            str((jobs_by_name.get(run_name_for(a, s)) or {}).get("status")) for a in ARMS for s in SEEDS
        )),
        "provenance": {
            "all_runs_same_clean_commit": bool(runs) and not any(
                r["metadata"]["git"].get("commit") != EXPECTED_COMMIT
                or r["metadata"]["git"].get("dirty") is not False
                for r in runs
            ),
            "git_commits": sorted({r["metadata"]["git"].get("commit") for r in runs}),
            "git_dirty_values": sorted({r["metadata"]["git"].get("dirty") for r in runs}),
            "per_run": [
                {
                    k: r["provenance"][k]
                    for k in (
                        "run_name", "arm", "seed", "git_commit", "git_dirty",
                        "config_sha256", "model_config_sha256", "sampled_ids_sha256",
                        "run_metadata_sha256", "probe_sets_sha1",
                        "probe_candidate_buckets_sha1", "probe_seed",
                        "probe_blocks_per_bucket", "param_count", "model_init_seed",
                        "reconstructed_initial_state_sha256",
                    )
                }
                for r in runs
            ],
            "validation_reports": validations,
            "initialization": cross,
            "checkpoints": {
                r["run_name"]: r["provenance"]["checkpoints"] for r in runs
            },
        },
        "integrity": {
            "matrix_report_summary": summary,
            "expected_runs": sorted(expected_names),
            "validated_run_names": sorted(r["run_name"] for r in runs),
            "excluded_runs": excluded,
            "unexpected_main_directories": unexpected_dirs,
            "errors": errors,
            "all_checks_passed": len(errors) == 0 and len(runs) == len(expected_names),
        },
        "runs": runs,
    }
    if output_path is not None and (not strict or dataset["integrity"]["all_checks_passed"]):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(dataset, indent=2) + "\n", encoding="utf-8")

    if strict and not dataset["integrity"]["all_checks_passed"]:
        detail = "\n - ".join(errors[:60])
        more = "" if len(errors) <= 60 else f"\n ... and {len(errors) - 60} more errors"
        raise AnalysisDataError(f"Main matrix validation failed ({len(errors)} errors):\n - {detail}{more}")
    if strict and len(runs) != len(expected_names):
        raise AnalysisDataError("Main matrix dataset is incomplete")
    return dataset


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate main-matrix runs and write analysis dataset")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--matrix-report", default=str(DEFAULT_MATRIX_REPORT))
    parser.add_argument("--out", default=str(DEFAULT_DATASET_OUT))
    parser.add_argument("--no-initial-weights", action="store_true",
                        help="skip CPU reconstruction/hash of initial model weights")
    args = parser.parse_args(argv)
    try:
        dataset = build_validated_dataset(
            Path(args.results_dir),
            Path(args.matrix_report),
            output_path=Path(args.out),
            check_initial_weights=not args.no_initial_weights,
        )
    except AnalysisDataError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({
        "valid": True,
        "runs": len(dataset["runs"]),
        "out": args.out,
        "commit": dataset["provenance"]["git_commits"],
        "initial_states": dataset["provenance"]["initialization"].get("initial_state_sha256_by_seed"),
        "status_counts": dataset["status_counts"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
