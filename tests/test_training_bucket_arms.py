"""Trainer integration tests for the four M4 sampler arms.

They exercise the shared training loop end to end on a tiny CPU model with a
synthetic frozen difficulty map: probe exclusion, sampled-ID logging, exposure
audit and exact checkpoint/resume for stateful and static arms.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from curriculum_lab.evaluation.run_audit import RunValidationError, validate_run
from curriculum_lab.samplers.probes import (
    bucket_map_fingerprint,
    probe_set_fingerprint,
    select_probe_sets,
)
from curriculum_lab.training.checkpoint import load_checkpoint
from curriculum_lab.training.train import Trainer

from test_training import _prepare_data_dir, tiny_run_cfg

CONTEXT = 8
TOKENS_PER_STEP = 4 * 2 * CONTEXT  # 64
NUM_TRAIN_BLOCKS = 64
N_BUCKETS = 4
BUCKETS_PER = NUM_TRAIN_BLOCKS // N_BUCKETS
PROBES_PER = 4


def _difficulty_fixture(tmp_path: Path):
    buckets = {
        f"bucket_{i:02d}": np.arange(i * BUCKETS_PER, (i + 1) * BUCKETS_PER, dtype=np.int64)
        for i in range(N_BUCKETS)
    }
    probes = select_probe_sets(buckets, PROBES_PER, 9001, NUM_TRAIN_BLOCKS)
    candidate_sha1 = bucket_map_fingerprint(buckets, NUM_TRAIN_BLOCKS)
    probe_sha1 = probe_set_fingerprint(probes)
    d = tmp_path / "difficulty"
    d.mkdir(parents=True, exist_ok=True)
    buckets_path = d / "buckets.npz"
    probes_path = d / "probes.npz"
    np.savez_compressed(buckets_path, **{k: v.astype(np.int32) for k, v in buckets.items()})
    np.savez_compressed(probes_path, **{k: v.astype(np.int32) for k, v in probes.items()})
    difficulty_cfg = {
        "buckets_path": str(buckets_path),
        "probes_path": str(probes_path),
        "candidate_buckets_sha1": candidate_sha1,
        "probe_sets_sha1": probe_sha1,
    }
    return buckets, probes, difficulty_cfg, candidate_sha1, probe_sha1


def _arm_cfg(tmp_path: Path, arm: str, max_tokens: int = TOKENS_PER_STEP * 6):
    buckets, probes, difficulty_cfg, candidate_sha1, probe_sha1 = _difficulty_fixture(tmp_path)
    cfg = tiny_run_cfg(tmp_path, max_tokens=max_tokens)
    cfg["name"] = arm
    cfg["run_name"] = f"{arm}_tiny"
    base = {"probability_floor": 0.02, "probability_cap": 0.5}
    if arm == "random":
        sampler = {"type": "random"}
    elif arm == "easy_to_hard":
        sampler = {"type": "easy_to_hard", "kappa": 2.0, "schedule": "linear", **base}
    elif arm == "hard_to_easy":
        sampler = {"type": "hard_to_easy", "kappa": 2.0, "schedule": "linear", **base}
    elif arm == "adaptive":
        sampler = {
            "type": "adaptive",
            "progress_smoothing_beta": 0.5,
            "uniform_mix_alpha": 0.2,
            **base,
        }
    else:
        raise AssertionError(arm)
    cfg["sampler"] = sampler
    cfg["training"]["probe"] = {"seed": 9001, "blocks_per_bucket": PROBES_PER}
    cfg["training"]["difficulty"] = difficulty_cfg
    cfg["training"]["evaluation"]["min_probe_blocks_per_bucket"] = PROBES_PER
    cfg["training"]["evaluation"]["interval_tokens"] = 128
    cfg["training"]["checkpoint"]["interval_tokens"] = 128
    return cfg, buckets, probes, candidate_sha1, probe_sha1


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sampled_ids(run_dir: Path):
    steps = []
    ids = []
    for rec in _read_jsonl(run_dir / "sampled_ids.jsonl"):
        steps.append(rec["step"])
        ids.append(np.asarray(rec["ids"], dtype=np.int64))
    return steps, np.concatenate(ids)


@pytest.mark.parametrize("arm", ["random", "easy_to_hard", "hard_to_easy", "adaptive"])
def test_trainer_runs_all_four_arms_with_shared_loop(tmp_path, arm):
    _prepare_data_dir(tmp_path)
    cfg, buckets, probes, candidate_sha1, probe_sha1 = _arm_cfg(tmp_path, arm)
    run_dir = tmp_path / f"run_{arm}"
    summary = Trainer(cfg, run_dir).train()

    assert summary["status"] == "completed"
    assert summary["step"] == 6 and summary["tokens_seen"] == TOKENS_PER_STEP * 6
    assert summary["arm"] == arm
    for name in ("run_metadata.json", "sampled_ids.jsonl", "checkpoint", "summary.json"):
        if name == "checkpoint":
            assert (run_dir / "checkpoints" / "final.pt").exists()
        else:
            assert (run_dir / name).exists(), name

    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["arm"] == arm and metadata["seed"] == 7
    assert metadata["fingerprints"]["difficulty"]["candidate_buckets_sha1"] == candidate_sha1
    assert metadata["fingerprints"]["difficulty"]["probe_sets_sha1"] == probe_sha1
    assert metadata["git"] is not None
    assert "environment" in metadata and "full_config" in metadata

    steps, ids = _sampled_ids(run_dir)
    assert steps == [1, 2, 3, 4, 5, 6]
    assert len(ids) == 6 * 8 == 48
    probe_ids = set(np.concatenate(list(probes.values())).tolist())
    assert not (set(ids.tolist()) & probe_ids)
    assert ids.min() >= 0 and ids.max() < NUM_TRAIN_BLOCKS

    stats = summary["sampler_final_stats"]
    exposure = stats["exposure"]
    assert exposure["eligible_blocks"] == NUM_TRAIN_BLOCKS - N_BUCKETS * PROBES_PER
    assert exposure["total_block_draws"] == 48
    assert exposure["unique_blocks_sampled"] == len(np.unique(ids))
    assert exposure["repeat_draws"] == 48 - len(np.unique(ids))
    actual = {}
    for i in range(N_BUCKETS):
        name = f"bucket_{i:02d}"
        mask = (ids >= i * BUCKETS_PER) & (ids < (i + 1) * BUCKETS_PER)
        actual[name] = int(mask.sum())
    assert exposure["draws_per_bucket"] == actual
    for i in range(N_BUCKETS):
        name = f"bucket_{i:02d}"
        assert exposure["actual_bucket_distribution"][name] == pytest.approx(actual[name] / 48.0)
        assert sum(exposure["intended_bucket_distribution"].values()) == pytest.approx(1.0)
    assert len(exposure["actual_bucket_distribution"]) == N_BUCKETS

    # Every periodic eval logs fixed probe sets (multi-set for every arm).
    sampler_stats = _read_jsonl(run_dir / "sampler_stats.jsonl")
    assert len(sampler_stats) == 3
    for rec in sampler_stats:
        assert set(rec["probe_losses"]) == set(buckets)
        assert all(v["blocks_evaluated"] == PROBES_PER for v in rec["probe_losses"].values())
        assert rec["probe_sets_sha1"] == probe_sha1
        assert rec["probe_candidate_buckets_sha1"] == candidate_sha1
    if arm == "adaptive":
        assert stats["eval_count"] == 3 and stats["update_events"] == 2
        assert sampler_stats[0]["sampler"]["last_update"]["kind"] == "baseline"
        assert sampler_stats[1]["sampler"]["last_update"]["kind"] == "update"
        probs = np.array(list(stats["current_distribution"].values()))
        assert probs.min() >= 0.02 - 1e-12 and probs.max() <= 0.5 + 1e-12
        assert probs.sum() == pytest.approx(1.0)

    ckpt = load_checkpoint(run_dir / "checkpoints" / "final.pt")
    assert ckpt["sampler"]["type"] == arm
    assert ckpt["probe_sets_sha1"] == probe_sha1
    assert ckpt["probe_candidate_buckets_sha1"] == candidate_sha1
    assert ckpt["config_sha256"] == metadata["config_sha256"]

    report = validate_run(run_dir)
    assert report["valid"] is True
    assert report["sampler_type"] == arm and report["tokens_seen"] == TOKENS_PER_STEP * 6
    assert report["exposure"]["total_block_draws"] == 48
    assert report["exposure"]["draws_per_bucket"] == actual
    assert report["probe"]["candidate_buckets_sha1"] == candidate_sha1
    assert report["probe"]["probe_sets_sha1"] == probe_sha1


def test_validator_rejects_probe_use_and_tampered_summary(tmp_path):
    _prepare_data_dir(tmp_path)
    cfg, buckets, probes, _, _ = _arm_cfg(tmp_path, "random")
    run_dir = tmp_path / "run_tamper"
    Trainer(cfg, run_dir).train()
    assert validate_run(run_dir)["valid"] is True

    # Tampering the reported exposure or using a probe block in sampled_ids
    # must fail validation.
    summary_path = run_dir / "summary.json"
    original = summary_path.read_text(encoding="utf-8")
    tampered = json.loads(original)
    tampered["sampler_final_stats"]["exposure"]["unique_blocks_sampled"] += 1
    summary_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RunValidationError):
        validate_run(run_dir)
    summary_path.write_text(original, encoding="utf-8")
    assert validate_run(run_dir)["valid"] is True

    sampled_path = run_dir / "sampled_ids.jsonl"
    lines = sampled_path.read_text(encoding="utf-8").splitlines()
    rec0 = json.loads(lines[0])
    probe_id = int(next(iter(probes.values()))[0])
    rec0["ids"][0] = probe_id
    lines[0] = json.dumps(rec0)
    sampled_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Update the self-reported hash so validation reaches the probe check.
    import hashlib
    digest = hashlib.sha256(sampled_path.read_bytes()).hexdigest()
    tampered = json.loads(original)
    tampered["sampled_ids_sha256"] = digest
    summary_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RunValidationError, match="probe block"):
        validate_run(run_dir)


def test_validator_replays_adaptive_formula_and_rejects_tampering(tmp_path):
    _prepare_data_dir(tmp_path)
    cfg, buckets, probes, _, _ = _arm_cfg(tmp_path, "adaptive")
    run_dir = tmp_path / "run_adaptive_audit"
    Trainer(cfg, run_dir).train()
    assert validate_run(run_dir)["valid"] is True

    stats_path = run_dir / "sampler_stats.jsonl"
    lines = stats_path.read_text(encoding="utf-8").splitlines()
    second = json.loads(lines[1])
    assert second["sampler"]["last_update"]["kind"] == "update"
    second["sampler"]["last_update"]["raw_progress"]["bucket_00"] += 0.25
    lines[1] = json.dumps(second)
    stats_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(RunValidationError, match="adaptive raw_progress"):
        validate_run(run_dir)


def test_validator_checks_dataset_and_tokenizer_hashes_in_metadata(tmp_path):
    """Metadata provenance hashes must agree with manifests and saved tokenizer files."""
    import hashlib

    _prepare_data_dir(tmp_path)
    cfg, buckets, probes, _, _ = _arm_cfg(tmp_path, "random")

    # Minimal saved tokenizer files, manifests and packing manifest that the
    # metadata writer will stamp into run_metadata.json.
    tok_dir = tmp_path / "artifacts" / "tokenizers" / cfg["data"]["tokenizer"]["name"]
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok_json = tok_dir / "tokenizer.json"
    tok_cfg = tok_dir / "tokenizer_config.json"
    tok_json.write_text('{"tok": 1}', encoding="utf-8")
    tok_cfg.write_text('{"vocab_size": 64, "eos_id": 0}', encoding="utf-8")
    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    tok_sha = hashlib.sha256(tok_json.read_bytes()).hexdigest()
    (manifests / "tokenizer_manifest.json").write_text(
        json.dumps({"name": cfg["data"]["tokenizer"]["name"], "vocab_size": 64,
                    "tokenizer_sha256": tok_sha, "trained_on_split": "train"}),
        encoding="utf-8",
    )
    packing = {"splits": {
        "train": {"num_blocks": 64, "blocks_sha256": "a" * 64},
        "validation": {"num_blocks": 8, "blocks_sha256": "b" * 64},
        "test": {"num_blocks": 0, "blocks_sha256": "c" * 64},
    }}
    (manifests / "packing_manifest.json").write_text(json.dumps(packing), encoding="utf-8")

    run_dir = tmp_path / "run_meta"
    Trainer(cfg, run_dir).train()
    assert validate_run(run_dir)["valid"] is True

    metadata_path = run_dir / "run_metadata.json"
    summary_path = run_dir / "summary.json"
    original_meta = metadata_path.read_text(encoding="utf-8")
    original_summary = summary_path.read_text(encoding="utf-8")

    def _tamper_metadata(mutate):
        meta = json.loads(original_meta)
        mutate(meta)
        metadata_path.write_text(json.dumps(meta), encoding="utf-8")
        summary = json.loads(original_summary)
        summary["run_metadata_sha256"] = hashlib.sha256(metadata_path.read_bytes()).hexdigest()
        summary_path.write_text(json.dumps(summary), encoding="utf-8")

    # Tokenizer hash in metadata disagrees with tokenizer_manifest/actual file.
    _tamper_metadata(
        lambda m: m["fingerprints"]["tokenizer"].__setitem__("tokenizer_json_sha256", "0" * 64)
    )
    with pytest.raises(RunValidationError, match="tokenizer"):
        validate_run(run_dir)

    # Packing fingerprint for a split disagrees with packing_manifest.json.
    _tamper_metadata(
        lambda m: m["fingerprints"]["dataset"]["packing"]["splits"]["train"].__setitem__(
            "blocks_sha256", "d" * 64
        )
    )
    with pytest.raises(RunValidationError, match="packing fingerprint"):
        validate_run(run_dir)

    # Invalid tokenizer hash format is rejected too.
    _tamper_metadata(
        lambda m: m["fingerprints"]["tokenizer"].__setitem__("tokenizer_config_sha256", "not-a-hash")
    )
    with pytest.raises(RunValidationError, match="tokenizer"):
        validate_run(run_dir)

    # Restoring the original metadata and summary restores validity.
    metadata_path.write_text(original_meta, encoding="utf-8")
    summary_path.write_text(original_summary, encoding="utf-8")
    assert validate_run(run_dir)["valid"] is True


@pytest.mark.parametrize("arm", ["easy_to_hard", "adaptive"])
def test_bucket_arm_resume_matches_uninterrupted(tmp_path, arm):
    _prepare_data_dir(tmp_path)
    cfg, buckets, probes, _, _ = _arm_cfg(tmp_path, arm)

    run_full = tmp_path / f"full_{arm}"
    Trainer(cfg, run_full).train()

    run_split = tmp_path / f"split_{arm}"
    trainer = Trainer(cfg, run_split)
    result = trainer.train(stop_after_steps=3)
    assert result["status"] == "interrupted" and result["step"] == 3
    ckpt_mid = run_split / "checkpoints" / "step_0000003.pt"
    assert ckpt_mid.exists()
    assert not (run_split / "summary.json").exists()

    # Simulate a crash that logged records past the checkpoint; resume must
    # discard them rather than duplicate steps.
    for name in ("metrics.jsonl", "sampled_ids.jsonl"):
        with open(run_split / name, "a", encoding="utf-8") as f:
            f.write(json.dumps({"step": 99, "tokens_seen": 99999, "ids": [0, 1]}) + "\n")
    summary = Trainer(cfg, run_split, resume_path=ckpt_mid).train()
    assert summary["status"] == "completed" and summary["step"] == 6

    ckpt_a = load_checkpoint(run_full / "checkpoints" / "final.pt")
    ckpt_b = load_checkpoint(run_split / "checkpoints" / "final.pt")
    for (name, pa), (_, pb) in zip(ckpt_a["model"].items(), ckpt_b["model"].items()):
        assert torch.equal(pa, pb), name
    assert torch.equal(
        ckpt_a["optimizer"]["state"][0]["exp_avg"],
        ckpt_b["optimizer"]["state"][0]["exp_avg"],
    )
    steps_a, ids_a = _sampled_ids(run_full)
    steps_b, ids_b = _sampled_ids(run_split)
    assert steps_a == steps_b == [1, 2, 3, 4, 5, 6]
    assert np.array_equal(ids_a, ids_b)
    metrics_a = _read_jsonl(run_full / "metrics.jsonl")
    metrics_b = _read_jsonl(run_split / "metrics.jsonl")
    assert [m["step"] for m in metrics_a] == [m["step"] for m in metrics_b] == [1, 2, 3, 4, 5, 6]
    evals_a = [e for e in _read_jsonl(run_full / "evals.jsonl") if e["split"] == "validation"]
    evals_b = [e for e in _read_jsonl(run_split / "evals.jsonl") if e["split"] == "validation"]
    assert [e["step"] for e in evals_a] == [e["step"] for e in evals_b] == [2, 4, 6]
    for ea, eb in zip(evals_a, evals_b):
        assert abs(ea["loss"] - eb["loss"]) < 1e-6
    if arm == "adaptive":
        sa = json.loads((run_full / "summary.json").read_text(encoding="utf-8"))["sampler_final_stats"]
        sb = json.loads((run_split / "summary.json").read_text(encoding="utf-8"))["sampler_final_stats"]
        assert sa["update_events"] == sb["update_events"] == 2
        assert sa["current_distribution"] == pytest.approx(sb["current_distribution"])
        assert sa["smoothed_progress"] == pytest.approx(sb["smoothed_progress"])
        assert sa["exposure"]["draws_per_bucket"] == sb["exposure"]["draws_per_bucket"]
        assert sa["exposure"]["intended_bucket_distribution"] == pytest.approx(
            sb["exposure"]["intended_bucket_distribution"]
        )
