"""Tests for run_experiment/run_matrix orchestration without GPU training."""
from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import yaml

from curriculum_lab.training.train import Trainer

from test_training import _prepare_data_dir
from test_training_bucket_arms import _arm_cfg

from scripts import run_matrix  # noqa: E402


def _write_arm_config(cfg, path: Path) -> Path:
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def _job(tmp_path: Path, cfg, run_name: str):
    config_path = _write_arm_config(cfg, tmp_path / f"{run_name}.yaml")
    expected = json.loads(json.dumps(cfg))
    return {
        "run_name": run_name,
        "arm": cfg["name"],
        "seed": int(cfg["training"]["seed"]),
        "config_path": str(config_path),
        "overrides": {"seed": int(cfg["training"]["seed"])},
        "expected_config": expected,
    }


def test_matrix_build_jobs_formats_names_and_overrides():
    args = types.SimpleNamespace(
        configs_dir=str(Path(__file__).resolve().parents[1] / "configs"),
        arms="A,B,C,D",
        seeds="101,202",
        phase="main",
        prefix="main",
        run_name_template=None,
        max_tokens=25000000,
        micro_batch_size=None,
        grad_accum=None,
        eval_interval_tokens=1000000,
        max_val_blocks=1024,
        max_test_blocks=None,
        final_max_val_blocks=None,
        checkpoint_interval_tokens=5000000,
        lr=None,
        precision=None,
        device=None,
    )
    jobs = run_matrix.build_jobs(args)
    assert [j["run_name"] for j in jobs[:4]] == [
        "main_A_seed101_25M", "main_B_seed101_25M",
        "main_C_seed101_25M", "main_D_seed101_25M",
    ]
    assert len(jobs) == 8
    d = jobs[3]["expected_config"]
    assert d["sampler"]["type"] == "adaptive"
    assert d["training"]["budget"]["max_tokens"] == 25000000
    assert d["training"]["evaluation"]["interval_tokens"] == 1000000
    assert d["training"]["seed"] == 101 and d["seed"] == 101


def _args():
    return types.SimpleNamespace(no_resume_incomplete=False)


def test_matrix_process_job_runs_validates_skips_and_resumes(tmp_path):
    _prepare_data_dir(tmp_path)
    cfg, buckets, probes, _, _ = _arm_cfg(tmp_path, "random")
    cfg["run_name"] = "matrix_random"
    job = _job(tmp_path, cfg, "matrix_random")
    results_dir = tmp_path / "results"

    first = run_matrix.process_job(job, results_dir, _args())
    assert first["status"] == "completed_validated"
    assert first["validation"]["valid"] is True
    run_dir = results_dir / "matrix_random"
    summary_before = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    mtime = (run_dir / "checkpoints" / "final.pt").stat().st_mtime_ns

    # Second invocation skips the already validated completed run.
    second = run_matrix.process_job(job, results_dir, _args())
    assert second["status"] == "completed_validated" and second["skipped"] is True
    assert (run_dir / "checkpoints" / "final.pt").stat().st_mtime_ns == mtime
    assert json.loads((run_dir / "summary.json").read_text(encoding="utf-8")) == summary_before

    # Completed but tampered/invalid runs are never overwritten or counted complete.
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    summary["sampler_final_stats"]["exposure"]["unique_blocks_sampled"] += 1
    tampered = json.dumps(summary)
    (run_dir / "summary.json").write_text(tampered, encoding="utf-8")
    invalid = run_matrix.process_job(job, results_dir, _args())
    assert invalid["status"] == "failed_validation" and invalid["skipped"] is True
    assert (run_dir / "summary.json").read_text(encoding="utf-8") == tampered


def test_matrix_process_job_resumes_incomplete_and_fails_without_checkpoint(tmp_path):
    _prepare_data_dir(tmp_path)
    cfg, buckets, probes, _, _ = _arm_cfg(tmp_path, "random", max_tokens=64 * 6)
    results_dir = tmp_path / "results"
    run_name = "matrix_resume"
    run_dir = results_dir / run_name
    # Build a real incomplete run with a step-2 checkpoint and no summary.
    cfg_incomplete = json.loads(json.dumps(cfg))
    cfg_incomplete["run_name"] = run_name
    Trainer(cfg_incomplete, run_dir).train(stop_after_steps=2)
    assert not (run_dir / "summary.json").exists()
    assert (run_dir / "checkpoints" / "step_0000002.pt").exists()

    # The matrix config has run_name matching the existing run; expected config
    # must match the checkpoint config exactly.
    job = _job(tmp_path, cfg_incomplete, run_name)
    resumed = run_matrix.process_job(job, results_dir, _args())
    assert resumed["status"] == "resumed_completed_validated", resumed.get("error")
    assert resumed["resumed_from"].endswith("step_0000002.pt")
    assert resumed["validation"]["step"] == 6

    # Incomplete directory with no checkpoint must fail, not overwrite.
    empty_name = "matrix_no_ckpt"
    empty_dir = results_dir / empty_name
    empty_dir.mkdir(parents=True)
    (empty_dir / "partial.txt").write_text("do not delete", encoding="utf-8")
    cfg_empty = json.loads(json.dumps(cfg))
    cfg_empty["run_name"] = empty_name
    empty_job = _job(tmp_path, cfg_empty, empty_name)
    failed = run_matrix.process_job(empty_job, results_dir, _args())
    assert failed["status"] == "failed_no_checkpoint"
    assert (empty_dir / "partial.txt").read_text(encoding="utf-8") == "do not delete"
    assert not (empty_dir / "summary.json").exists()

    # Resume flag off turns an incomplete resumable run into a hard failure.
    empty_dir2 = results_dir / "matrix_no_ckpt_resume_off"
    cfg2 = json.loads(json.dumps(cfg))
    cfg2["run_name"] = "matrix_no_ckpt_resume_off"
    Trainer(cfg2, empty_dir2).train(stop_after_steps=2)
    job2 = _job(tmp_path, cfg2, "matrix_no_ckpt_resume_off")
    off = run_matrix.process_job(job2, results_dir, types.SimpleNamespace(no_resume_incomplete=True))
    assert off["status"] == "failed_incomplete_no_resume"
    assert not (empty_dir2 / "summary.json").exists()


def test_matrix_resume_falls_back_from_corrupt_checkpoint(tmp_path):
    """A zero-filled newest checkpoint falls back to the last valid one."""
    import torch
    from curriculum_lab.training.checkpoint import load_checkpoint

    _prepare_data_dir(tmp_path)
    cfg, _, _, _, _ = _arm_cfg(tmp_path, "random", max_tokens=64 * 6)
    cfg = json.loads(json.dumps(cfg))
    cfg["training"]["checkpoint"]["keep_last"] = 3
    run_name = "matrix_corrupt_latest"
    cfg["run_name"] = run_name
    results_dir = tmp_path / "results"
    run_dir = results_dir / run_name

    # Uninterrupted reference in a separate results dir with the same run name.
    full_dir = tmp_path / "results_full" / run_name
    Trainer(cfg, full_dir).train()

    # Incomplete through step 4: valid checkpoints at steps 2 and 4.
    result = Trainer(cfg, run_dir).train(stop_after_steps=4)
    assert result["status"] == "interrupted"
    ckpt2 = run_dir / "checkpoints" / "step_0000002.pt"
    ckpt4 = run_dir / "checkpoints" / "step_0000004.pt"
    assert ckpt2.is_file() and ckpt4.is_file()
    # Simulate a host crash that zero-fills the newest checkpoint file.
    ckpt4.write_bytes(b"\x00" * 4096)

    job = _job(tmp_path, cfg, run_name)
    out = run_matrix.process_job(job, results_dir, _args())
    assert out["status"] == "resumed_completed_validated", out.get("error")
    assert out["resumed_from"].endswith("step_0000002.pt")
    assert out["validation"]["valid"] is True and out["validation"]["step"] == 6

    resumed = load_checkpoint(run_dir / "checkpoints" / "final.pt", map_location="cpu")
    reference = load_checkpoint(full_dir / "checkpoints" / "final.pt", map_location="cpu")
    assert resumed["step"] == reference["step"] == 6
    for name, tensor in reference["model"].items():
        assert torch.equal(tensor, resumed["model"][name]), name
    resumed_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    reference_summary = json.loads((full_dir / "summary.json").read_text(encoding="utf-8"))
    for key in ("step", "tokens_seen", "final_validation_loss", "final_test_loss",
                "sampler_final_stats"):
        assert resumed_summary[key] == reference_summary[key], key

    # A directory whose only checkpoint is corrupt fails and is not overwritten.
    corrupt_name = "matrix_corrupt_only"
    corrupt_dir = results_dir / corrupt_name
    (corrupt_dir / "checkpoints").mkdir(parents=True)
    (corrupt_dir / "checkpoints" / "step_0000002.pt").write_bytes(b"\x00" * 4096)
    (corrupt_dir / "keep.txt").write_text("preserve", encoding="utf-8")
    cfg_bad = json.loads(json.dumps(cfg))
    cfg_bad["run_name"] = corrupt_name
    bad = run_matrix.process_job(_job(tmp_path, cfg_bad, corrupt_name), results_dir, _args())
    assert bad["status"] == "failed_no_checkpoint"
    assert "failed verification" in bad["error"]
    assert (corrupt_dir / "keep.txt").read_text(encoding="utf-8") == "preserve"
    assert not (corrupt_dir / "summary.json").exists()
