"""Stage 3 training-loop tests: overfit sanity, logging outputs, checkpoint resume equivalence."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from curriculum_lab.data.pack import pack_split
from curriculum_lab.training.checkpoint import load_checkpoint
from curriculum_lab.training.train import Trainer

CONTEXT = 8
BLOCK_LEN = CONTEXT + 1


def _make_blocks(processed: Path, split: str, n_blocks: int, vocab: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n_tokens = n_blocks * BLOCK_LEN
    tokens = rng.integers(0, vocab, size=n_tokens, dtype=np.uint16)
    tok_bin = processed / f"{split}_tokens.bin"
    tokens.tofile(tok_bin)
    offsets = np.arange(0, n_tokens + 1, BLOCK_LEN, dtype=np.int64)
    np.save(processed / f"{split}_stories.npy", offsets)
    pack_split(
        split,
        tok_bin,
        processed / f"{split}_stories.npy",
        block_len=BLOCK_LEN,
        out_blocks_bin=processed / f"{split}_blocks.bin",
        out_meta_json=processed / f"{split}_blocks_meta.json",
        out_stories_npz=processed / f"{split}_blocks_stories.npz",
    )


def tiny_run_cfg(tmp_path: Path, max_tokens: int, micro_bs: int = 4, grad_accum: int = 2, lr: float = 1e-3):
    processed = tmp_path / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    # vocab*... model below
    return {
        "name": "T",
        "description": "test",
        "run_name": "T_seed7",
        "seed": 7,
        "sampler": {"type": "shuffled"},
        "model": {
            "vocab_size": 64, "n_layer": 2, "n_head": 2, "n_embd": 32, "mlp_dim": 64,
            "context_length": CONTEXT, "activation": "gelu_tanh", "norm_eps": 1e-5,
            "tie_weights": True, "dropout": 0.0, "bias": False,
            "init": {"scheme": "gpt2_normal", "std": 0.02, "residual_projection_scaled": True},
        },
        "training": {
            "seed": 7, "model_init_seed": None, "device": "cpu", "precision": "fp32",
            "optimizer": {"name": "adamw", "lr": lr, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.0, "grad_clip": 1.0},
            "scheduler": {"name": "cosine", "warmup_fraction": 0.25, "min_lr_ratio": 0.1},
            "batch": {"micro_batch_size": micro_bs, "grad_accum_steps": grad_accum},
            "budget": {"max_tokens": max_tokens},
            "evaluation": {"interval_tokens": 128, "batch_size": 4, "max_validation_blocks": None,
                           "max_test_blocks": None, "run_test_at_end": False},
            "checkpoint": {"interval_tokens": 128, "keep_last": 1},
            "logging": {"interval_steps": 1, "sample_prompts": [], "max_new_tokens": 4,
                        "temperature": 0.8, "top_k": 10, "generation_seed": 1},
        },
        "data": {
            "dataset": {"repo_id": "x", "revision": "test", "license": "test", "train_file": "a", "valid_file": "b", "delimiter": "d"},
            "split": {"test_fraction": 0.0, "seed": 1},
            "tokenizer": {"name": "no_tok", "vocab_size": 64, "eos_token": "<|eos|>", "context_length": CONTEXT},
            "paths": {
                "raw_dir": str(tmp_path / "raw"),
                "processed_dir": str(processed),
                "manifests_dir": str(tmp_path / "manifests"),
                "tokenizer_dir": str(tmp_path / "artifacts" / "tokenizers"),
            },
        },
    }


def _prepare_data_dir(tmp_path: Path, n_train: int = 64, n_val: int = 8, vocab: int = 64) -> None:
    processed = tmp_path / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    _make_blocks(processed, "train", n_train, vocab, seed=1)
    _make_blocks(processed, "validation", n_val, vocab, seed=2)


def test_trainer_runs_logs_and_saves_expected_outputs(tmp_path):
    _prepare_data_dir(tmp_path)
    tokens_per_step = 4 * 2 * CONTEXT  # 64
    cfg = tiny_run_cfg(tmp_path, max_tokens=tokens_per_step * 4)
    run_dir = tmp_path / "run"
    trainer = Trainer(cfg, run_dir)
    summary = trainer.train()

    assert summary["status"] == "completed"
    assert summary["step"] == 4 and summary["tokens_seen"] == 256
    assert summary["param_count"] == trainer.param_count
    for name in ("run_config.yaml", "environment.json", "model_info.json", "train.log",
                 "metrics.jsonl", "evals.jsonl", "sampler_stats.jsonl", "summary.json"):
        assert (run_dir / name).exists(), name
    assert (run_dir / "checkpoints" / "final.pt").exists()
    metrics = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(metrics) == 4
    assert all(m["tokens_seen"] == (i + 1) * tokens_per_step for i, m in enumerate(metrics))
    evals = [json.loads(l) for l in (run_dir / "evals.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(evals) == 2  # at 128 and 256 tokens
    assert evals[-1]["split"] == "validation" and np.isfinite(evals[-1]["loss"])
    assert evals[-1]["loss"] > 0
    sampler_stats = [json.loads(l) for l in (run_dir / "sampler_stats.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(sampler_stats) == 2
    # 4 steps x (2 micro-batches x 4 blocks) = 32 draws, all distinct out of 64 blocks
    assert sampler_stats[-1]["exposure"]["unique_examples_seen"] == 32
    assert sampler_stats[-1]["sampler"]["distribution_entropy_nats"] == np.log(64)

    ckpt = load_checkpoint(run_dir / "checkpoints" / "final.pt")
    for key in ("model", "optimizer", "scaler", "sampler", "tracker", "rng", "step", "tokens_seen", "config"):
        assert key in ckpt, key
    assert ckpt["step"] == 4 and ckpt["tokens_seen"] == 256
    assert ckpt["sampler"]["type"] == "shuffled"
    assert "torch" in ckpt["rng"] and "numpy" in ckpt["rng"]
    # run directory is never overwritten
    import pytest
    with pytest.raises(FileExistsError):
        Trainer(cfg, run_dir)


def test_resume_matches_uninterrupted_run(tmp_path):
    _prepare_data_dir(tmp_path)
    tokens_per_step = 4 * 2 * CONTEXT  # 64
    full_tokens = tokens_per_step * 4

    # Reference: uninterrupted 4 steps.
    cfg_full = tiny_run_cfg(tmp_path, max_tokens=full_tokens)
    run_a = tmp_path / "run_a"
    Trainer(cfg_full, run_a).train()

    # Split: stop early after 2 steps (same budget/schedule), then resume to 4 steps.
    run_b = tmp_path / "run_b"
    trainer_b = Trainer(cfg_full, run_b)
    result_b1 = trainer_b.train(stop_after_steps=2)
    assert result_b1["status"] == "interrupted" and result_b1["step"] == 2
    ckpt_mid = run_b / "checkpoints" / "step_0000002.pt"
    assert ckpt_mid.exists()
    assert not (run_b / "summary.json").exists()

    summary_b2 = Trainer(cfg_full, run_b, resume_path=ckpt_mid).train()
    assert summary_b2["status"] == "completed"
    assert summary_b2["step"] == 4 and summary_b2["tokens_seen"] == full_tokens

    ckpt_a = load_checkpoint(run_a / "checkpoints" / "final.pt")
    ckpt_b = load_checkpoint(run_b / "checkpoints" / "final.pt")
    for (name, pa), (_, pb) in zip(ckpt_a["model"].items(), ckpt_b["model"].items()):
        assert torch.equal(pa, pb), name
    assert torch.equal(ckpt_a["optimizer"]["state"][0]["exp_avg"], ckpt_b["optimizer"]["state"][0]["exp_avg"])
    assert np.array_equal(ckpt_a["sampler"]["permutation"], ckpt_b["sampler"]["permutation"])
    assert ckpt_a["sampler"]["cursor"] == ckpt_b["sampler"]["cursor"]
    assert np.array_equal(ckpt_a["tracker"]["counts"], ckpt_b["tracker"]["counts"])
    assert ckpt_a["tokens_seen"] == ckpt_b["tokens_seen"]
    evals_a = [json.loads(l) for l in (run_a / "evals.jsonl").read_text(encoding="utf-8").splitlines()]
    evals_b = [json.loads(l) for l in (run_b / "evals.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["tokens_seen"] for e in evals_a] == [e["tokens_seen"] for e in evals_b]
    assert abs(evals_a[-1]["loss"] - evals_b[-1]["loss"]) < 1e-6


def test_overfit_single_batch_reduces_loss(tmp_path):
    """Sanity: the model can overfit a tiny fixed set of blocks."""
    _prepare_data_dir(tmp_path, n_train=4, n_val=4)
    tokens_per_step = 4 * 1 * CONTEXT  # one block per step
    cfg = tiny_run_cfg(tmp_path, max_tokens=tokens_per_step * 60, micro_bs=4, grad_accum=1, lr=3e-3)
    cfg["training"]["evaluation"]["interval_tokens"] = 10**9  # eval at the end only
    cfg["training"]["checkpoint"]["interval_tokens"] = 10**9
    run_dir = tmp_path / "overfit"
    summary = Trainer(cfg, run_dir).train()
    metrics = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    first, last = metrics[0]["train_loss"], metrics[-1]["train_loss"]
    assert last < first * 0.5, f"loss did not drop enough: {first:.3f} -> {last:.3f}"
    assert summary["final_validation_loss"] is not None
