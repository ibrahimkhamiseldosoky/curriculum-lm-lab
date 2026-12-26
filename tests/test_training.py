"""Stage 3 training-loop tests: overfit sanity, logging outputs, checkpoint resume equivalence."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from curriculum_lab.data.pack import PackedBlocks, pack_split
from curriculum_lab.evaluation.validation import evaluate
from curriculum_lab.model.transformer import GPT, GPTConfig
from curriculum_lab.samplers import ShuffledSampler
from curriculum_lab.samplers.probes import bucket_map_fingerprint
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


def test_resume_preserves_logging_interval_accumulator(tmp_path):
    """A metric logged after the resume boundary averages the same steps as an uninterrupted run."""
    _prepare_data_dir(tmp_path)
    cfg = tiny_run_cfg(tmp_path, max_tokens=64 * 6)
    cfg["training"]["logging"]["interval_steps"] = 3

    run_full = tmp_path / "full"
    Trainer(cfg, run_full).train()

    run_split = tmp_path / "split"
    result = Trainer(cfg, run_split).train(stop_after_steps=4)
    assert result["status"] == "interrupted" and result["step"] == 4
    ckpt = run_split / "checkpoints" / "step_0000004.pt"
    assert ckpt.exists()
    summary = Trainer(cfg, run_split, resume_path=ckpt).train()
    assert summary["status"] == "completed" and summary["step"] == 6

    metrics_full = [json.loads(l) for l in (run_full / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    metrics_split = [json.loads(l) for l in (run_split / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [m["step"] for m in metrics_full] == [m["step"] for m in metrics_split] == [3, 6]
    for a, b in zip(metrics_full, metrics_split):
        assert a["train_loss"] == pytest.approx(b["train_loss"], abs=1e-12)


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


def test_budget_must_cover_one_step_and_reports_actual_tokens(tmp_path):
    _prepare_data_dir(tmp_path)
    tokens_per_step = 4 * 2 * CONTEXT  # 64
    with pytest.raises(ValueError, match="smaller than one full step"):
        Trainer(tiny_run_cfg(tmp_path, max_tokens=tokens_per_step - 1), tmp_path / "too_small")

    requested = tokens_per_step * 3 + 5
    cfg = tiny_run_cfg(tmp_path, max_tokens=requested)
    run_dir = tmp_path / "partial_budget"
    trainer = Trainer(cfg, run_dir)
    assert trainer.total_steps == 3 and trainer.planned_tokens == tokens_per_step * 3
    summary = trainer.train()
    assert summary["step"] == 3
    assert summary["tokens_seen"] == tokens_per_step * 3
    assert summary["budget_requested_tokens"] == requested
    assert summary["budget_planned_tokens"] == tokens_per_step * 3
    assert summary["tokens_unused_from_budget"] == 5
    assert summary["budget_utilization_fraction"] == pytest.approx((tokens_per_step * 3) / requested)

    # A resume with a different budget (different total_steps / LR schedule) is rejected.
    run_resume = tmp_path / "resume_budget"
    Trainer(cfg, run_resume).train(stop_after_steps=1)
    ckpt = run_resume / "checkpoints" / "step_0000001.pt"
    cfg_changed = tiny_run_cfg(tmp_path, max_tokens=requested + tokens_per_step)
    with pytest.raises(ValueError, match="total_steps"):
        Trainer(cfg_changed, run_resume, resume_path=ckpt)


def _patch_sampler(monkeypatch, sampler_cls, holder):
    def make_sampler(sampler_cfg, num_examples, seed, probe_cfg=None, difficulty_cfg=None):
        holder["sampler"] = sampler_cls(num_examples, seed)
        holder["probe_cfg"] = probe_cfg
        holder["difficulty_cfg"] = difficulty_cfg
        return holder["sampler"]

    monkeypatch.setattr("curriculum_lab.training.train.build_sampler", make_sampler)


def test_probe_losses_are_passed_to_sampler(tmp_path, monkeypatch):
    _prepare_data_dir(tmp_path)
    tokens_per_step = 4 * 2 * CONTEXT  # 64
    cfg = tiny_run_cfg(tmp_path, max_tokens=tokens_per_step * 4)
    cfg["probe"] = {"seed": 9001, "blocks_per_bucket": 4}
    cfg["training"]["evaluation"]["min_probe_blocks_per_bucket"] = 4

    class ProbeSampler(ShuffledSampler):
        def __init__(self, num_examples, seed):
            super().__init__(num_examples, seed)
            self.allowed = np.arange(8, num_examples, dtype=np.int64)
            self.received = []

        def probe_info(self):
            return {
                "seed": 9001,
                "blocks_per_bucket": 4,
                "candidate_buckets_sha1": bucket_map_fingerprint(
                    {"easy": np.arange(0, 4), "hard": np.arange(4, self.num_examples)}, self.num_examples
                ),
            }

        def next_ids(self, n):
            # Never draw probe blocks (0..7).
            start = self.examples_returned
            ids = np.array([self.allowed[(start + i) % len(self.allowed)] for i in range(n)], dtype=np.int64)
            self.examples_returned += int(n)
            return ids

        def probe_sets(self):
            return {"easy": np.arange(0, 4), "hard": np.arange(4, 8)}

        def on_eval(self, step, tokens_seen, probe_losses=None):
            super().on_eval(step, tokens_seen, probe_losses=probe_losses)
            self.received.append((step, tokens_seen, probe_losses))

    holder = {}
    _patch_sampler(monkeypatch, ProbeSampler, holder)
    run_dir = tmp_path / "probe_run"
    summary = Trainer(cfg, run_dir).train()
    assert summary["status"] == "completed"
    assert holder["probe_cfg"] == cfg.get("probe")
    received = holder["sampler"].received
    assert len(received) == 2  # evals at 128 and 256 tokens
    for step, tokens_seen, losses in received:
        assert set(losses) == {"easy", "hard"}
        assert all(np.isfinite(v) and v > 0 for v in losses.values())
    rows = [json.loads(l) for l in (run_dir / "sampler_stats.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["probe_losses"]["easy"]["blocks_evaluated"] == 4
    assert rows[-1]["probe_losses"]["hard"]["blocks_evaluated"] == 4
    assert rows[-1]["probe_losses"]["easy"]["tokens_evaluated"] == 4 * CONTEXT
    # Probe fingerprint is recorded and stable across evals.
    assert summary["probe_sets_sha1"] is not None
    assert summary["probe_seed"] == 9001
    expected_candidates = holder["sampler"].probe_info()["candidate_buckets_sha1"]
    assert summary["probe_candidate_buckets_sha1"] == expected_candidates
    assert {r["probe_sets_sha1"] for r in rows} == {summary["probe_sets_sha1"]}
    assert {r["probe_candidate_buckets_sha1"] for r in rows} == {expected_candidates}
    assert {r["probe_seed"] for r in rows} == {9001}
    assert summary["probe_blocks_per_bucket"] == {"easy": 4, "hard": 4}
    ckpt = load_checkpoint(run_dir / "checkpoints" / "final.pt")
    assert ckpt["probe_sets_sha1"] == summary["probe_sets_sha1"]
    assert ckpt["probe_candidate_buckets_sha1"] == expected_candidates
    assert ckpt["probe_seed"] == 9001
    # Probe blocks never appear in the exposure counts (4 steps x 2 x 4 = 32 draws).
    counts = ckpt["tracker"]["counts"]
    assert int(counts.sum()) == 32
    assert np.all(counts[:8] == 0)
    assert summary["exposure_final"]["unique_examples_seen"] == 32


class _ProbeBase(ShuffledSampler):
    def probe_sets(self):
        return {"easy": np.arange(0, 4), "hard": np.arange(4, 8)}

    def probe_info(self):
        return {
            "seed": 9001,
            "blocks_per_bucket": 4,
            "candidate_buckets_sha1": bucket_map_fingerprint(
                {"easy": np.arange(0, 4), "hard": np.arange(4, self.num_examples)}, self.num_examples
            ),
        }


def _probe_cfg(tmp_path):
    tokens_per_step = 4 * 2 * CONTEXT
    cfg = tiny_run_cfg(tmp_path, max_tokens=tokens_per_step * 2)
    cfg["probe"] = {"seed": 9001, "blocks_per_bucket": 4}
    cfg["training"]["evaluation"]["min_probe_blocks_per_bucket"] = 4
    return cfg


def test_probe_blocks_are_rejected_for_gradient_training(tmp_path, monkeypatch):
    _prepare_data_dir(tmp_path)
    cfg = _probe_cfg(tmp_path)

    class BadProbeSampler(_ProbeBase):
        def next_ids(self, n):
            # Draws a probe block (0) for a gradient update.
            return np.array([0, 10, 11, 12], dtype=np.int64)

    holder = {}
    _patch_sampler(monkeypatch, BadProbeSampler, holder)
    with pytest.raises(RuntimeError, match="probe block"):
        Trainer(cfg, tmp_path / "bad_probe_run").train()


def test_gradient_ids_are_validated_before_probe_check(tmp_path, monkeypatch):
    _prepare_data_dir(tmp_path)
    cfg = _probe_cfg(tmp_path)
    # Block 63 is the last block and is not a probe. A negative ID must not pass.
    cases = [
        ("negative", np.array([-1, 10, 11, 12], dtype=np.int64), "out-of-range"),
        ("out_of_range", np.array([64, 10, 11, 12], dtype=np.int64), "out-of-range"),
        ("short_batch", np.array([10, 11, 12], dtype=np.int64), "expected micro_batch_size"),
        ("two_dim", np.array([[10, 11, 12, 13]], dtype=np.int64), "one-dimensional"),
    ]
    for name, batch, match in cases:
        class BadIdSampler(_ProbeBase):
            def next_ids(self, n, _batch=batch):
                return _batch

        holder = {}
        _patch_sampler(monkeypatch, BadIdSampler, holder)
        with pytest.raises(ValueError, match=match):
            Trainer(cfg, tmp_path / f"bad_ids_{name}").train()


def test_probe_info_must_match_shared_probe_config(tmp_path, monkeypatch):
    _prepare_data_dir(tmp_path)
    cfg = _probe_cfg(tmp_path)
    good = {
        "seed": 9001,
        "blocks_per_bucket": 4,
        "candidate_buckets_sha1": bucket_map_fingerprint(
            {"easy": np.arange(0, 4), "hard": np.arange(4, 64)}, 64
        ),
    }
    cases = [
        ("wrong_seed", {**good, "seed": 1}, "probe seed"),
        ("wrong_count", {**good, "blocks_per_bucket": 5}, "blocks_per_bucket"),
        (
            "missing_candidates",
            {k: v for k, v in good.items() if k != "candidate_buckets_sha1"},
            "candidate_buckets_sha1",
        ),
        ("not_hex", {**good, "candidate_buckets_sha1": "z" * 40}, "candidate_buckets_sha1"),
        ("too_short", {**good, "candidate_buckets_sha1": "a" * 39}, "candidate_buckets_sha1"),
    ]

    class InfoSampler(_ProbeBase):
        info = {}

        def probe_info(self):
            return self.info

    for name, info, match in cases:
        InfoSampler.info = info
        holder = {}
        _patch_sampler(monkeypatch, InfoSampler, holder)
        with pytest.raises(ValueError, match=match):
            Trainer(cfg, tmp_path / f"bad_info_{name}")

    # The shared probe config must also give every bucket the selected count.
    cfg_bad = _probe_cfg(tmp_path)
    cfg_bad["probe"]["blocks_per_bucket"] = 6
    InfoSampler.info = {**good, "blocks_per_bucket": 6}
    with pytest.raises(ValueError, match="exactly probe.blocks_per_bucket"):
        Trainer(cfg_bad, tmp_path / "bad_probe_count")


def test_probe_sets_are_validated(tmp_path, monkeypatch):
    _prepare_data_dir(tmp_path)
    tokens_per_step = 4 * 2 * CONTEXT

    class FixedProbeSampler(ShuffledSampler):
        probes = {"easy": np.arange(0, 4), "hard": np.arange(4, 8)}

        def probe_sets(self):
            return self.probes

    holder = {}
    _patch_sampler(monkeypatch, FixedProbeSampler, holder)

    # Too few blocks per bucket.
    cfg = tiny_run_cfg(tmp_path, max_tokens=tokens_per_step * 2)
    cfg["training"]["evaluation"]["min_probe_blocks_per_bucket"] = 8
    with pytest.raises(ValueError, match="at least 8"):
        Trainer(cfg, tmp_path / "too_few")

    # Overlapping buckets.
    FixedProbeSampler.probes = {"easy": np.arange(0, 4), "hard": np.arange(2, 6)}
    cfg = tiny_run_cfg(tmp_path, max_tokens=tokens_per_step * 2)
    cfg["training"]["evaluation"]["min_probe_blocks_per_bucket"] = 4
    with pytest.raises(ValueError, match="overlap"):
        Trainer(cfg, tmp_path / "overlap")

    # Out-of-range IDs (probe IDs must be training-split blocks).
    FixedProbeSampler.probes = {"easy": np.arange(0, 4), "hard": np.arange(64, 68)}
    with pytest.raises(ValueError, match="training split"):
        Trainer(cfg, tmp_path / "out_of_range")


def test_evaluate_ignores_dropout_and_restores_train_mode(tmp_path):
    _prepare_data_dir(tmp_path)
    model_cfg = dict(tiny_run_cfg(tmp_path, max_tokens=64)["model"])
    model_cfg["dropout"] = 0.5
    torch.manual_seed(0)
    model = GPT(GPTConfig.from_dict(model_cfg))
    blocks = PackedBlocks.from_processed_dir(tmp_path / "processed", "train")
    indices = np.arange(8)
    model.train()
    first = evaluate(model, blocks, torch.device("cpu"), batch_size=4, indices=indices)
    assert model.training is True
    second = evaluate(model, blocks, torch.device("cpu"), batch_size=4, indices=indices)
    assert model.training is True
    assert first["loss"] == pytest.approx(second["loss"], abs=1e-6)
    assert first["tokens_evaluated"] == 8 * CONTEXT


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
