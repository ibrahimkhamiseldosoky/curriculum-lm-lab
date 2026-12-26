"""Stage 4 tests: story windows, reference-model scoring and difficulty buckets."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from curriculum_lab.data.scoring import assign_difficulty_buckets, score_stories_mean_nll, story_windows
from curriculum_lab.model.transformer import GPT, GPTConfig

CTX = 8


def _tiny_model(vocab: int = 32) -> GPT:
    torch.manual_seed(0)
    cfg = GPTConfig(
        vocab_size=vocab, n_layer=2, n_head=2, n_embd=32, mlp_dim=64,
        context_length=CTX, dropout=0.0, bias=False,
    )
    model = GPT(cfg)
    model.eval()
    return model


def test_story_windows_cover_all_targets_once():
    assert story_windows(2, CTX) == [(0, 2)]
    assert story_windows(CTX + 1, CTX) == [(0, CTX + 1)]
    assert story_windows(CTX + 2, CTX) == [(0, CTX + 1), (CTX, CTX + 2)]
    length = 3 * CTX + 2
    windows = story_windows(length, CTX)
    covered = []
    for start, end in windows:
        assert end - start - 1 <= CTX
        assert start < end
        covered.extend(range(start + 1, end))
    assert covered == list(range(1, length))
    with pytest.raises(ValueError):
        story_windows(1, CTX)


def test_story_scores_match_manual_forward_and_ignore_other_stories():
    model = _tiny_model()
    rng = np.random.default_rng(3)
    stories = [rng.integers(1, 32, size=n).tolist() + [0] for n in (2, CTX, CTX + 3, 2 * CTX + 4)]
    offsets = np.concatenate([[0], np.cumsum([len(s) for s in stories])]).astype(np.int64)
    tokens = np.concatenate([np.asarray(s, dtype=np.uint16) for s in stories])
    scores = score_stories_mean_nll(model, tokens, offsets, torch.device("cpu"), batch_size=4)
    assert len(scores) == len(stories)
    assert np.all(np.isfinite(scores))

    with torch.no_grad():
        for i, story in enumerate(stories):
            total = 0.0
            count = 0
            for start, end in story_windows(len(story), CTX):
                x = torch.tensor([story[start:end - 1]], dtype=torch.long)
                y = torch.tensor([story[start + 1:end]], dtype=torch.long)
                logits, _ = model(x)
                total += float(torch.nn.functional.cross_entropy(logits[0].float(), y[0], reduction="sum"))
                count += len(story[start + 1:end])
            assert scores[i] == pytest.approx(total / count, abs=1e-5)

    # Story scores do not depend on the order or the other stories in the batch.
    single_order = [2, 0, 3, 1]
    tokens_re = np.concatenate([np.asarray(stories[i], dtype=np.uint16) for i in single_order])
    offsets_re = np.concatenate([[0], np.cumsum([len(stories[i]) for i in single_order])]).astype(np.int64)
    scores_re = score_stories_mean_nll(model, tokens_re, offsets_re, torch.device("cpu"), batch_size=2)
    for new_i, old_i in enumerate(single_order):
        assert scores_re[new_i] == pytest.approx(scores[old_i], abs=1e-5)


def test_score_stories_restores_train_mode():
    model = _tiny_model()
    model.train()
    tokens = np.array([1, 2, 3, 0, 4, 5, 6, 0], dtype=np.uint16)
    offsets = np.array([0, 4, 8], dtype=np.int64)
    score_stories_mean_nll(model, tokens, offsets, torch.device("cpu"), batch_size=2)
    assert model.training is True
    with pytest.raises(ValueError):
        score_stories_mean_nll(model, tokens, np.array([0, 4, 4], dtype=np.int64), torch.device("cpu"))


def test_assign_difficulty_buckets_is_complete_and_ordered():
    values = np.array([5.0, 1.0, 4.0, 2.0, 3.0, 2.0, 0.5, 6.0, 3.5, 4.5])
    buckets = assign_difficulty_buckets(values, num_buckets=5)
    assert list(buckets) == [f"bucket_{i:02d}" for i in range(5)]
    all_ids = np.concatenate(list(buckets.values()))
    assert np.array_equal(np.sort(all_ids), np.arange(len(values)))
    means = [values[buckets[n]].mean() for n in sorted(buckets)]
    assert means == sorted(means)
    assert len(buckets["bucket_00"]) == 2 and 6 in buckets["bucket_00"]
    again = assign_difficulty_buckets(values, num_buckets=5)
    for name in buckets:
        assert np.array_equal(buckets[name], again[name])
    with pytest.raises(ValueError):
        assign_difficulty_buckets(values, num_buckets=1)
    with pytest.raises(ValueError):
        assign_difficulty_buckets(np.array([1.0, np.nan]), num_buckets=2)
