"""Sampler tests: epoch coverage, shuffle order, determinism, state roundtrip."""
from __future__ import annotations

import math

import numpy as np
import pytest

from curriculum_lab.samplers import ShuffledSampler, build_sampler
from curriculum_lab.samplers.probes import (
    probe_set_fingerprint,
    select_probe_sets,
    validate_probe_sets,
)


def test_first_epoch_is_a_permutation():
    s = ShuffledSampler(num_examples=100, seed=101)
    ids = s.next_ids(100)
    assert len(ids) == 100
    assert sorted(ids.tolist()) == list(range(100))
    assert s.epoch == 0 and s.cursor == 100 and s.epochs_completed == 0


def test_each_epoch_is_a_new_permutation_with_full_coverage():
    s = ShuffledSampler(num_examples=100, seed=101)
    first = s.next_ids(100)
    second = s.next_ids(100)
    assert sorted(second.tolist()) == list(range(100))
    assert not np.array_equal(first, second)
    assert s.epochs_completed == 1
    # draws that cross an epoch boundary still give exact per-epoch coverage
    s2 = ShuffledSampler(num_examples=10, seed=5)
    drawn = []
    for _ in range(6):
        drawn.extend(s2.next_ids(5).tolist())
    assert len(drawn) == 30
    for epoch in range(3):
        assert sorted(drawn[epoch * 10 : (epoch + 1) * 10]) == list(range(10))
    assert s2.examples_returned == 30


def test_same_seed_same_stream_different_seed_differs():
    a = ShuffledSampler(64, 101)
    b = ShuffledSampler(64, 101)
    c = ShuffledSampler(64, 202)
    assert np.array_equal(a.next_ids(40), b.next_ids(40))
    assert not np.array_equal(a.next_ids(40), c.next_ids(40))


def test_state_dict_resume_continues_identical_stream():
    # Advance the RNG differently before saving to make sure the RNG state is used.
    s1 = ShuffledSampler(50, 7)
    s1.next_ids(13)
    state = s1.state_dict()
    tail1 = [s1.next_ids(7).tolist() for _ in range(12)]  # spans several epochs

    s2 = ShuffledSampler(50, 999)
    s2.next_ids(41)  # dirty state before restore
    s2.load_state_dict(state)
    tail2 = [s2.next_ids(7).tolist() for _ in range(12)]
    assert tail1 == tail2
    assert s2.epoch == s1.epoch and s2.cursor == s1.cursor
    assert s2.examples_returned == s1.examples_returned


def test_stats_and_registry():
    s = build_sampler({"type": "shuffled"}, num_examples=50, seed=1)
    assert isinstance(s, ShuffledSampler)
    stats = s.stats()
    assert stats["type"] == "shuffled"
    assert math.isclose(stats["distribution_entropy_nats"], math.log(50))
    with pytest.raises(ValueError):
        build_sampler({"type": "does_not_exist"}, num_examples=50, seed=1)
    with pytest.raises(ValueError):
        ShuffledSampler(0, 1)


def test_select_probe_sets_is_fixed_and_train_only():
    candidates = {
        "easy": np.arange(0, 100),
        "medium": np.arange(100, 200),
        "hard": np.arange(200, 300),
    }
    a = select_probe_sets(candidates, blocks_per_bucket=10, seed=1234, num_train_blocks=300)
    b = select_probe_sets(candidates, blocks_per_bucket=10, seed=1234, num_train_blocks=300)
    assert list(a) == ["easy", "hard", "medium"]
    for name in a:
        assert a[name].size == 10
        assert np.array_equal(a[name], b[name])
        assert np.array_equal(a[name], np.sort(a[name]))
        assert np.all(np.unique(a[name]) == a[name])
        assert np.all(a[name] >= candidates[name].min())
        assert np.all(a[name] < candidates[name].max() + 1)
    # Fixed by the probe seed, not the run seed.
    all_ids = np.concatenate(list(a.values()))
    assert len(np.unique(all_ids)) == 30
    assert probe_set_fingerprint(a) == probe_set_fingerprint(b)
    assert probe_set_fingerprint(a) != probe_set_fingerprint(
        select_probe_sets(candidates, blocks_per_bucket=10, seed=999, num_train_blocks=300)
    )


def test_validate_probe_sets_rejects_bad_sets():
    with pytest.raises(ValueError, match="training split"):
        validate_probe_sets({"a": [0, 1, 2, 9]}, num_train_blocks=8)
    with pytest.raises(ValueError, match="overlap"):
        validate_probe_sets({"a": [0, 1, 2, 3], "b": [3, 4, 5, 6]}, num_train_blocks=8)
    with pytest.raises(ValueError, match="at least"):
        validate_probe_sets({"a": [0, 1, 2, 3]}, num_train_blocks=8, min_blocks_per_bucket=5)
    with pytest.raises(ValueError, match="duplicate"):
        validate_probe_sets({"a": [0, 0, 1, 2]}, num_train_blocks=8)


def test_bucket_map_fingerprint_tracks_candidate_buckets():
    from curriculum_lab.samplers.probes import bucket_map_fingerprint

    base = {"easy": np.arange(0, 100), "hard": np.arange(100, 200)}
    same = {"hard": np.arange(100, 200), "easy": np.arange(0, 100)}
    moved = {"easy": np.arange(0, 99), "hard": np.arange(99, 200)}
    fp = bucket_map_fingerprint(base, 200)
    assert len(fp) == 40
    assert fp == bucket_map_fingerprint(same, 200)
    assert fp != bucket_map_fingerprint(moved, 200)
    # Bucket map fingerprint is separate from the selected probe fingerprint.
    probes = select_probe_sets(base, blocks_per_bucket=10, seed=9001, num_train_blocks=200)
    assert fp != probe_set_fingerprint(probes)


def test_bucket_map_fingerprint_validates_before_hashing():
    from curriculum_lab.samplers.probes import bucket_map_fingerprint, is_sha1_hex

    base = {"a": np.arange(0, 10), "b": np.arange(10, 20)}
    fp = bucket_map_fingerprint(base, 20)
    assert is_sha1_hex(fp)
    assert not is_sha1_hex(fp.upper())
    assert not is_sha1_hex("z" * 40)
    assert not is_sha1_hex("a" * 39)
    assert not is_sha1_hex(None)
    with pytest.raises(ValueError, match="non-empty strings"):
        bucket_map_fingerprint({"": np.arange(0, 5)}, 20)
    with pytest.raises(ValueError, match="one-dimensional"):
        bucket_map_fingerprint({"a": np.arange(0, 6).reshape(2, 3)}, 20)
    with pytest.raises(ValueError, match="integers"):
        bucket_map_fingerprint({"a": np.arange(0, 4, dtype=np.float32)}, 20)
    with pytest.raises(ValueError, match="duplicate"):
        bucket_map_fingerprint({"a": [0, 1, 1, 2]}, 20)
    with pytest.raises(ValueError, match="training split"):
        bucket_map_fingerprint({"a": [0, 1, 20]}, 20)
    with pytest.raises(ValueError, match="training split"):
        bucket_map_fingerprint({"a": [-1, 1, 2]}, 20)
    with pytest.raises(ValueError, match="overlap"):
        bucket_map_fingerprint({"a": [0, 1, 2], "b": [2, 3, 4]}, 20)
    with pytest.raises(ValueError, match="no block IDs"):
        bucket_map_fingerprint({"a": []}, 20)
    # select_probe_sets runs the same validation before selecting.
    with pytest.raises(ValueError, match="overlap"):
        select_probe_sets({"a": [0, 1, 2], "b": [2, 3, 4]}, blocks_per_bucket=1, seed=1, num_train_blocks=20)
