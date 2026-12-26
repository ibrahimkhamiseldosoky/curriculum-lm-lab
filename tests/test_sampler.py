"""Sampler tests: epoch coverage, shuffle order, determinism, state roundtrip."""
from __future__ import annotations

import math

import numpy as np
import pytest

from curriculum_lab.samplers import ShuffledSampler, build_sampler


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
