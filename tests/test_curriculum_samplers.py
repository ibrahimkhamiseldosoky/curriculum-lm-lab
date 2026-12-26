"""Tests for the four M4 samplers, probability helpers, exposure and probes."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from curriculum_lab.samplers import (
    AdaptiveSampler,
    EasyToHardSampler,
    HardToEasySampler,
    RandomSampler,
    build_sampler,
)
from curriculum_lab.samplers.probabilities import (
    apply_floor_cap,
    distribution_entropy_nats,
    mix_with_uniform,
    normalize_weights,
    progress_to_distribution,
    validate_distribution,
)
from curriculum_lab.samplers.probes import (
    bucket_map_fingerprint,
    load_frozen_difficulty,
    probe_set_fingerprint,
    select_probe_sets,
    validate_probe_sets,
)


# --------------------------------------------------------------------------- helpers
def _write_difficulty(tmp_path: Path, num_blocks: int = 120, n_buckets: int = 3, per_bucket: int = 4, seed: int = 9001):
    assert num_blocks % n_buckets == 0
    size = num_blocks // n_buckets
    buckets = {
        f"bucket_{i:02d}": np.arange(i * size, (i + 1) * size, dtype=np.int64)
        for i in range(n_buckets)
    }
    candidate_sha1 = bucket_map_fingerprint(buckets, num_blocks)
    probes = select_probe_sets(buckets, per_bucket, seed, num_blocks)
    probe_sha1 = probe_set_fingerprint(probes)
    d = tmp_path / "difficulty"
    d.mkdir(parents=True, exist_ok=True)
    buckets_path = d / "buckets.npz"
    probes_path = d / "probes.npz"
    np.savez_compressed(buckets_path, **{k: v.astype(np.int32) for k, v in buckets.items()})
    np.savez_compressed(probes_path, **{k: v.astype(np.int32) for k, v in probes.items()})

    def sha(path: Path) -> str:
        h = hashlib.sha256()
        h.update(path.read_bytes())
        return h.hexdigest()

    meta = {
        "fingerprints": {
            "candidate_buckets_sha1": candidate_sha1,
            "probe_sets_sha1": probe_sha1,
        },
        "files": {
            "buckets": {"path": "buckets.npz", "sha256": sha(buckets_path)},
            "probe_sets": {"path": "probes.npz", "sha256": sha(probes_path)},
        },
    }
    meta_path = d / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    cfg = {
        "meta_path": str(meta_path),
        "buckets_path": str(buckets_path),
        "probes_path": str(probes_path),
        "candidate_buckets_sha1": candidate_sha1,
        "probe_sets_sha1": probe_sha1,
    }
    probe_cfg = {"seed": seed, "blocks_per_bucket": per_bucket}
    return buckets, probes, cfg, probe_cfg


def _sampler(kind: str, tmp_path: Path, config=None, seed: int = 7, num_blocks: int = 120, n_buckets: int = 3, per_bucket: int = 4):
    buckets, probes, cfg, probe_cfg = _write_difficulty(
        tmp_path, num_blocks=num_blocks, n_buckets=n_buckets, per_bucket=per_bucket
    )
    sampler_cfg = {"type": kind}
    if n_buckets < 5 and kind != "random":
        # Defaults (floor 0.02 / cap 0.25) target the real 10-bucket map;
        # small synthetic maps need a wider cap to stay feasible.
        sampler_cfg.update({"probability_floor": 0.02, "probability_cap": 0.6})
    if config:
        sampler_cfg.update(config)
    s = build_sampler(sampler_cfg, num_examples=num_blocks, seed=seed, probe_cfg=probe_cfg, difficulty_cfg=cfg)
    return s, buckets, probes, cfg, probe_cfg


# --------------------------------------------------------------------------- probability helpers
def test_validate_distribution_rules():
    p = validate_distribution([0.2, 0.3, 0.5], size=3)
    assert np.allclose(p, [0.2, 0.3, 0.5])
    for bad in (
        [0.2, 0.2],
        [0.5, 0.5, 0.5],
        [1.2, -0.2, 0.0],
        [np.nan, 0.5, 0.5],
        [np.inf, 0.0, 0.0],
        [],
        [[0.5, 0.5]],
    ):
        with pytest.raises(ValueError):
            validate_distribution(bad)


def test_apply_floor_cap_bounds_and_feasibility():
    p = np.array([0.97, 0.01, 0.01, 0.005, 0.005])
    q = apply_floor_cap(p, floor=0.05, cap=0.6)
    assert np.all(q >= 0.05 - 1e-12) and np.all(q <= 0.6 + 1e-12)
    assert q.sum() == pytest.approx(1.0, abs=1e-12)
    # ceiling binds on a concentrated distribution
    q2 = apply_floor_cap([0.99, 0.005, 0.005], floor=0.0, cap=0.5)
    assert np.all(q2 <= 0.5 + 1e-12) and q2.sum() == pytest.approx(1.0, abs=1e-12)
    # floor binds on a zero-heavy distribution
    q3 = apply_floor_cap([0.999, 0.001, 0.0], floor=0.1, cap=0.8)
    assert np.all(q3 >= 0.1 - 1e-12) and np.all(q3 <= 0.8 + 1e-12)
    assert q3.sum() == pytest.approx(1.0, abs=1e-12)
    # infeasible floor/cap
    with pytest.raises(ValueError):
        apply_floor_cap([0.5, 0.5], floor=0.6, cap=0.9)
    with pytest.raises(ValueError):
        apply_floor_cap([0.5, 0.5], floor=0.0, cap=0.4)
    with pytest.raises(ValueError):
        apply_floor_cap([0.5, 0.5], floor=0.3, cap=0.2)
    with pytest.raises(ValueError):
        apply_floor_cap([0.5, 0.5], floor=np.nan, cap=0.9)
    # invalid input distribution
    with pytest.raises(ValueError):
        apply_floor_cap([0.5, 0.6], floor=0.0, cap=1.0)


def test_progress_to_distribution_handles_zero_negative_nonfinite_and_extreme():
    uniform = np.full(3, 1 / 3)
    assert np.allclose(progress_to_distribution([0.0, 0.0, 0.0]), uniform)
    assert np.allclose(progress_to_distribution([-1.0, -2.0, -0.1]), uniform)
    assert np.allclose(progress_to_distribution([np.nan, np.inf, -np.inf]), uniform)
    p = progress_to_distribution([2.0, 0.0, -1.0])
    assert np.allclose(p, [1.0, 0.0, 0.0])
    p2 = progress_to_distribution([1e308, 1e308, 0.0])
    validate_distribution(p2)
    assert np.allclose(p2, [0.5, 0.5, 0.0])
    p3 = progress_to_distribution([1e308, 5e307, -1e308])
    validate_distribution(p3)
    assert np.allclose(p3, [2 / 3, 1 / 3, 0.0])
    with pytest.raises(ValueError):
        progress_to_distribution([])


def test_mix_and_entropy():
    p = np.array([0.7, 0.2, 0.1])
    assert np.allclose(mix_with_uniform(p, 0.0), p)
    assert np.allclose(mix_with_uniform(p, 1.0), [1 / 3] * 3)
    m = mix_with_uniform(p, 0.2)
    assert np.allclose(m, 0.8 * p + 0.2 / 3)
    with pytest.raises(ValueError):
        mix_with_uniform(p, 1.2)
    with pytest.raises(ValueError):
        mix_with_uniform(p, -0.1)
    assert distribution_entropy_nats([1.0, 0.0]) == pytest.approx(0.0)
    assert distribution_entropy_nats([0.5, 0.5]) == pytest.approx(np.log(2.0))
    assert np.allclose(normalize_weights([0.0, 0.0, 0.0]), [1 / 3] * 3)
    assert np.allclose(normalize_weights([-1.0, 2.0, 2.0]), [0.0, 0.5, 0.5])


# --------------------------------------------------------------------------- probe/bucket validation
def test_validate_probe_sets_rejects_float_and_bool_ids():
    with pytest.raises(ValueError, match="integers"):
        validate_probe_sets({"a": [0.0, 1.0, 2.0, 3.0]}, num_train_blocks=8)
    with pytest.raises(ValueError, match="integers"):
        validate_probe_sets({"a": np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)}, num_train_blocks=8)
    with pytest.raises(ValueError, match="integers"):
        validate_probe_sets({"a": [0, 1.5, 2, 3]}, num_train_blocks=8)
    with pytest.raises(ValueError, match="integers"):
        validate_probe_sets({"a": np.array([True, False, True, False])}, num_train_blocks=8)
    with pytest.raises(ValueError, match="integers"):
        validate_probe_sets({"a": np.array([0, 1, 2, 3], dtype=object)}, num_train_blocks=8)
    ok = validate_probe_sets({"a": np.array([3, 1, 2, 0], dtype=np.int32)}, num_train_blocks=8)
    assert ok["a"].tolist() == [0, 1, 2, 3] and ok["a"].dtype == np.int64


def test_validate_probe_sets_rejects_probe_outside_own_bucket():
    buckets = {"easy": np.arange(0, 10), "hard": np.arange(10, 20)}
    bad = {"easy": [0, 1, 10, 11], "hard": [2, 3, 12, 13]}
    with pytest.raises(ValueError, match="candidates"):
        validate_probe_sets(bad, 20, bucket_candidates=buckets)
    good = {"easy": [0, 1, 2, 3], "hard": [10, 11, 12, 13]}
    clean = validate_probe_sets(good, 20, bucket_candidates=buckets)
    assert set(clean) == {"easy", "hard"}


def test_bucket_map_requires_complete_partition():
    full = {"a": np.arange(0, 10), "b": np.arange(10, 20)}
    assert len(bucket_map_fingerprint(full, 20)) == 40
    missing = {"a": np.arange(0, 10), "b": np.arange(10, 19)}
    with pytest.raises(ValueError, match="partition every training block"):
        bucket_map_fingerprint(missing, 20)
    gap = {"a": np.arange(0, 5), "b": np.arange(6, 20)}
    with pytest.raises(ValueError, match="partition every training block"):
        bucket_map_fingerprint(gap, 20)


def test_load_frozen_difficulty_verifies_hashes_fingerprints_and_probe_rule(tmp_path):
    buckets, probes, cfg, probe_cfg = _write_difficulty(tmp_path)
    loaded = load_frozen_difficulty(120, cfg, probe_cfg)
    assert loaded["candidate_buckets_sha1"] == cfg["candidate_buckets_sha1"]
    assert loaded["probe_sets_sha1"] == cfg["probe_sets_sha1"]
    assert loaded["probe_seed"] == 9001 and loaded["probe_blocks_per_bucket"] == 4
    for name in probes:
        assert np.array_equal(loaded["probe_sets"][name], probes[name])
    # Tampered file hash is rejected.
    bad = copy.deepcopy(cfg)
    bad["buckets_path"] = cfg["buckets_path"]
    Path(cfg["buckets_path"]).write_bytes(Path(cfg["buckets_path"]).read_bytes() + b"x")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_frozen_difficulty(120, bad, probe_cfg)
    # Rebuild clean fixture then change fingerprints / probe seed / count.
    tmp2 = tmp_path / "second"
    buckets, probes, cfg, probe_cfg = _write_difficulty(tmp2)
    bad_fp = {**cfg, "candidate_buckets_sha1": "0" * 40}
    with pytest.raises(ValueError, match="candidate bucket SHA-1 mismatch"):
        load_frozen_difficulty(120, bad_fp, probe_cfg)
    bad_probe_seed = {**probe_cfg, "seed": 1234}
    with pytest.raises(ValueError, match="does not match select_probe_sets"):
        load_frozen_difficulty(120, cfg, bad_probe_seed)
    bad_probe_count = {**probe_cfg, "blocks_per_bucket": 3}
    with pytest.raises(ValueError, match="blocks_per_bucket|does not match|has .* blocks"):
        load_frozen_difficulty(120, cfg, bad_probe_count)


# --------------------------------------------------------------------------- four samplers
@pytest.mark.parametrize("kind", ["random", "easy_to_hard", "hard_to_easy", "adaptive"])
def test_every_sampler_uses_eligible_pool_and_excludes_probes(tmp_path, kind):
    s, buckets, probes, cfg, probe_cfg = _sampler(kind, tmp_path)
    s.on_train_start(total_steps=20, tokens_per_step=8, context_length=8)
    probe_ids = set(np.concatenate(list(probes.values())).tolist())
    assert probe_ids and len(probe_ids) == 12
    assert s.stats()["num_eligible_blocks"] == 120 - 12
    # Probe sets are fixed and identical for every arm/seed.
    returned = s.probe_sets()
    assert set(returned) == set(probes)
    for name in probes:
        assert np.array_equal(returned[name], probes[name])
    info = s.probe_info()
    assert info["candidate_buckets_sha1"] == cfg["candidate_buckets_sha1"]
    assert info["seed"] == 9001 and info["blocks_per_bucket"] == 4

    all_ids = []
    for _ in range(10):
        ids = s.next_ids(20)
        assert ids.shape == (20,) and ids.dtype == np.int64
        assert ids.min() >= 0 and ids.max() < 120
        assert not (set(ids.tolist()) & probe_ids)
        all_ids.append(ids)
    all_ids = np.concatenate(all_ids)
    stats = s.stats()
    exp = stats["exposure"]
    assert exp["total_block_draws"] == 200
    assert exp["total_draws"] == 200
    # Audit exposure stats directly against sampled IDs.
    bucket_of = {int(b): f"bucket_{i:02d}" for i, name in enumerate(sorted(buckets)) for b in buckets[name]}
    actual_draws = {name: 0 for name in buckets}
    for b in all_ids:
        actual_draws[bucket_of[int(b)]] += 1
    assert exp["draws_per_bucket"] == actual_draws
    assert exp["unique_blocks_sampled"] == len(np.unique(all_ids))
    assert exp["repeat_draws"] == 200 - len(np.unique(all_ids))
    assert sum(exp["actual_bucket_distribution"].values()) == pytest.approx(1.0)
    assert sum(exp["intended_bucket_distribution"].values()) == pytest.approx(1.0)
    assert exp["l1_bucket_distribution_error"] == pytest.approx(
        sum(abs(exp["actual_bucket_distribution"][k] - exp["intended_bucket_distribution"][k]) for k in buckets)
    )
    # State is complete and torch-serialisable (checkpoint path).
    state = s.state_dict()
    blob = torch.save(state, str(tmp_path / "state.pt"))
    loaded_state = torch.load(str(tmp_path / "state.pt"), map_location="cpu", weights_only=False)
    assert loaded_state["type"] == kind
    assert loaded_state["exposure"]["total_draws"] == 200


def test_all_four_samplers_share_same_eligible_pool_and_probes(tmp_path):
    pools = []
    probe_sets_list = []
    for i, kind in enumerate(["random", "easy_to_hard", "hard_to_easy", "adaptive"]):
        s, buckets, probes, cfg, probe_cfg = _sampler(kind, tmp_path / f"arm{i}", seed=101 if i % 2 == 0 else 202)
        pools.append(
            sorted(
                np.concatenate([b for b in s.eligible_buckets]).tolist()
            )
        )
        probe_sets_list.append(s.probe_sets())
    for p in pools[1:]:
        assert p == pools[0]
    for ps in probe_sets_list[1:]:
        assert set(ps) == set(probe_sets_list[0])
        for k in ps:
            assert np.array_equal(ps[k], probe_sets_list[0][k])


def test_random_sampler_is_uniform_over_eligible_blocks(tmp_path):
    s, buckets, probes, cfg, probe_cfg = _sampler("random", tmp_path)
    s.on_train_start(total_steps=500, tokens_per_step=8, context_length=8)
    ids = np.concatenate([s.next_ids(200) for _ in range(25)])  # 5000 draws
    # bucket counts ~ uniform (equal bucket sizes)
    counts = {name: int((np.isin(ids, buckets[name])).sum()) for name in buckets}
    for name, c in counts.items():
        assert c == pytest.approx(5000 / 3, rel=0.06)
    # Each eligible block is equally likely: all blocks observed, max/min not extreme.
    probe_ids = set(np.concatenate(list(probes.values())).tolist())
    eligible = np.array([i for i in range(120) if i not in probe_ids])
    block_counts = np.array([int((ids == b).sum()) for b in eligible])
    assert block_counts.min() >= 15  # expected ~46; assert no systematically unseen block
    assert block_counts.max() <= 90
    assert np.median(block_counts) == pytest.approx(46.3, rel=0.15)
    st = s.stats()
    assert st["sampling"] == "uniform_eligible_blocks_with_replacement"
    assert all(abs(v - 1 / 3) < 1e-12 for v in st["current_distribution"].values())
    # Statistics match sampled IDs exactly.
    assert st["exposure"]["total_block_draws"] == 5000
    assert st["exposure"]["unique_blocks_sampled"] == len(np.unique(ids))


def test_curriculum_endpoints_symmetry_and_schedule(tmp_path):
    b, buckets, probes, cfg, probe_cfg = _sampler("easy_to_hard", tmp_path / "b", seed=11)
    c, _, _, _, _ = _sampler("hard_to_easy", tmp_path / "c", seed=11)
    for s in (b, c):
        s.on_train_start(total_steps=100, tokens_per_step=8, context_length=8)  # 100 draws
    sb0, sc0 = b.stats(), c.stats()
    names = sorted(buckets)
    pb_easy = np.array([sb0["initial_distribution"][n] for n in names])
    pb_hard = np.array([sb0["final_distribution"][n] for n in names])
    pc_initial = np.array([sc0["initial_distribution"][n] for n in names])
    pc_final = np.array([sc0["final_distribution"][n] for n in names])
    assert np.allclose(pc_initial, pb_hard)
    assert np.allclose(pc_final, pb_easy)
    assert np.all(pb_easy > 0) and np.all(pb_hard > 0)
    assert np.all(np.diff(pb_easy) < 0) and np.all(np.diff(pb_hard) > 0)
    assert pb_easy.sum() == pytest.approx(1.0) and pb_hard.sum() == pytest.approx(1.0)
    # start current == initial
    assert np.allclose([sb0["current_distribution"][n] for n in names], pb_easy)
    assert np.allclose([sc0["current_distribution"][n] for n in names], pb_hard)
    # halfway distributions are identical between B and C
    for s in (b, c):
        s.next_ids(50)
    sb1, sc1 = b.stats(), c.stats()
    assert sb1["lambda"] == pytest.approx(0.5) and sc1["lambda"] == pytest.approx(0.5)
    mid_b = np.array([sb1["current_distribution"][n] for n in names])
    mid_c = np.array([sc1["current_distribution"][n] for n in names])
    assert np.allclose(mid_b, 0.5 * (pb_easy + pb_hard))
    assert np.allclose(mid_b, mid_c)
    # end distributions swap
    for s in (b, c):
        s.next_ids(50)
    sb2, sc2 = b.stats(), c.stats()
    assert np.allclose([sb2["current_distribution"][n] for n in names], pb_hard)
    assert np.allclose([sc2["current_distribution"][n] for n in names], pb_easy)
    # Empirical early exposure follows initial distribution (fixed horizon huge so lambda ~ 0).
    e, _, _, _, _ = _sampler("easy_to_hard", tmp_path / "emp", seed=5)
    e.on_train_start(total_steps=10**9, tokens_per_step=8, context_length=8)
    ids = np.concatenate([e.next_ids(100) for _ in range(50)])
    counts = np.array([np.isin(ids, buckets[n]).sum() for n in names], dtype=float) / len(ids)
    assert counts[0] > counts[1] > counts[2]
    assert np.allclose(counts, pb_easy, atol=0.02)


def test_curriculum_probability_schedule_uses_floor_cap_and_valid_configs(tmp_path):
    # kappa extreme should still be valid and respect bounds via floor/cap projection.
    for kind in ("easy_to_hard", "hard_to_easy"):
        s, _, _, _, _ = _sampler(
            kind, tmp_path / kind, config={"kappa": 50.0, "probability_floor": 0.04, "probability_cap": 0.5}
        )
        s.on_train_start(total_steps=100, tokens_per_step=8, context_length=8)
        for _ in range(4):
            st = s.stats()
            probs = list(st["current_distribution"].values())
            assert min(probs) >= 0.04 - 1e-9 and max(probs) <= 0.5 + 1e-9
            assert sum(probs) == pytest.approx(1.0, abs=1e-9)
            s.next_ids(25)
    # calling next_ids before on_train_start fails clearly
    s, _, _, _, _ = _sampler("easy_to_hard", tmp_path / "no_horizon")
    with pytest.raises(RuntimeError, match="on_train_start"):
        s.next_ids(4)


def test_adaptive_updates_only_from_probe_losses(tmp_path):
    cfg = {"progress_smoothing_beta": 0.5, "uniform_mix_alpha": 0.2, "probability_floor": 0.02, "probability_cap": 0.6}
    s, buckets, probes, dcfg, probe_cfg = _sampler("adaptive", tmp_path, config=cfg, n_buckets=3)
    names = sorted(buckets)
    s.on_train_start(total_steps=20, tokens_per_step=8, context_length=8)
    assert np.allclose(list(s.stats()["current_distribution"].values()), [1 / 3] * 3)
    # First evaluation: baseline recorded, probabilities remain uniform.
    losses0 = {n: 2.0 for n in names}
    s.on_eval(step=1, tokens_seen=100, probe_losses=losses0)
    st0 = s.stats()
    assert st0["update_events"] == 0 and st0["eval_count"] == 1
    assert all(abs(v - 1 / 3) < 1e-12 for v in st0["current_distribution"].values())
    assert st0["last_update"]["kind"] == "baseline" and st0["last_update"]["updated"] is False
    # Second evaluation: easier bucket improved most -> gets highest probability.
    losses1 = {names[0]: 1.6, names[1]: 1.8, names[2]: 1.95}
    s.on_eval(step=2, tokens_seen=200, probe_losses=losses1)
    st1 = s.stats()
    assert st1["update_events"] == 1
    raw = np.array([0.4, 0.2, 0.05])
    smoothed = 0.5 * 0 + 0.5 * raw
    expected = apply_floor_cap(mix_with_uniform(progress_to_distribution(smoothed), 0.2), 0.02, 0.6)
    got = np.array([st1["current_distribution"][n] for n in names])
    assert np.allclose(got, expected)
    assert got[0] > got[1] > got[2]
    assert got.max() <= 0.6 + 1e-12 and got.min() >= 0.02 - 1e-12
    assert st1["last_update"]["raw_progress"][names[0]] == pytest.approx(0.4)
    assert st1["last_update"]["smoothed_progress"][names[0]] == pytest.approx(0.2)
    # Distribution stays frozen between evaluations; actual draws follow it.
    before = got.copy()
    ids = [s.next_ids(50) for _ in range(4)]
    st_draws = s.stats()
    assert np.allclose([st_draws["current_distribution"][n] for n in names], before)
    all_ids = np.concatenate(ids)
    counts = np.array([np.isin(all_ids, buckets[n]).sum() for n in names]) / len(all_ids)
    assert np.allclose(counts, expected, atol=0.05)
    # Third eval: all losses worsen -> no positive progress -> uniform fallback.
    losses2 = {n: 2.2 for n in names}
    s.on_eval(step=3, tokens_seen=300, probe_losses=losses2)
    st2 = s.stats()
    raw2 = np.array([1.6, 1.8, 1.95]) - 2.2  # all negative
    smoothed2 = 0.5 * smoothed + 0.5 * raw2
    assert np.all(smoothed2 < 0) or not np.any(smoothed2 > 0)
    # actually smoothed2 = 0.5*[.2,.1,.025] + 0.5*[-.6,-.4,-.25] -> all negative
    expected2 = apply_floor_cap(mix_with_uniform(progress_to_distribution(smoothed2), 0.2), 0.02, 0.6)
    assert np.allclose([st2["current_distribution"][n] for n in names], expected2)
    assert st2["last_update"]["fallback"] is True
    assert np.allclose([st2["current_distribution"][n] for n in names], 1 / 3)
    # zero progress also uses uniform fallback
    s.on_eval(step=4, tokens_seen=400, probe_losses=losses2)
    st3 = s.stats()
    assert st3["last_update"]["fallback"] is True
    assert np.allclose([st3["current_distribution"][n] for n in names], 1 / 3)


def test_adaptive_validates_probe_losses(tmp_path):
    s, buckets, probes, dcfg, probe_cfg = _sampler("adaptive", tmp_path, n_buckets=3)
    names = sorted(buckets)
    good = {n: 1.0 for n in names}
    bad_cases = [
        None,
        {names[0]: 1.0, names[1]: 1.0},  # missing
        {**good, "extra": 1.0},  # extra
        {**good, names[0]: float("nan")},
        {**good, names[0]: float("inf")},
        {**good, names[0]: -0.1},
        {**good, names[0]: "1.0"},
        {**good, names[0]: True},
        "not a mapping",
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            s.on_eval(1, 10, probe_losses=bad)
    # a valid eval still works after failed calls
    s.on_eval(1, 10, probe_losses=good)
    assert s.stats()["eval_count"] == 1


@pytest.mark.parametrize("kind", ["random", "easy_to_hard", "hard_to_easy", "adaptive"])
def test_same_seed_same_stream_and_state_roundtrip(tmp_path, kind):
    a, buckets, probes, _, _ = _sampler(kind, tmp_path / "a", seed=123)
    b, _, _, _, _ = _sampler(kind, tmp_path / "b", seed=123)
    c, _, _, _, _ = _sampler(kind, tmp_path / "c", seed=124)
    for s in (a, b, c):
        s.on_train_start(total_steps=30, tokens_per_step=8, context_length=8)
    # make adaptive update deterministically at the same points
    def step_with_evals(s, plan):
        out = []
        for i, (n, do_eval) in enumerate(plan):
            out.append(s.next_ids(n))
            if do_eval and kind == "adaptive":
                losses = {name: max(0.1, 2.0 - 0.1 * i - 0.05 * j) for j, name in enumerate(sorted(buckets))}
                s.on_eval(step=i + 1, tokens_seen=(i + 1) * 64, probe_losses=losses)
        return out

    plan1 = [(8, False), (8, True), (8, True), (8, True)]
    out_a1 = step_with_evals(a, plan1)
    out_b1 = step_with_evals(b, plan1)
    out_c1 = step_with_evals(c, plan1)
    assert all(np.array_equal(x, y) for x, y in zip(out_a1, out_b1))
    assert not all(np.array_equal(x, y) for x, y in zip(out_a1, out_c1))
    # Snapshot state midway and check exact continuation.
    a2, _, _, _, _ = _sampler(kind, tmp_path / "a2", seed=123)
    a2.on_train_start(total_steps=30, tokens_per_step=8, context_length=8)
    # Dirty a2 then load the state from a.
    a2.next_ids(13)
    state = copy.deepcopy(a.state_dict())
    a2.load_state_dict(state)
    plan2 = [(8, True), (8, True), (8, False)]
    tail_a = step_with_evals(a, plan2)
    tail_a2 = step_with_evals(a2, plan2)
    assert all(np.array_equal(x, y) for x, y in zip(tail_a, tail_a2))
    st_a, st_a2 = a.stats(), a2.stats()
    assert st_a["exposure"]["draws_per_bucket"] == st_a2["exposure"]["draws_per_bucket"]
    assert st_a["exposure"]["unique_blocks_sampled"] == st_a2["exposure"]["unique_blocks_sampled"]
    if kind == "adaptive":
        assert st_a["current_distribution"] == st_a2["current_distribution"]
        assert st_a["smoothed_progress"] == st_a2["smoothed_progress"]
        assert st_a["last_update"] == st_a2["last_update"]
    # Wrong type state is rejected.
    bad = copy.deepcopy(state)
    bad["type"] = "not_the_sampler"
    with pytest.raises(ValueError, match="Wrong sampler state type"):
        a2.load_state_dict(bad)


def test_sampler_state_roundtrip_via_torch_checkpoint(tmp_path):
    for kind in ("random", "easy_to_hard", "hard_to_easy", "adaptive"):
        s, buckets, _, _, _ = _sampler(kind, tmp_path / kind, seed=42)
        s.on_train_start(total_steps=12, tokens_per_step=8, context_length=8)
        s.next_ids(17)
        if kind == "adaptive":
            names = sorted(buckets)
            s.on_eval(1, 64, {n: 2.0 - 0.1 * i for i, n in enumerate(names)})
            s.on_eval(2, 128, {n: 1.8 - 0.05 * i for i, n in enumerate(names)})
        s.next_ids(9)
        p = tmp_path / f"{kind}.pt"
        torch.save({"sampler": s.state_dict()}, str(p))
        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        s2, _, _, _, _ = _sampler(kind, tmp_path / f"{kind}2", seed=42)
        s2.on_train_start(total_steps=12, tokens_per_step=8, context_length=8)
        s2.load_state_dict(ckpt["sampler"])
        assert np.array_equal(s.next_ids(11), s2.next_ids(11))


def test_invalid_sampler_configs_fail_clearly(tmp_path):
    buckets, probes, dcfg, probe_cfg = _write_difficulty(tmp_path)
    kwargs = dict(num_examples=120, seed=1, probe_cfg=probe_cfg, difficulty_cfg=dcfg)
    with pytest.raises(ValueError, match="Unknown sampler type"):
        build_sampler({"type": "nope"}, 120, 1, probe_cfg=probe_cfg, difficulty_cfg=dcfg)
    with pytest.raises(ValueError, match="Unknown"):
        build_sampler({"type": "easy_to_hard", "bogus": 1}, 120, 1, **{k: kwargs[k] for k in ("probe_cfg", "difficulty_cfg")})
    cases = [
        ({"type": "easy_to_hard", "kappa": 0.0}, "kappa"),
        ({"type": "easy_to_hard", "kappa": float("nan")}, "kappa"),
        ({"type": "easy_to_hard", "schedule": "cosine"}, "linear"),
        ({"type": "easy_to_hard", "probability_floor": 0.6, "probability_cap": 0.9}, "Infeasible|floor|cap"),
        ({"type": "adaptive", "progress_smoothing_beta": 1.0}, "progress_smoothing_beta"),
        ({"type": "adaptive", "uniform_mix_alpha": 1.5}, "uniform_mix_alpha"),
        ({"type": "adaptive", "probability_floor": 0.5, "probability_cap": 0.6}, "Infeasible|floor|cap"),
        ({"type": "random", "extra": 1}, "Unknown"),
    ]
    for cfg, match in cases:
        with pytest.raises(ValueError, match=match):
            build_sampler(cfg, 120, 1, probe_cfg=probe_cfg, difficulty_cfg=dcfg)
    # explicit arrays path also validates probe selection
    bad_probes = {k: v.copy() for k, v in probes.items()}
    bad_probes["bucket_00"] = bad_probes["bucket_00"].copy()
    swapped = probes["bucket_01"][: len(probes["bucket_00"])]
    bad_probes["bucket_00"] = np.sort(swapped)
    with pytest.raises(ValueError):
        build_sampler(
            {"type": "random"}, 120, 1,
            buckets=buckets, probes=bad_probes, probe_seed=9001, probe_blocks_per_bucket=4,
        )
