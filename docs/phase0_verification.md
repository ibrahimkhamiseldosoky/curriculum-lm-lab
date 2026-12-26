# Phase 0 verification record

Recorded 2026-12-27 before any comparative arm run (no B/C/D run exists yet).

- Pre-change baseline commit: `0fbeed7` ("Stage 4: frozen reference model and
  train difficulty scores"), clean working tree, 36 tests passed.
- Phase 0-4 implementation commit: `910eb3d` ("Add four-arm samplers,
  supervised runner, matrix driver and run validator").
- Environment: Windows 10, Python 3.9.13, PyTorch 2.6.0+cu124, NumPy 2.0.2,
  CUDA 12.4, NVIDIA GeForce RTX 2070 SUPER (8 GB).
- Full test suite at `910eb3d`: **72 passed in 60.27s**
  (`.venv\Scripts\python -m pytest -q`).
- Reproducible check scripts:
  - `.venv\Scripts\python scripts\verify_stage4.py` - PASS
  - `.venv\Scripts\python scripts\verify_phase0.py` - PASS (new; checks the
    real frozen artifacts end to end, output summarized below)

## 1. Frozen artifacts, split isolation and file hashes

`verify_stage4.py` output:

```text
buckets: 10 x 103505 blocks, all covered once
bucket mean block difficulty: [3.363, 3.494, 3.57, 3.634, 3.695, 3.757, 3.824, 3.903, 4.008, 4.229]
probes: 10 x 128, disjoint, fingerprints match metadata
candidate_buckets_sha1: 6a427de930b47f581a26f9e87ae4dc1578ce1625
probe_sets_sha1: efcbc310b85b8be9ae4f6e8aab548443539c2a8b
story score mean/std: 3.7058 0.4288
block difficulty mean/std: 3.7476 0.2485
```

`verify_phase0.py` (reads the real files and recomputes hashes/checks):

| Split | Blocks | Packed stream SHA-256 | `blocks.bin` size check |
| --- | --- | --- | --- |
| train | 1,035,050 | `844f6aaf766c0ee1e2727b77469e3ce9869d7254bdb172070097e9c95abdcfc8` | 1,035,050 x 513 x 2 bytes |
| validation | 10,558 | `9ce905d7a772801e695f9aa980f07a1172543467f61daf72d124788329cb9239` | matches manifest |
| test | 10,477 | `49f06c4722f7912749e8bec55028fe7bd45c1276d7f27a33d28b6f8e180583b4` | matches manifest |

- Split streams are pairwise distinct hashes; validation and test are never
  used for training, difficulty scoring, probe selection or sampler updates.
- Tokenizer `artifacts/tokenizers/tokenizer_8k/tokenizer.json`: SHA-256
  `19cd7037df5af1bc487dc976394485d02e5fd0cc52be484481ca9b698c780d53`,
  matches `data/manifests/tokenizer_manifest.json`, `trained_on_split: train`.
- Frozen difficulty files SHA-256:
  - `difficulty_meta.json`: `0ba2ba34791b0ef8f0e0f6af6c9451fc4c12f501bf7dd67d719c47833e3b923e`
  - `train_difficulty_buckets.npz`: `8094ee2ed8d4dc377b6c3ba26751832a7255a92d14f4132042c51da5ec75f8f8`
  - `train_probe_sets.npz`: `b2d939082c714a1272ae636c9c30b9b2f6eaa86f784ca1c479e1673f293ecbac`
- Buckets: 10 x 103,505 blocks; concatenation of all buckets equals
  `np.arange(1,035,050)` (complete disjoint partition, checked by
  `bucket_map_fingerprint`).
- Probes: 10 x 128 = 1,280 unique blocks in `[459, 1,034,916]`, all train-only
  IDs, each probe belongs to its own bucket; both fingerprints match
  `difficulty_meta.json`.

## 2. Phase 0 code checks (implemented at `910eb3d`)

1. **Reject non-integer probe IDs (no silent float casts).**
   `validate_probe_sets` in `src/curriculum_lab/samplers/probes.py` now
   requires integer dtype arrays (not bool, float, object, string) before any
   cast; `np.asarray(ids)` is inspected for dtype/integrality. Tests:
   `test_validate_probe_sets_rejects_float_and_bool_ids`;
   `test_validate_probe_sets_rejects_probe_outside_own_bucket` (probe outside
   own bucket rejected via `bucket_candidates`).
2. **Complete difficulty-bucket partition enforced.**
   `bucket_map_fingerprint` rejects buckets that do not partition every train
   block (coverage, disjointness, range, duplicates, 1-D integer arrays).
   `verify_phase0.py` confirms real buckets cover all 1,035,050 blocks once.
   Test: `test_bucket_map_requires_complete_partition`.
3. **All four samplers share one eligible pool and exclude probes.**
   `BucketSamplerBase` builds the eligible pool from all train blocks minus
   the fixed probe sets; A/B/C/D each report `num_eligible_blocks = 1,033,770`
   and `eligible_bucket_sizes = 103,377` for all 10 buckets. `verify_phase0.py`
   drew 128 IDs from each of the four samplers and confirmed zero probe IDs.
   Tests: `test_every_sampler_uses_eligible_pool_and_excludes_probes`,
   `test_all_four_samplers_share_same_eligible_pool_and_probes`,
   `test_load_frozen_difficulty_verifies_hashes_fingerprints_and_probe_rule`.
4. **Target-token weighting excludes block position 0.**
   `data/difficulty.py` weights the 512 targets `block[1:]` only; position 0
   never contributes. `verify_phase0.py` recomputed story weights from the
   block-to-story maps for all blocks of all splits: weight sums are min 512,
   max 512 on every block of train (1,035,050), validation (10,558) and test
   (10,477), and zero-weight (position-0-only) overlaps are dropped.
   Tests: `test_block_difficulty_uses_target_token_weighted_story_scores`
   (includes a position-0 weight-0 block), `test_story_windows_...`.
5. **Trainer independently enforces probe exclusion.**
   The shared `Trainer` validates every sampler gradient batch ID: 1-D,
   length = micro-batch size, integer, range `[0, num_train_blocks)`, no probe
   ID (probe mask applied only after range checks), and logs each step's IDs
   in `sampled_ids.jsonl`. Tests: end-to-end four-arm loop tests assert no
   probe ID is drawn; `test_validator_rejects_probe_use_and_tampered_summary`
   tampers a sampled ID into a probe block (with matching file hash) and
   `validate_run` raises `RunValidationError: ... probe block used in
   gradient training`.
6. **Independent run validation.** `src/curriculum_lab/evaluation/run_audit.py`
   (`validate_run`) re-reads config, metadata, frozen difficulty/probes,
   sampled IDs, evals, probe losses, sampler stats and final checkpoint, and
   recomputes exposure, intended distributions, curriculum schedule, adaptive
   formula, budget cadence, probe exclusion, resume log consistency and
   provenance hashes. Tested across all four arms, exact checkpoint/resume
   (`easy_to_hard`, `adaptive`), adaptive formula replay, tampered exposure,
   metadata config hash, tokenizer hash, packing fingerprint and probe usage.

## 3. Baseline pilot artifact preserved

`results/pilot_A_seed101_1p5M_initfix/` was not modified or deleted:

- `summary.json` SHA-256:
  `18172288144fd956f94214409ef5530082fafe3c28c466ef944b4d789117a120`
- status `completed`, step 91, tokens seen 1,490,944 of 1,500,000
- final validation loss 4.60366427898407, final test loss 4.616066046059132
- `checkpoints/final.pt` present

No existing run directory (including the earlier `pilot_A_seed101_1p5M`,
benchmark directories or the baseline above) was overwritten by any new code.
All new scripts refuse to write into an existing run directory without an
explicit `--resume` of an incomplete checkpoint; `run_matrix.py` skips
validated completed runs and never overwrites them.

## 4. Protocol status

`docs/experiment_protocol.md` (v1.0) was frozen and committed at `910eb3d`
before any B/C/D run. No comparative result existed at freeze time.
