# Phase 5 pilot report (descriptive only)

- Date: 2026-12-27
- Scope: Phase 5 engineering pilot of the four M4 samplers, seed 101,
  1.5M requested tokens; plus deliberate interrupt/resume equivalence proof.
- This report is **descriptive**. Per protocol v1.0, pilot losses are never
  used to confirm or reject H1-H4.

## 1. Runs and provenance

All runs used the frozen protocol v1.0 overrides: `max_tokens=1,500,000`
(91 steps, 1,490,944 planned tokens, 2,912 block draws), periodic validation
at steps 16/31/46/62/77 on the fixed 1,024-block subset, final full validation
on all 10,558 validation blocks and test on 2,048 test blocks at step 91,
checkpoints every 500,000 tokens (steps 31, 62, final), 128 fixed probe blocks
per bucket, and seed 101 for model init / sampler / RNG.

| Run | Arm | Validated | Git commit (clean) |
| --- | --- | --- | --- |
| `pilot_m4_A_seed101_1p5M` | A random | valid | `737b236` |
| `pilot_m4_B_seed101_1p5M` | B easy-to-hard | valid | `a091e0a` |
| `pilot_m4_C_seed101_1p5M` | C hard-to-easy | valid | `a091e0a` |
| `pilot_m4_D_seed101_1p5M` | D adaptive | valid | `a091e0a` |
| `resume_check/pilot_m4_D_seed101_1p5M` | D resumed from step 45 | valid | `0e261a2` |

`run_matrix.py --phase pilot` reported 4/4 `completed_validated`; each run
also passes `scripts/validate_run.py`. The legacy pre-M4 baseline runs
(`pilot_A_seed101_1p5M*`) are untouched and are not part of these comparisons.

Operational note: the first pilot-matrix launch was interrupted by a host
restart during incomplete run B. Its zero-filled/truncated directory is
preserved in `results/incident_20261227_host_restart/` and is not counted;
B was re-executed fresh under the planned name. The protocol addendum records
the resulting checkpoint/JSONL durability hardening (`a091e0a`) and the
resume-metric fix (`0e261a2`).

## 2. Model behavior (descriptive)

Final validation is full-split cross-entropy (nats/target token) at step 91
(1,490,944 tokens); test is 2,048 blocks. Higher is worse; differences are
arm minus A.

| Arm | Final val | Test | Val PPL | Diff val vs A | Diff test vs A | Best periodic val (step) |
| --- | --- | --- | --- | --- | --- | --- |
| A | 4.619080 | 4.631162 | 101.40 | 0 | 0 | 4.619080 (91, final) |
| B | 4.599022 | 4.610573 | 99.39 | -0.020058 | -0.020589 | 4.599022 (91, final) |
| C | 4.618328 | 4.630530 | 101.32 | -0.000752 | -0.000632 | 4.618328 (91, final) |
| D | 4.618511 | 4.630745 | 101.34 | -0.000569 | -0.000417 | 4.618511 (91, final) |

Validation loss curves (periodic subset 1,024 blocks; final step 91 full
10,558 blocks):

| Step | Tokens | A | B | C | D |
| --- | --- | --- | --- | --- | --- |
| 16 | 262,144 | 6.634646 | 6.575138 | 6.628611 | 6.634646 |
| 31 | 507,904 | 5.512908 | 5.468705 | 5.514109 | 5.512908 |
| 46 | 753,664 | 5.004725 | 4.969198 | 5.003117 | 5.001018 |
| 62 | 1,015,808 | 4.763114 | 4.737717 | 4.760982 | 4.762839 |
| 77 | 1,261,568 | 4.663107 | 4.640972 | 4.662114 | 4.662799 |
| 91 (full val) | 1,490,944 | 4.619080 | 4.599022 | 4.618328 | 4.618511 |

Observations: B (easy-to-hard) is lower than A at every checkpoint and the
gap shrinks over the run (-0.0595 at step 16 to -0.0201 final); C and D stay
within 0.004 nats of A along the periodic curve, with final differences
<0.001 nats. With one seed and 1.5M tokens these are engineering observations
only and carry no hypothesis decision. At step 91 all 12 generations (3
prompts x 4 samples per run) are short, repetitive early-stage text; no
meaningful quality difference is claimed from them.

Difficulty sanity: final probe losses per bucket are ordered easiest
`bucket_00` (~4.23-4.24) to hardest `bucket_09` (~5.08-5.11) for every arm,
and final probe losses are slightly lower for B than A, consistent with its
lower validation loss. Probe sets and SHA-1 are identical across all runs
(`efcbc310b85b8be9ae4f6e8aab548443539c2a8b`).

## 3. Sampler behavior

All arms drew 32 blocks/step with replacement from the same eligible pool
(1,033,770 blocks = 103,377 per bucket); zero probe blocks were drawn
(validator-enforced). Total draws = 2,912 per run.

| Arm | Unique blocks | Never-seen frac (eligible) | Repeat rate | Exposure entropy (nats) | Max exposure | Max/mean exposure | Bucket L1 error | Max bucket error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 2,907 | 0.997188 | 0.001717 | 7.9742 | 2 | 710.0 | 0.0418 | 0.0121 |
| B | 2,907 | 0.997188 | 0.001717 | 7.9742 | 2 | 710.0 | 0.0409 | 0.0122 |
| C | 2,908 | 0.997187 | 0.001374 | 7.9747 | 2 | 710.0 | 0.0448 | 0.0100 |
| D | 2,908 | 0.997187 | 0.001374 | 7.9747 | 2 | 710.0 | 0.0427 | 0.0128 |

The eligible pool (1.03M blocks) is huge relative to 2,912 draws, so
almost no block repeats and max/mean exposure is large by construction
(mean exposure 0.00282, max 2); total draws, unique counts and exposure were
independently recomputed from `sampled_ids.jsonl` by `validate_run`. The
trainer's separate all-train-blocks tracker `summary.exposure_final` agrees
with these totals (same total draws and unique counts). Bucket L1 errors are
within multinomial draw noise for 2,912 draws (per-bucket SE ~0.0056).

Intended vs actual time-averaged bucket distributions (columns are
`bucket_00` easiest ... `bucket_09` hardest):

- A intended and actual: uniform 0.1 intended; actual
  `0.0958, 0.0955, 0.1047, 0.0999, 0.1013, 0.0879, 0.1010, 0.1044, 0.1092, 0.1003`.
- B intended `0.1279, 0.1091, 0.0958, 0.0871, 0.0828, 0.0826, 0.0865, 0.0947, 0.1076, 0.1258`;
  actual
  `0.1243, 0.1078, 0.0962, 0.0862, 0.0879, 0.0704, 0.0841, 0.0986, 0.1140, 0.1305`.
- C intended `0.1258, 0.1076, 0.0947, 0.0865, 0.0826, 0.0828, 0.0871, 0.0958, 0.1091, 0.1279`;
  actual
  `0.1205, 0.1016, 0.1006, 0.0862, 0.0838, 0.0728, 0.0883, 0.1013, 0.1178, 0.1271`.
- D intended `0.1059, 0.1039, 0.1030, 0.1014, 0.1010, 0.0997, 0.0988, 0.0975, 0.0962, 0.0927`;
  actual
  `0.1010, 0.1003, 0.1095, 0.1020, 0.1010, 0.0869, 0.1003, 0.1041, 0.0982, 0.0968`.

Static schedules (B and C): `lambda = draws_returned / 2,912` equaled
0.1758, 0.3407, 0.5055, 0.6813, 0.8462 and 1.0 at the six evaluations.
B moved from near `p_easy` (step 16 current dist 0.1895 on `bucket_00`,
0.0642 on `bucket_09`) to `p_hard` (step 91: 0.0302 on `bucket_00`, 0.2235
on `bucket_09`); C ran the exact reverse (step 16 0.0642/0.1895, step 91
0.2235/0.0302). Endpoints match the frozen protocol table; midpoint step 46
B and C both use the same symmetric midpoint distribution (0.1258/0.1279 at
the ends, 0.0826/0.0828 middle) reached from opposite directions.

Adaptive (D):

- Step 16 evaluation is `kind: baseline`, stores probe losses only, keeps
  uniform. D's sampled IDs match A for the first 31 steps exactly (paired
  shared stream), and step 16/31 validation losses equal A's.
- Five probe updates occurred (steps 31, 46, 62, 77, 91); no fallback trigger
  and no invalid/missing probe loss. Update at step 91 affects no further
  drawn batch.
- Probe loss fell from step 16 to 91: `bucket_00` 6.4710 -> 4.2370;
  `bucket_09` 6.8454 -> 5.1082. Because easier buckets fell slightly more in
  absolute NLL, positive smoothed progress was slightly larger for easier
  buckets: at step 31 smoothed 0.6162 (`bucket_00`) vs 0.4910 (`bucket_09`);
  at step 91 0.1598 vs 0.1248.
- After normalization and 20% uniform mixing, the adaptive distribution
  tilted only slightly toward easier buckets: final update distribution
  0.1086 on `bucket_00`, 0.0981 on `bucket_03`, 0.0893 on `bucket_09`
  (min 0.0893, max 0.1086); earlier updates were similar. The floor/cap
  projection never bound. This small tilt is consistent with D's near-A
  validation loss at this budget.

## 4. Compute and engineering behavior

All runs used the same 10,104,960-parameter model, fp16 autocast, micro-batch
32 x 512 = 16,384 tokens/step, same optimizer/schedule, RTX 2070 Super 8 GB.

| Arm | Wall (s) | Train (s) | Eval+probe (s) | Tokens/s overall | Peak VRAM (MB) | Peak RSS (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| A | 65.1 | 14.9 | 49.9 | 22,892 | 4,457 | 1,380 |
| B | 115.0 | 51.9 | 51.0 | 12,966 | 4,457 | 1,384 |
| C | 101.6 | 51.4 | 49.5 | 14,679 | 4,457 | 1,384 |
| D | 89.0 | 30.0 | 48.9 | 16,755 | 4,457 | 1,393 |

Steady-state training step time (quiet windows) was ~0.147 s for A and
~0.148-0.160 s for B/C/D, ~100-111k tok/s; all runs kept the same GPU
compute/data path. Some 10-step windows in B/C/D were much slower (up to
~0.80-0.83 s/step averaged over a window) due to host/IO contention around
the post-hardening run period; pilot A ran before that period and shows no
such spikes. Eval+probe time was symmetric (~49-51 s for 6 evals; final full
validation ~16 s plus test/probes). Wall/train differences are therefore
not algorithmic: they reflect duplicate-checkpoint fsync/IO activity added
after the incident (`a091e0a`) and variable host contention. Observed
checkpoint saves took roughly 5-15 s each for the 131.5 MB files on local
disk (e.g., B's train time includes ~35 s across three saves), whereas
pilot A was written before the fsync hardening. Peak VRAM was identical
(4,457 MB); RSS stayed ~1.38-1.39 GB. No OOM, NaN, or sampler-validation
failure occurred.

## 5. Deliberate interrupt/resume proof

Protocol requirement: an adaptive pilot run interrupted mid-training and
resumed to completion must be exactly equivalent to an uninterrupted run.

- First attempt (`results/resume_check_attempt1/`): stopped after step 45
  (`--stop-after-steps 45`, saving checkpoint step 45), resumed through
  `run_matrix.py --phase pilot_resume` in a separate results directory under
  the same run name, validated. `compare_runs.py --require-config-equal`
  matched all state/log/file checks except `metrics.jsonl` step 50
  `train_loss` (5.04538 vs 4.97808), caused by the logging-interval
  accumulator not being saved in the checkpoint. Preserved as evidence of a
  real bug found by the proof.
- Fix: commit `0e261a2` persists/restores interval accumulators; aligned
  before main. Re-ran the proof from scratch in a clean `results/resume_check/`
  directory:
  1. `run_experiment.py --config configs/arm_d_adaptive.yaml --run-name
     pilot_m4_D_seed101_1p5M --results-dir results/resume_check ... 
     --stop-after-steps 45` -> `status: interrupted`, checkpoint
     `step_0000045.pt`.
  2. `run_matrix.py --phase pilot_resume --prefix pilot_m4 --seeds 101 --arms
     D --results-dir results/resume_check ...` -> `resumed_completed_validated`
     from `step_0000045.pt`.
  3. `compare_runs.py --run-a results/pilot_m4_D_seed101_1p5M --run-b
     results/resume_check/pilot_m4_D_seed101_1p5M --require-config-equal` ->
     **`equal: true` on all 12 checks**: model_state, optimizer_state,
     scaler_state, sampler_state, tracker_state, rng_state, step_tokens,
     sampled_ids_file, validation_evals, metrics, summary_metrics,
     full_config. Final val/test losses match exactly (4.6185106861701986 /
     4.630744822323322) as do sampled-ID hash and all validation evals.
  (Wall/train timing statistics differ slightly as expected for a different
  process/IO history; timing is not part of scientific equivalence.)

All pilot deliverables are complete: four validated pilot runs, per-arm
model/sampler/compute observations, and an exact interrupted-vs-resumed proof
on the adaptive arm.
