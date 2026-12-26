# Experiment protocol (frozen before comparative runs)

- Version: 1.0 (frozen 2026-12-27)
- Project: `curriculum-lm-lab`
- Status: this document is written and committed **before** any run of arms
  B (easy-to-hard), C (hard-to-easy) or D (adaptive). Only the legacy shuffled
  baseline pilot and the Stage 4 reference-model/difficulty artifacts exist at
  freeze time.
- Rule: hypotheses, arm definitions, metrics, thresholds and analysis rules
  below are frozen. The pilot (one seed, 1.5M tokens) is for engineering
  checks, timing, exposure behavior and variance estimation only; its losses
  are never used to confirm or reject H1-H4. Any change to the main
  experiment must be recorded in a dated, committed addendum written before
  the main runs start (`docs/experiment_protocol_addendum.md`). An addendum
  must not rewrite hypotheses, the primary metric, arm definitions, seeds,
  budget or thresholds based on main-run outcomes.

## 1. Research question

With the model architecture, dataset, tokenizer, token budget and compute
fixed, does changing **which training examples a language model sees earlier
or more often** improve final language-modeling quality or learning
efficiency?

The only difference between arms is the sampler. Every arm uses the same
training loop (`src/curriculum_lab/training/train.py`), the same model
configuration, the same data, the same tokenizer, the same optimizer and
schedule, the same token budget and the same evaluation code.

## 2. Fixed factors

| Factor | Frozen value |
| --- | --- |
| Dataset | TinyStories, revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`, licence CDLA-Sharing-1.0 |
| Splits | Train 1,035,050 blocks; validation 10,558 blocks; test 10,477 blocks (each block 513 tokens = 512 inputs + 1 target-shift) |
| Tokenizer | Byte-level BPE, vocab 8,000, `<|eos|>` = 0, trained on train split only; SHA-256 `19cd7037df5af1bc487dc976394485d02e5fd0cc52be484481ca9b698c780d53` |
| Model | Decoder-only Transformer, 6 layers, 5 heads x 64, hidden 320, MLP 1,280, context 512, vocab 8,000, pre-LayerNorm, GELU-tanh, learned positions, no bias, dropout 0, tied input/output embeddings; 10,104,960 parameters |
| Initialization | `gpt2_normal`, std 0.02, residual projections scaled by 1/sqrt(2 x 6); `model_init_seed` defaults to run seed, so all four arms of one seed start from identical weights |
| Optimizer | AdamW, lr 3e-4, betas (0.9, 0.95), eps 1e-8, weight decay 0.1 on 2-D weights, grad clip 1.0 |
| LR schedule | Cosine decay to 10% of peak lr, 3% linear warmup; horizon = total optimizer steps of the run |
| Batch | Micro-batch 32 blocks x grad accumulation 1 x 512 tokens = 16,384 input tokens per step (32 block draws per step) |
| Precision / device | fp16 mixed precision on CUDA (RTX 2070 Super 8 GB), fp32 fallback on CPU |
| Training data | All arms draw only from the eligible pool: the 1,035,050 train blocks minus the 1,280 fixed probe blocks = **1,033,770 eligible blocks** (103,377 per bucket) |
| Evaluation | Periodic validation on a fixed strided subset of 1,024 validation blocks (524,288 scored targets); final validation on all 10,558 validation blocks (5,405,696 scored targets); final test on all 10,477 test blocks (5,364,224 scored targets) |
| Code provenance | Git commit and dirty flag, config/model/dataset/tokenizer/difficulty file hashes recorded in `run_metadata.json` for every run |

Validation and test splits are never used for training, difficulty scoring,
probe selection or sampler updates.

## 3. Difficulty buckets and fixed probes

Frozen artifacts in `artifacts/difficulty_scores/` (Stage 4):

- Story difficulty: mean next-token NLL per target token under the frozen
  1.68M-parameter reference model trained on 4,096 fixed train blocks.
- Block difficulty: target-token-weighted mean of story scores over the 512
  targets `block[1:]` (position 0 of a block has weight 0). Weights sum to 512
  for every block in every split.
- Buckets: 10 equal-count buckets of 103,505 train blocks each, sorted by
  (block difficulty, block index). `bucket_00` is the easiest (mean block
  difficulty 3.363), `bucket_09` the hardest (4.229).
- Probe sets: exactly 128 train blocks per bucket (1,280 total), selected by
  `select_probe_sets` with fixed probe seed **9001**, independent of the run
  seed, from each bucket. Probes are fixed across every arm and every run.
- Frozen fingerprints: candidate buckets SHA-1
  `6a427de930b47f581a26f9e87ae4dc1578ce1625`; probe sets SHA-1
  `efcbc310b85b8be9ae4f6e8aab548443539c2a8b`. The loader verifies file
  SHA-256 hashes, both fingerprints, integer arrays, a complete disjoint
  partition of all train blocks, probe membership in the block's own bucket,
  disjointness, and equality with re-selection using probe seed 9001.

Probe rules (enforced independently by the shared loop and re-checked by the
run validator):

1. Probes are train blocks only and never enter any gradient batch. Every
   gradient batch is shape/range-checked before probe-mask indexing, and any
   probe ID aborts the run.
2. Probe sets are frozen and identical for all arms. All four arms use the
   same eligible pool (train blocks minus probes).
3. At every evaluation (periodic and final) the shared loop evaluates the
   fixed probe sets with the same `evaluate()` as validation (eval mode, no
   grad, fixed block order, mean NLL per target token over 128 x 512 = 65,536
   targets per bucket) and logs the per-bucket probe losses. Every arm pays
   the same probe-evaluation cost; only arm D feeds the losses back into its
   sampler.

## 4. Arms (the only difference: `sampler` config)

All four samplers share `BucketSamplerBase`/`Sampler`: same eligible pool,
same probe exclusion, same per-bucket multinomial-then-uniform-within-bucket
draw with replacement, same within-batch shuffle, same exposure accounting,
same checkpoint state contract and the same NumPy `Generator` seeded with the
run seed. For each batch of 32 draws, a sampler provides bucket probabilities
`p`; the sampler draws `multinomial(32, p)` block counts, draws block IDs
uniformly with replacement from the eligible blocks of each bucket, shuffles
the 32 IDs and records the draw. Because all buckets have equal eligible
counts (103,377), the uniform distribution over eligible blocks is exactly
`(0.1, ..., 0.1)` over buckets.

Endpoint distributions for curricula (10 buckets, `kappa = 2.0`,
`probability_floor = 0.02`, `probability_cap = 0.25`):
`w_r = exp(-2 r / 9)` for rank `r = 0..9`, normalised, then projected onto
`[0.02, 0.25]`; `p_easy` puts the most mass on `bucket_00`; `p_hard` is
`p_easy` reversed. The projection does not bind at these values (max 0.2235 <
0.25, min 0.0302 > 0.02).

| Bucket | `p_easy` | `p_hard` |
| --- | --- | --- |
| `bucket_00` (easiest) | 0.223481 | 0.030245 |
| `bucket_01` | 0.178949 | 0.037771 |
| `bucket_02` | 0.143291 | 0.047171 |
| `bucket_03` | 0.114739 | 0.058909 |
| `bucket_04` | 0.091876 | 0.073568 |
| `bucket_05` | 0.073568 | 0.091876 |
| `bucket_06` | 0.058909 | 0.114739 |
| `bucket_07` | 0.047171 | 0.143291 |
| `bucket_08` | 0.037771 | 0.178949 |
| `bucket_09` (hardest) | 0.030245 | 0.223481 |

### Arm A - Uniform random baseline (`sampler.type: random`)

- Bucket probabilities are always the uniform eligible distribution
  (0.1 per bucket); equivalently every eligible train block is equally likely
  on every draw.
- IID draws with replacement, 32 per optimizer step. No curriculum, no
  feedback from the model.
- Config: `configs/arm_a_random.yaml`.

### Arm B - Easy-to-hard (`sampler.type: easy_to_hard`)

- `p(lambda) = (1 - lambda) * p_easy + lambda * p_hard`.
- `lambda = examples_returned / total_draws_planned`, clamped to `[0, 1]`,
  computed once per batch from the sampler's own draw counter;
  `total_draws_planned = total_steps * 32`.
- At main budget (1,525 steps = 48,800 draws) the first batch is exactly
  `p_easy` (`lambda = 0`), the last batch uses `lambda = 1524/1525 = 0.99934`,
  and the average intended bucket distribution over all draws is
  `(1 - 0.499672) * p_easy + 0.499672 * p_hard`.
- `kappa = 2.0`, floor 0.02, cap 0.25, schedule `linear`.
- Config: `configs/arm_b_easy_to_hard.yaml`.

### Arm C - Hard-to-easy (`sampler.type: hard_to_easy`)

- Same schedule shape, `kappa`, floor, cap and sampler mechanics as B, with
  endpoints reversed: `p(lambda) = (1 - lambda) * p_hard + lambda * p_easy`.
- The pair B/C isolates the direction of the same curriculum.
- Config: `configs/arm_c_hard_to_easy.yaml`.

### Arm D - Adaptive learning-progress (`sampler.type: adaptive`)

- Bucket probabilities start uniform over eligible blocks.
- At each evaluation the loop supplies probe losses `L_i(t)` (mean NLL on the
  fixed 128 probe blocks of bucket `i` at tokens seen `t`). The sampler never
  reads model internals or training batches.
- First evaluation records baseline probe losses only and keeps the uniform
  distribution (`kind: baseline`, no update).
- At each later evaluation:
  - raw progress `P_i(t) = L_i(t_prev) - L_i(t)` (positive means the probe loss
    fell, i.e. progress on bucket `i`; `t_prev` is the previous evaluation);
  - smoothed progress `S_i(t) = beta * S_i(t-1) + (1 - beta) * P_i(t)` with
    `beta = 0.5`, `S_i(0) = 0`;
  - progress weights `w_i = max(S_i(t), 0)`; `p_progress = w / sum(w)`, or
    uniform if no bucket has positive smoothed progress (all zero, all
    negative, or non-finite);
  - uniform mixture `p_mix = (1 - alpha) * p_progress + alpha * uniform` with
    `alpha = 0.2`;
  - floor/cap projection `p_new = apply_floor_cap(p_mix, 0.02, 0.25)` (simplex
    projection with feasibility check `K*floor <= 1 <= K*cap`).
- Numerical guards: overflow to +/-inf in progress is clamped to +/-1e6 after
  `nan_to_num`; any missing bucket key, non-numeric, bool, non-finite or
  negative probe loss raises `ValueError` and fails the run.
- The new distribution is frozen between evaluations and applies to every
  batch after the evaluation (including at the final evaluation, whose update
  affects no further training draws).
- Config: `configs/arm_d_adaptive.yaml`.

## 5. Pilot protocol (engineering, non-confirmatory)

- Runs: arms A, B, C, D, seed 101, `max_tokens = 1,500,000` (91 steps,
  1,490,944 tokens), run names `pilot_m4_<arm>_seed101_1p5M`.
- Overrides identical for all arms: `eval_interval_tokens = 250000`,
  `checkpoint_interval_tokens = 500000`, `max_val_blocks = 1024`,
  `max_test_blocks = 2048`, final validation on all validation blocks.
  Periodic evals at steps 16, 31, 46, 62, 77; final validation + test at step
  91.
- Executed through `scripts/run_matrix.py --phase pilot --prefix pilot_m4`
  which runs each job through `scripts/run_experiment.py`, validates every
  completed run independently with `validate_run`, never overwrites a
  completed run, and never counts a failed run as complete.
- Deliberate interrupt/resume proof: one adaptive run with the pilot
  overrides is stopped after step 45 (`--stop-after-steps 45`, saving a
  resumable checkpoint at step 45), resumed from that checkpoint via the
  matrix's incomplete-run path to completion in a separate results directory
  under the same run name, validated, and compared byte/state-exact against
  the uninterrupted pilot run D with `scripts/compare_runs.py
  --require-config-equal` (model, optimizer, scaler, sampler state, exposure
  tracker, RNG, sampled IDs, logs, metrics, summary).
- The pilot report records per-arm model behavior (loss curves, final
  validation/test loss, generations), sampler behavior (exposure, actual vs
  intended bucket distributions, adaptive probe-loss/progress updates), and
  compute behavior (wall/train/eval time, throughput, VRAM, peak RSS), plus
  the resume comparison. Pilot losses are descriptive only: no H1-H4 claim is
  made from them.

## 6. Confirmatory experiment (main)

- Arms A, B, C, D x seeds **101, 202, 303** = 12 runs (paired by seed: same
  initial weights, same data order seed, same budget).
- `max_tokens = 25,000,000`; 1,525 optimizer steps; 24,985,600 planned tokens
  (99.94% of budget); 48,800 block draws per run.
- Periodic validation every 1,000,000 tokens on the fixed 1,024-block subset:
  24 periodic evaluations (steps 62, 123, ..., 1465; tokens 1,015,808 to
  24,002,560), plus final full validation (10,558 blocks) and full test
  (10,477 blocks) at step 1525 (24,985,600 tokens).
- Checkpoints every 5,000,000 tokens (`keep_last: 3`) plus `final.pt`.
- Run names `main_<arm>_seed<seed>_25M`; executed through
  `scripts/run_matrix.py --phase main`, which skips only independently
  validated completed runs, resumes incomplete runs that have a checkpoint,
  and records failures without counting them complete. A failed or invalid
  run is investigated and, if rerun, gets a new run name; completed run
  directories are never modified or overwritten.
- All runs in a seed group share the same initial weights and the same code
  commit; the report states the commit recorded in each run's
  `run_metadata.json`.

## 7. Metrics

**Primary metric (H1-H3):** final validation cross-entropy in nats per target
token on the full validation split (all 10,558 blocks, 5,405,696 targets),
from the final evaluation at step 1525 (`summary.json:final_validation_loss`,
identical to the final validation record in `evals.jsonl`).

**Secondary metrics:**

- Final test cross-entropy on the full test split (10,477 blocks).
- Periodic validation curve: loss at each of the 24 periodic evaluations on
  the fixed 1,024-block subset; time-averaged periodic validation loss
  (mean of the 24 periodic losses, tokens 1.016M-24.003M) for H4.
- Best periodic validation loss and its step.
- Training loss at fixed token checkpoints from `metrics.jsonl`.
- Sampler exposure audit per run, recomputed independently by `validate_run`
  from `sampled_ids.jsonl`: total draws, draws per bucket, unique blocks
  sampled, repeat rate, never-seen fraction, exposure entropy, max/mean/max-
  to-mean exposure, actual vs intended bucket distributions (L1 and per-bucket
  absolute errors), and for D the probe-loss/progress/update trace.
- Probe losses per bucket at every evaluation (all arms).
- Compute: wall time, train time, eval time, tokens/s overall, peak VRAM,
  peak RSS.
- Qualitative: generated samples for the two fixed prompts at each eval.

## 8. Hypotheses and decision rules

For seed `s` and arm `X`, let `L_X(s)` be the primary metric and
`L_A(s)` the baseline value. The paired improvement is
`I_X(s) = L_A(s) - L_X(s)` (positive = arm X has lower cross-entropy, i.e.
better). There are n = 3 paired seeds per contrast.

- **H1 (easy-to-hard):** arm B improves final validation cross-entropy over
  arm A (`I_BA > 0`).
- **H2 (hard-to-easy):** arm C improves final validation cross-entropy over
  arm A (`I_CA > 0`).
- **H3 (adaptive):** arm D improves final validation cross-entropy over arm
  A (`I_DA > 0`).
- **H4 (learning efficiency):** arms B/C/D reach lower validation loss
  earlier than A at matched token budgets, operationalised as paired
  improvement in the time-averaged periodic validation loss over the 24
  periodic evaluations on the fixed 1,024-block subset
  (`I^curve_X(s) = C_A(s) - C_X(s) > 0`), evaluated for each of B, C, D.
- **H0 (null):** no arm differs from uniform random sampling by at least the
  practical threshold in the hypothesised direction.
- Exploratory contrast: B vs C paired (`L_B(s) - L_C(s)`) describes whether
  curriculum direction matters; it is not part of H1-H3 and is reported as
  exploratory.

**Practical-significance threshold:** **0.02 nats per target token** in mean
paired improvement of final validation cross-entropy (about 2.0% lower
perplexity, `exp(0.02) - 1 = 2.02%`). The same threshold applies to H4 on the
time-averaged periodic validation loss. Rationale: differences smaller than
0.02 nats are not treated as a practically meaningful language-modeling gain
at this scale; a larger threshold (e.g. 0.05 nats) risks calling only large
effects meaningful, a smaller one (0.01) would treat trivially small shifts
as practical.

**Decision rule per hypothesis (X vs A):**

- **Supported:** mean paired improvement >= 0.02 nats, all 3 paired seeds
  improve (`I_X(s) > 0` for every seed), and the two-sided paired t-test
  p < 0.05 (with df = 2, critical |t| = 4.303).
- **Suggestive:** all 3 seeds improve and mean improvement > 0, but either
  the mean is below 0.02 nats or p >= 0.05.
- **Not supported:** fewer than 3 seeds improve or mean improvement <= 0
  without reaching the contrary criterion.
- **Contrary:** mean paired improvement <= -0.02 nats with all 3 seeds worse.

**Statistics to report for every contrast:** per-seed `L_A`, `L_X`, paired
differences `I_X(s)`, mean paired improvement, sample SD (n-1), min/max,
two-sided paired t-test t and p, 95% t confidence interval (df = 2, critical
t = 4.303), number of seeds improving (k/3), and exact two-sided sign-test p
(minimum 0.25 with 3 paired seeds). Because n = 3 is low-powered, results are
interpreted primarily through effect size, consistency and interval
estimates; p-values are reported but treated as exploratory, and no claim of
broad statistical significance or novelty is made. All arms and all
hypotheses are reported regardless of outcome; no seed or metric is dropped
after seeing results.

## 9. Provenance, integrity and deviations

- Every run is validated by `curriculum_lab.evaluation.run_audit.validate_run`
  before being counted complete: config and metadata hashes, dataset/
  tokenizer/difficulty file hashes, frozen fingerprints, sampled-ID log
  (every step, ID range, probe exclusion, exact draw count), periodic and
  final validation records, test record, generations, probe losses, exposure
  recomputation, curriculum/adaptive probability replay, adaptive formula
  replay from probe losses, budget arithmetic, log truncation/resume
  consistency and final checkpoint state (model/optimizer/sampler/exposure/
  RNG log).
- Failed runs are recorded in matrix reports and excluded from all analyses;
  they are never counted as completed. A run is complete only when
  `summary.json` says `status: completed` and independent validation passes.
- Deviations from this protocol (bugs, invalid runs, environment changes,
  reruns) are listed in the final report with timestamps and reasons.

## 10. Analysis outputs

- `results/matrix_pilot.json`, `results/matrix_main.json`: job statuses and
  validation reports.
- `docs/pilot_report.md`: Phase 5 pilot report and interrupt/resume proof.
- `docs/main_experiment_report.md`: main matrix results, per-seed paired
  analysis, hypothesis decisions, exposure/adaptive audit summaries, compute,
  limitations and deviations.
- `README.md` and `RESULTS.md` updated with final numbers.
