# curriculum-lm-lab

Phase One research environment: can a language model learn better with the same
architecture, data and token budget, only by changing the order of examples?

Status: **Stages 1–9 (roadmap Parts I–V) complete.** The frozen 12-run main
experiment (`main_{A,B,C,D}_seed{101,202,303}_25M`) ran at clean commit
`5ce272b`, validated 12/12, and is analyzed reproducibly in `analysis/`.
Headline: no hypothesis met the pre-registered “Supported” criterion; easy-to-hard
(B) was small, seed-consistent and **Suggestive** on the primary and
time-averaged endpoints below the 0.02-nat practical threshold; hard-to-easy
(C) was consistently slightly worse (**Not supported**); the adaptive rule
(D) stayed nearly uniform and was null (**Not supported**). See
[`docs/main_experiment_report.md`](docs/main_experiment_report.md) and
[`RESULTS.md`](RESULTS.md). Follow-up mechanism/control experiments (Parts
VI–XI) are not started; each requires a predeclared protocol.

## Main experiment at a glance

- Protocol: frozen v1.0 (`docs/experiment_protocol.md`) + pre-main engineering
  addendum; 10,104,960-parameter model, TinyStories, 8k tokenizer, 25M budget
  (1,525 steps, 24,985,600 tokens = 48,800 draws = 4.7% of one train pass),
  3 seeds × 4 arms = 12 runs.
- Primary endpoint: final full-validation loss on 10,558 blocks (lower is
  better); secondary: full test on 10,477 blocks; H4: mean of 24 periodic
  1,024-block validation losses.
- Result (mean paired improvement vs uniform A; positive = lower loss):

| Hypothesis / contrast | Mean improvement (nats) | 95% t CI | p (df=2) | Seeds improved | Decision |
| --- | ---: | --- | ---: | ---: | --- |
| H1 final val, B − A | **+0.010209** | [−0.000305, +0.020724] | 0.0528 | 3/3 | **Suggestive** |
| H2 final val, C − A | −0.006454 | [−0.012270, −0.000639] | 0.0412 | 0/3 | Not supported |
| H3 final val, D − A | +0.001286 | [−0.002788, +0.005360] | 0.3072 | 2/3 | Not supported |
| H4 periodic, B − A | **+0.011496** | [+0.001675, +0.021317] | 0.0372 | 3/3 | **Suggestive** |
| H4 periodic, C − A | −0.010685 | [−0.018034, −0.003335] | 0.0246 | 0/3 | Not supported |
| H4 periodic, D − A | +0.000222 | [−0.003425, +0.003870] | 0.8176 | 2/3 | Not supported |

Supported requires mean ≥ 0.02 nats, all 3 seeds improved and p < 0.05; n = 3
so all p-values/CIs are low-powered/exploratory. Exploratory B vs C: B was
lower on primary by 0.016664 nats (p = 0.0269, 3/3), periodic by 0.022181
(p = 0.0062, 3/3) and test by 0.016992 (p = 0.0281, 3/3).
- Artifacts: [`results/analysis_main.json`](results/analysis_main.json),
  [`results/analysis_main/summary_tables.md`](results/analysis_main/summary_tables.md),
  17 CSV tables in `results/analysis_main/`, and 12 figures + manifest in
  `results/figures/`. Raw run directories/checkpoints remain local and
  gitignored (~527 MB per run).

## Layout

```plaintext
configs/     model.yaml training.yaml data.yaml arm_{a_random,b_easy_to_hard,c_hard_to_easy,d_adaptive}.yaml
data/        raw/ processed/ manifests/   (large files, not in git)
artifacts/   tokenizers/ reference_model/ difficulty_scores/ checkpoints/ (not in git)
src/curriculum_lab/
  config.py
  data/      download.py preprocess.py tokenize.py pack.py difficulty.py scoring.py
  model/     attention.py transformer.py
  samplers/  base.py random.py shuffled.py bucket.py curriculum.py easy_to_hard.py hard_to_easy.py
             adaptive.py probabilities.py exposure.py probes.py
  training/  train.py optimizer.py scheduler.py checkpoint.py
  evaluation/ validation.py generation.py metrics.py run_audit.py
analysis/    load_results.py validate_results.py statistics.py metrics.py comparisons.py
             exposure_analysis.py adaptive_analysis.py plots.py report.py
scripts/     prepare_data.py run_pilot.py train_reference.py score_difficulty.py
             run_experiment.py run_matrix.py validate_run.py verify_phase0.py verify_stage4.py
docs/        experiment_protocol.md experiment_protocol_addendum.md pilot_report.md
             main_experiment_report.md phase0_verification.md
tests/       unit/integration tests incl. synthetic-fixture tests for analysis/
results/     raw run directories (gitignored) + selected validated main analysis outputs/figures
```

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
.venv/Scripts/python -m pip install -r requirements.txt
```

## Stage 1: data pipeline

Prepared data (manifests in `data/manifests/`):

| Split | Stories | Tokens | Blocks (513 tokens) |
| ----- | ------- | ------ | ------------------- |
| train | 2,690,294 | 530,980,901 | 1,035,050 |
| validation | 27,630 | 5,416,343 | 10,558 |
| test | 27,200 | 5,375,045 | 10,477 |

Dataset revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`, license
CDLA-Sharing-1.0. Raw file SHA-256: train `6418d412de72...`, valid
`6874bae9a4c1...`. Removed: 205 empty records and 1 exact duplicate in train,
1 empty record in validation.

```bash
.venv/Scripts/python scripts/prepare_data.py
```

Steps, each recorded in `data/manifests/`:

1. `download.py` - fetches `TinyStoriesV2-GPT4-train.txt` and `-valid.txt` at the
   pinned revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` (license
   CDLA-Sharing-1.0) and stores file sizes and SHA-256.
2. `preprocess.py` - splits on `<|endoftext|>`, removes empty records, removes
   exact duplicates (reported), assigns stable IDs `ts-<split>-<sha1(text)[:16]>`,
   preserves the story text. The official validation file is the validation set.
   TinyStories has no official test file, so a hash-based 1% of the training
   stories is carved out as the test set (`split.test_fraction`). Test and
   validation stories are never used for training or difficulty calibration.
3. `tokenize.py` - trains one byte-level BPE tokenizer (vocab 8,000, special
   token `<|eos|>`) on the training split only, then tokenizes each story
   independently followed by the EOS token into a flat `uint16` stream with a
   story-offset index.
4. `pack.py` - concatenates the token streams and cuts fixed blocks of
   `context_length + 1 = 513` tokens. Block `i` gives inputs `block[:-1]` and
   targets `block[1:]`. The training unit is one block (`<split>-blk-<index>`).
   A block-to-story map is saved for later difficulty aggregation.

## Stage 2: Transformer

`GPT` in `src/curriculum_lab/model/transformer.py`: decoder-only, pre-LayerNorm,
GELU (tanh approximation), learned positional embeddings, tied input/output
embeddings, 6 layers, 5 heads x 64 head dim, hidden 320, MLP 1280, context 512,
vocab 8,000. Parameter count is measured at run start: 10,104,960. Each unique
parameter tensor is initialized once; the tied input/output matrix is not
initialized twice.

`CausalSelfAttention` applies an additive mask to every position `j > i`.
Tests verify that changing future tokens does not change earlier logits.

## Stage 3: baseline training

```bash
.venv/Scripts/python scripts/run_pilot.py --run-name A_seed101_pilot --max-tokens 1500000
```

- Shared loop: `training/train.py`. The loop asks the sampler for example IDs
  (`sampler.next_ids(n)`); there is no per-arm code in the loop.
- Optimizer AdamW (lr 3e-4, betas 0.9/0.95, weight decay 0.1 on 2-D weights),
  grad clip 1.0, cosine schedule with 3% linear warmup, fp16 mixed precision on
  CUDA, microbatch x gradient accumulation, context 512.
- Model init is seeded separately (`model_init_seed` defaults to `seed`) so all
  arms in one seed group start from identical weights.
- Each run writes `results/<run_name>/`: `run_config.yaml`, `environment.json`,
  `model_info.json`, `train.log`, `metrics.jsonl`, `evals.jsonl`,
  `sampler_stats.jsonl`, `generations.jsonl`, `summary.json`, and
  `checkpoints/*.pt` (model, optimizer, scaler, sampler, exposure counts, RNG).
- Resume: `python scripts/run_pilot.py --run-name <same> --resume results/<same>/checkpoints/<file>.pt`.
  The test suite checks that resume matches an uninterrupted run exactly.
- Budget: `max_tokens` must cover at least one full step. Training uses
  `floor(max_tokens / tokens_per_step)` steps. `summary.json` records requested
  tokens, planned tokens, actual `tokens_seen`, unused budget tokens and
  utilization. Resume rejects a checkpoint with a different `total_steps`.

## Rules settled before Stage 4

- **Block difficulty:** a block's 513 tokens give 512 targets (`block[1:]`).
  Block difficulty is the target-token-weighted average of the story scores
  for the stories that own those 512 target positions. Block position 0 has
  weight 0. `data/difficulty.py` builds these weights from the saved block-to-
  story map; weights sum to 512 for every block (checked on all splits).
- **Adaptive sampler interface:** `Sampler.probe_sets()` returns train-only
  probe block IDs per difficulty bucket (or `None`). The shared loop evaluates
  them after each periodic eval and passes `probe_losses` (bucket -> mean NLL)
  to `on_eval(step, tokens_seen, probe_losses=...)`. Losses are logged in
  `sampler_stats.jsonl`. The sampler never reads model or loop internals.
- **Probe rules (enforced by the loop):**
  - Probe blocks come from the training split only. Out-of-range IDs fail.
  - Probe sets are fixed: the shared config has `probe.seed` (9001) and
    `probe.blocks_per_bucket` (128). `samplers.probes.select_probe_sets` picks
    probe blocks with that seed and frozen difficulty buckets, not the run
    seed. The sampler must report the same seed, count and a fingerprint of
    the candidate bucket map (`bucket_map_fingerprint`) in `probe_info()`; the
    loop checks these and saves both SHA-1s (candidate buckets and selected
    probes) in checkpoints, logs and summary. Resume rejects a change in
    either fingerprint or in the probe seed. `bucket_map_fingerprint`
    validates the map before hashing: non-empty bucket names, one-dimensional
    integer IDs, IDs in the training split, no duplicates in a bucket, and no
    block in two buckets. The loop also checks that the reported fingerprints
    are 40-character lowercase hex SHA-1 strings.
  - Probe blocks are never used for gradient updates: every training batch is
    checked. Shape (1-D, length = micro_batch_size) and range (0 to number of
    train blocks - 1) are checked before the probe mask is indexed, so
    negative IDs cannot get around probe protection.
  - Buckets are disjoint and each must have exactly `probe.blocks_per_bucket`
    blocks: at least `evaluation.min_probe_blocks_per_bucket` (default 128),
    i.e. 65,536 scored tokens per bucket.
  - Probe loss uses the same `evaluate()` as validation: eval mode (dropout
    off), no grad, fixed block order, float32 cross-entropy summed over tokens.

## Stage 4: reference model and difficulty scores

```bash
.venv/Scripts/python scripts/train_reference.py
.venv/Scripts/python scripts/score_difficulty.py
.venv/Scripts/python scripts/verify_stage4.py
```

- Reference model (`configs/reference_model.yaml`, `artifacts/reference_model/`):
  3 layers, 4 heads, hidden 128, MLP 512, context 512, 1,681,152 parameters.
  It trains on 4,096 fixed train-split blocks (calibration seed 4242) for
  9,994,240 tokens (305 steps, 32 s, final train loss 3.73) and is then
  frozen. Validation and test data are never used. It is not one of the four
  arms.
- Story score: mean next-token NLL per scored token under the frozen
  reference model. Each story is scored alone with windows of at most 512
  targets (EOS is a target; windows never cross a story boundary). All
  2,690,294 train stories were scored (528,290,607 targets, 24.4 min on the
  8 GB GPU). Mean score 3.706, std 0.429, range 1.51 to 9.94.
- Block difficulty: target-token-weighted mean story score over `block[1:]`
  using the block-to-story map. Weights sum to 512 for all 1,035,050 blocks.
  Mean 3.748, std 0.249, range 2.92 to 7.64.
- Difficulty buckets: 10 equal-count buckets of 103,505 train blocks each,
  sorted by (block difficulty, block index). `bucket_00` is the easiest (mean
  block difficulty 3.363); `bucket_09` is the hardest (4.229).
- Frozen outputs in `artifacts/difficulty_scores/`: `train_story_scores.npy`,
  `train_block_difficulty.npy`, `train_difficulty_buckets.npz`,
  `train_probe_sets.npz` (fixed 128-block probe set per bucket, probe seed
  9001) and `difficulty_meta.json`. Fingerprints:
  - candidate buckets SHA-1: `6a427de930b47f581a26f9e87ae4dc1578ce1625`
  - probe sets SHA-1: `efcbc310b85b8be9ae4f6e8aab548443539c2a8b`
- `scripts/verify_stage4.py` checks that the 10 buckets cover every train block
  exactly once, have increasing mean difficulty, that the 1,280 probe blocks
  are disjoint with 128 per bucket, and that both fingerprints match the
  metadata.
- Validation and test sets are never scored for calibration. The reference
  model saw only 2.1M of the 531M train tokens (0.4%), so the difficulty
  score is relative to this small model, not a measure of absolute difficulty.

## Stages 5–7: curriculum arms, adaptive sampler, pilot and protocol freeze

- Shared sampler interface: all arms return block IDs; only the sampler differs.
  Implemented arms: A uniform random with replacement, B linear easy-to-hard,
  C linear hard-to-easy, D adaptive learning progress on smoothed probe losses
  (`beta=0.5`, uniform mix `alpha=0.2`, floor 0.02, cap 0.25), with fixed
  train-only probe sets excluded from gradient batches. Probe blocks are
  128/bucket over 10 frozen buckets (1,280 blocks total; 65,536 targets/bucket)
  and every training batch is checked against them.
- Frozen protocol v1.0: [`docs/experiment_protocol.md`](docs/experiment_protocol.md)
  (written before main runs). The only later pre-main note is the engineering
  durability/resume addendum [`docs/experiment_protocol_addendum.md`](docs/experiment_protocol_addendum.md);
  it does not alter hypotheses, endpoints or decisions.
- Phase 5 four-arm 1.5M-token pilot, adaptive interrupt/resume equivalence proof
  and legacy incident record: [`docs/pilot_report.md`](docs/pilot_report.md)
  (descriptive only; pilot losses are never used to confirm/reject H1–H4).
  Resume replay matches uninterrupted training on all checked tensors/metrics.

## Stages 8–9: main experiment and reproducible analysis

Main matrix command (launched at clean commit `5ce272b`):

```bash
.venv/Scripts/python scripts/run_matrix.py --phase main --prefix main \
  --seeds 101,202,303 --arms A,B,C,D --max-tokens 25000000 \
  --eval-interval-tokens 1000000 --checkpoint-interval-tokens 5000000
```

- 12/12 runs completed and validated; every run records commit
  `5ce272bb10e9ac5c774f9daf71c0ce3308cf8cfe` with `dirty: false`, identical
  frozen config/probe backbones and identical initial weights across arms
  within each seed (independent CPU reconstruction SHA-256).
- Independent validation: `scripts/verify_stage4.py`, `scripts/verify_phase0.py`
  and `scripts/validate_run.py --run-dir results/<run>` passed for all 12 runs.
  `analysis.validate_results` repeats the audit (including schedule/probe/
  exposure/adaptive replay) before any analysis output is written.
- Analysis: `python -m analysis.report` writes `results/analysis_main.json`
  (validated dataset + derived analysis), 17 CSV tables in
  `results/analysis_main/`, `summary_tables.md`, 12 figures in
  `results/figures/` plus `manifest.json`. See the full
  [`docs/main_experiment_report.md`](docs/main_experiment_report.md) and the
  complete record in [`RESULTS.md`](RESULTS.md).
- Result summary: no **Supported** hypothesis; H1 and H4_B (B vs A) are
  **Suggestive** (small positive, all 3 seeds, below 0.02-nat practical
  threshold; H1 p = 0.0528); H2/H4_C (C vs A) are **Not supported** (C
  consistently slightly worse, below Contrary magnitude); H3/H4_D (D vs A) are
  **Not supported** (near-zero; D's adaptive distribution stayed near uniform).
  Exploratory B vs C favors B on primary, periodic and test endpoints (n = 3,
  low-powered). Details, per-seed numbers, limitations and artifact links are
  in the report.

## Tests

```bash
.venv/Scripts/python -m pytest -q
```

At the time of writing, all **83 tests pass** (including 9 synthetic-fixture
tests for `analysis/` that do not require the gitignored multi-GB run outputs).

## Pilot results (Stage 3, RTX 2070 Super 8 GB, seed 101)

The pilot was re-run after the tied-weight initialization fix
(`results/pilot_A_seed101_1p5M_initfix`); the earlier run is superseded.

Micro-batch benchmark (30 steps each, AdamW lr 3e-4, fp16):

| Micro-batch | Training throughput | Peak VRAM |
| ----------- | ------------------- | --------- |
| 16 | 104.7k tokens/s | 2,311 MB |
| 32 | 111.3k tokens/s | 4,457 MB |
| 48 | 115.5k tokens/s | 6,642 MB |

Pilot command (default `micro_batch_size: 32` in `configs/training.yaml`):

```bash
.venv/Scripts/python scripts/run_pilot.py --run-name pilot_A_seed101_1p5M_initfix \
  --max-tokens 1500000 --eval-interval-tokens 250000 \
  --checkpoint-interval-tokens 500000 --max-val-blocks 1024 --max-test-blocks 2048
```

Results (`results/pilot_A_seed101_1p5M_initfix/summary.json`):

- 91 optimizer steps, 1,490,944 training tokens (99.40% of the 1.5M budget;
  9,056 tokens unused from whole-step spending), effective batch 16,384 tokens.
- Validation loss: 6.60 (262k tokens) -> 5.47 (508k) -> 4.98 (754k) ->
  4.75 (1.0M) -> 4.65 (1.26M) -> 4.60 (1.49M). Perplexity 99.9.
- Test loss 4.616 (2,048 blocks = 1.05M tokens), close to validation.
- Wall time 41.4 s: training 17.6 s (112.1k tokens/s), evaluation + test +
  generation 23.4 s. Overall 36.0k tokens/s including evaluation.
- Peak VRAM 4,457 MB; process RAM about 1.35 GB.
- 2,912 unique blocks drawn out of 1,035,050 (one epoch = 1,035,050 blocks =
  529,945,600 tokens; the 1.5M-token pilot covers 0.28% of one epoch and the
  main 25M-token run covers 48,800 blocks = **4.7% of one epoch**, not 1.5
  epochs).
- Generated samples at 1.5M tokens are story-shaped but not fluent yet, as
  expected for a 10M model at this budget.

Open pilot questions that shaped the pre-main protocol (now answered/frozen in
`docs/experiment_protocol.md`): seed variability, diagnostic task families,
final budget, and the evaluation set size for frequent validation.

## Roadmap status

| Stage | Content | Status |
| ----- | ------- | ------ |
| 1 | Environment, data pipeline, tokenizer | done |
| 2 | Transformer, attention, checkpointing | done |
| 3 | Shuffled baseline, training loop, pilot | done (pilot above) |
| 4 | Reference model + difficulty scoring | done (frozen in `artifacts/`) |
| 5 | Easy-to-hard and hard-to-easy samplers | done |
| 6 | Adaptive sampler | done |
| 7 | Pilot all four arms, power analysis, protocol freeze | done (`docs/pilot_report.md`, `docs/experiment_protocol*.md`) |
| 8 | Main experiment (12 runs, 25M tokens each) | done, 12/12 validated at `5ce272b` |
| 9 | Analysis, figures and report | done (`analysis/`, `docs/main_experiment_report.md`) |

### Follow-up roadmap (not started; requires predeclared protocols)

| Part | Content | Status |
| ----- | ------- | ------ |
| VI | Mechanism / static-distribution controls; exposure-matched randomized controls | not started |
| VII | Adaptive ablations and feedback diagnostics | not started |
| VIII | Longer budgets, representation/gradient instrumentation | not started |
| IX | Larger models/datasets/tokenizers and OOD generalization | not started |
| X–XI | Systematic literature review and public release | not started |

No follow-up experiment should be run before its protocol is written and
committed; follow-ups must not retroactively alter the frozen main analysis.
