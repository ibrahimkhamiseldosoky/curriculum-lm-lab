# curriculum-lm-lab: results so far

This file records everything built and measured in `curriculum-lm-lab`. The
top sections summarize the completed main experiment (protocol v1.0, 12 runs,
25M tokens each) and point to the full report; the original Stage 1–3 details
and pilot results are kept below as the historical baseline record.

- Full main-experiment report: [`docs/main_experiment_report.md`](docs/main_experiment_report.md)
- Machine-readable validated analysis: [`results/analysis_main.json`](results/analysis_main.json)
- Computed summary tables: [`results/analysis_main/summary_tables.md`](results/analysis_main/summary_tables.md)
- 12 figures + captions/sources: [`results/figures/manifest.json`](results/figures/manifest.json)
- Frozen protocol: [`docs/experiment_protocol.md`](docs/experiment_protocol.md) and pre-main engineering addendum [`docs/experiment_protocol_addendum.md`](docs/experiment_protocol_addendum.md)

## 1. What the project tests

Question: with the same model, the same data, the same tokenizer and the same
token budget, does the order of training examples change how well a language
model learns?

Planned arms:

| Arm | Name | Order of examples |
| --- | --- | --- |
| A | Baseline | Shuffled |
| B | Easy-to-hard | Easiest first, hardest last |
| C | Hard-to-easy | Hardest first, easiest last |
| D | Adaptive | Order changes with learning progress |

Rule: the training loop is shared by all arms. It asks a sampler for example
IDs. Only the sampler differs between arms. All arms in one seed group start
from the same initial weights.

Current status: **Stages 1–9 (roadmap Parts I–V) are complete.** All four arms
(A uniform random, B linear easy-to-hard, C linear hard-to-easy, D adaptive
learning progress) are implemented on a shared sampler interface. The frozen
12-run main matrix (`main_{A,B,C,D}_seed{101,202,303}_25M`, commit `5ce272b`,
dirty false) completed and validated 12/12. Main results are summarized in
section 1.1 below and in full in
[`docs/main_experiment_report.md`](docs/main_experiment_report.md); the
Stage 1–3 historical record follows from section 2 onward. Follow-up
mechanism/control studies (Parts VI–XI) are not started and require predeclared
protocols.

### 1.1 Main experiment result (frozen protocol v1.0, 12 runs)

Every run: 10,104,960-parameter model, TinyStories, 8k BPE tokenizer, 1,525
steps, 24,985,600 planned tokens (25M requested) = 48,800 block draws = 4.7%
of one train epoch; same initial weights across A–D per seed; seeds 101, 202,
303. Periodic validation every 1M tokens on a fixed 1,024-block subset (24
evaluations), final full validation on 10,558 blocks and full test on 10,477
blocks at step 1525. Primary endpoint = final full-validation cross-entropy
(nats/target, lower is better).

Primary final full-validation loss (all 12 validated runs; commit
`5ce272bb10e9ac5c774f9daf71c0ce3308cf8cfe`, `dirty: false`):

| Arm | Seed 101 | Seed 202 | Seed 303 | Mean | SD (n−1) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A uniform random | 2.383527 | 2.401650 | 2.367779 | **2.384318** | 0.016949 |
| B easy-to-hard | 2.372639 | 2.395971 | 2.353717 | **2.374109** | 0.021166 |
| C hard-to-easy | 2.387303 | 2.409126 | 2.375890 | **2.390773** | 0.016888 |
| D adaptive | 2.380668 | 2.402064 | 2.366364 | **2.383032** | 0.017967 |

Pre-registered paired contrasts vs A (`I_X(s) = L_A(s) − L_X(s)`, positive
favors X; two-sided paired t-test df = 2, tcrit = 4.3027; practical threshold
0.02 nats):

| Hypothesis | Contrast | Per-seed improvements (101 / 202 / 303) | Mean | 95% t CI | t | p | k improved | Sign p | Decision |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| H1 | B − A, primary | +0.010887 / +0.005679 / +0.014062 | **+0.010209** | [−0.000305, +0.020724] | +4.178 | 0.0528 | 3/3 | 0.250 | **Suggestive** |
| H2 | C − A, primary | −0.003776 / −0.007476 / −0.008111 | **−0.006454** | [−0.012270, −0.000639] | −4.775 | 0.0412 | 0/3 | 0.250 | Not supported |
| H3 | D − A, primary | +0.002859 / −0.000414 / +0.001414 | **+0.001286** | [−0.002788, +0.005360] | +1.358 | 0.3072 | 2/3 | 1.000 | Not supported |
| H4_B | B − A, mean of 24 periodic val losses | +0.009179 / +0.009248 / +0.016061 | **+0.011496** | [+0.001675, +0.021317] | +5.036 | 0.0372 | 3/3 | 0.250 | **Suggestive** |
| H4_C | C − A, mean of 24 periodic val losses | −0.009556 / −0.014041 / −0.008457 | **−0.010685** | [−0.018034, −0.003335] | −6.255 | 0.0246 | 0/3 | 0.250 | Not supported |
| H4_D | D − A, mean of 24 periodic val losses | +0.001352 / −0.001437 / +0.000753 | **+0.000222** | [−0.003425, +0.003870] | +0.262 | 0.8176 | 2/3 | 1.000 | Not supported |

Decision counts across H1–H4: **0 Supported, 2 Suggestive, 4 Not supported,
0 Contrary**. No hypothesis met the pre-registered Supported criterion (mean
≥ 0.02 nats, all 3 seeds improve, p < 0.05). H1 and H4_B show a small
consistent B advantage (all 3 seeds, ≈0.01 nats, below the 0.02 practical
threshold; H1 p = 0.0528), so they are Suggestive only. C is consistently
slightly worse on primary and periodic metrics but never reaches the −0.02
“Contrary” magnitude; D is essentially indistinguishable from A.

Secondary full-test loss (descriptive; never used to confirm H1–H3): means
A 2.387105, B 2.376727, C 2.393719, D 2.385737. Paired improvements vs A:
B +0.010377 (p = 0.0591, 3/3, label Suggestive), C −0.006615 (p = 0.0397,
0/3, Not supported), D +0.001368 (p = 0.2732, 2/3, Not supported). These mirror
the validation contrasts.

Exploratory B vs C (not confirmatory; B lower is better): primary B − C
= −0.016664 nats (p = 0.0269, B lower 3/3), periodic B − C = −0.022181
(p = 0.0062, 3/3), test B − C = −0.016992 (p = 0.0281, 3/3).

Mechanism/exposure/adaptive audits (details and figures in the full report):

- Intended aggregate bucket frequencies for B and C are nearly identical but
  not exactly equal (max per-bucket diff 0.000127, L1 0.000662, due to finite
  odd 1,525-step horizon), and both are strongly non-uniform (extremes ~0.127,
  middle ~0.083). Thus B/C vs A changes both order and aggregate frequency;
  B vs C is the cleaner temporal-direction contrast but still exploratory.
- Exposure: all arms draw 48,800 of 1,033,770 eligible blocks (~4.6% unique,
  ~95.4% never seen, repeat rate ~2.3%, block exposure entropy ~10.76 nats vs
  ln(1,033,770) ≈ 13.85 nats). Max exposure 3–4 draws per block; observed
  bucket frequencies track intended schedules (L1 ~0.012–0.013).
- Adaptive arm D: 25 trace events per run (1 uniform baseline + 24 updates,
  0 fallbacks), probabilities stay nearly uniform (~0.091–0.108; mean absolute
  deviation from 0.1 ~0.0018; floor/cap never active). A and D have exactly
  identical probe losses at first evaluation (step 62).
- Probes (128 train-only blocks/bucket, 65,536 targets/bucket/eval): all arms
  improve 2.32–2.59 nats first-to-final with bucket 9 hardest throughout;
  final probe losses are close across arms.
- Compute: 412–471 s wall per run (~164–178 s evaluation), 54.4–58.9k
  tokens/s overall, peak allocated VRAM 4,457.4 MiB (4,910 MiB reserved on
  8,192 MiB device), RSS ~1.58 GB. Sampler-only overhead was not instrumented
  separately; wall-time differences are descriptive.
- Integrity: 12/12 `completed_validated`, all run metadata record clean commit
  `5ce272b`, identical frozen model/data/probe fingerprints, reconstructed
  initial weights identical across arms within seed (SHA-256 hashes in
  `results/analysis_main.json`), and independent `scripts/validate_run.py`
  passed 12/12. `python -m analysis.report` regenerates dataset, 17 CSV tables,
  12 figures and `summary_tables.md` with all analysis integrity checks true.

Interpretation: with n = 3 seeds and one model/data/short-budget setting, the
evidence for a practical curriculum gain is at best tentative/suggestive. Easy-
to-hard is a small consistent positive direction, hard-to-easy a small
consistent negative direction, and this adaptive rule a near-uniform null.
Limitations (low power, multiplicity, B/C aggregate-frequency confound,
single scale/budget, proxy difficulty, no OOD/representation instrumentation)
are detailed in §9 of the report; follow-up Parts VI–XI have not started.

## 2. Hardware and software

- GPU: NVIDIA GeForce RTX 2070 SUPER, 8,192 MB, compute capability 7.5,
  40 multiprocessors.
- Device: CUDA available, version 12.4; cuDNN 90,100.
- System: Windows 10 (build 10.0.26100), 64-bit, Python 3.9.13.
- PyTorch 2.6.0+cu124, NumPy 2.0.2, tokenizers 0.22.2,
  huggingface_hub 1.8.0, PyYAML 6.0.3, psutil 7.2.2.
- Training precision: fp16 mixed precision.

## 3. Data (Stage 1)

### 3.1 Source

- Dataset: `roneneldan/TinyStories`, pinned revision
  `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`, licence CDLA-Sharing-1.0.
- Downloaded files:
  - `TinyStoriesV2-GPT4-train.txt`: 2,227,753,162 bytes,
    SHA-256 `6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443`.
  - `TinyStoriesV2-GPT4-valid.txt`: 22,502,601 bytes,
    SHA-256 `6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d`.
- Download note: the machine had an expired stored Hugging Face token that
  caused a 401 error. Downloads now run with `token=False` because the dataset
  is public.

### 3.2 Cleaning and splits

- Stories are split on `<|endoftext|>`. Leading and trailing whitespace around
  the delimiter is stripped; the text itself is unchanged.
- Empty records are removed.
- Exact text duplicates are removed (SHA-1 of the stripped UTF-8 text; first
  occurrence kept).
- Each story gets a stable ID: `ts-<train|valid|test>-<first 16 hex chars of
  SHA-1(text)>`.
- Validation set: the official TinyStories validation file.
- Test set: TinyStories has no official test file. A deterministic hash-based
  carve-out of 1% of the training source (`test_fraction: 0.01`, seed 1234)
  is used as the test set.
- Validation and test stories are never used for training or for difficulty
  calibration.

| Split | Source records | Empty removed | Duplicates removed | Final stories | Characters |
| --- | --- | --- | --- | --- | --- |
| train | 2,717,700 | 205 | 1 (within source) | 2,690,294 | 2,163,087,658 |
| validation | 27,631 | 1 | 0 | 27,630 | 22,067,904 |
| test | 27,200 | 0 | 0 | 27,200 | 21,899,684 |

- No cross-source duplicate was found between validation and train.
- Removed duplicate example: source train index 1,832,475, text `"Once"`,
  kept the earlier copy `ts-train-d9c768782ea8653d`.

### 3.3 Tokenizer

- Type: byte-level BPE, vocab size 8,000, special token `<|eos|>` with ID 0,
  minimum frequency 2.
- Trained on the train split only. SHA-256 of the tokenizer file:
  `19cd7037df5af1bc487dc976394485d02e5fd0cc52be484481ca9b698c780d53`.

| Split | Stories | Tokens | Mean tokens/story | Min | Max |
| --- | --- | --- | --- | --- | --- |
| train | 2,690,294 | 530,980,901 | 197.37 | 2 | 1,570 |
| validation | 27,630 | 5,416,343 | 196.03 | 59 | 1,108 |
| test | 27,200 | 5,375,045 | 197.61 | 74 | 1,080 |

### 3.4 Packing into training blocks

- Each story is tokenized on its own and ends with one EOS token.
- All tokens of a split are concatenated and cut into blocks of 513 tokens
  (context length 512 + 1). Block `i` gives input `block[:-1]` and target
  `block[1:]`.
- The sampling unit is one block, with ID `<split>-blk-<7-digit index>`.

| Split | Blocks | Tokens used | Tokens dropped (remainder) | First block | Last block |
| --- | --- | --- | --- | --- | --- |
| train | 1,035,050 | 530,980,650 | 251 | train-blk-0000000 | train-blk-1035049 |
| validation | 10,558 | 5,416,254 | 89 | validation-blk-0000000 | validation-blk-0010557 |
| test | 10,477 | 5,374,701 | 344 | test-blk-0000000 | test-blk-0010476 |

- Historical note: the packing manifest lists a "last block" ID one higher than
  the true last index (for example `train-blk-1035049` has 1,035,050 blocks,
  so the true last index is 1,035,049). The block counts and the blocks
  themselves are correct.
- A block-to-story map is stored for each split so that later difficulty
  scores can be combined at story level.
- SHA-256 of the packed token streams (uint16):
  - train: `844f6aaf766c0ee1e2727b77469e3ce9869d7254bdb172070097e9c95abdcfc8`
  - validation: `9ce905d7a772801e695f9aa980f07a1172543467f61daf72d124788329cb9239`
  - test: `49f06c4722f7912749e8bec55028fe7bd45c1276d7f27a33d28b6f8e180583b4`

## 4. Model (Stage 2)

Shared by all arms:

- Decoder-only Transformer, 6 layers, 5 attention heads of 64 dimensions each,
  hidden size 320, MLP size 1,280, context length 512, vocab 8,000.
- Pre-LayerNorm, GELU (tanh approximation), learned positional embeddings,
  no bias, dropout 0, input and output embeddings tied.
- Initialization: normal with std 0.02; residual output projections scaled by
  1/sqrt(2 x 6). Each unique parameter tensor is initialized once; the tied
  input/output matrix is not drawn twice.
- Attention uses an additive causal mask on every position `j > i`. A test
  confirms that changing future tokens does not change earlier logits.
- Measured parameter count: **10,104,960** total, **7,381,120** excluding
  embeddings, in 52 trainable tensors.

## 5. Training setup (Stage 3)

- One shared loop. Each step asks the sampler for `micro_batch_size` example
  IDs. The loop contains no arm-specific code.
- Optimizer: AdamW, lr 3e-4, betas 0.9/0.95, eps 1e-8, weight decay 0.1 on
  2-D weights, gradient clip 1.0.
- Schedule: cosine decay to 10% of peak lr, with 3% linear warmup.
- Batch: micro-batch 32, gradient accumulation 1, context 512, so one step
  uses 16,384 tokens. Token budget is spent in whole steps.
- Model init is seeded separately (`model_init_seed` defaults to `seed`).
- Checkpoints contain model, optimizer, gradient scaler, sampler state,
  exposure counts and RNG state (Python, NumPy, PyTorch, CUDA). A test
  confirms that stop-and-resume gives exactly the same result as one
  uninterrupted run. Run directories are never overwritten.
- Validation loss is token-weighted cross-entropy. Test loss is computed once
  at the end. Evaluation can use a fixed strided subset of blocks to save time.

## 5.1 Rules fixed before Stage 4

1. **Block difficulty (target-token-weighted).** A block has 513 tokens but
   only its last 512 tokens (`block[1:]`) are training targets. Each target
   position belongs to the story whose token range contains it. Block
   difficulty is the target-token-weighted average of the difficulty scores
   of those stories. Block position 0 is an input only and has weight 0. The
   block-to-story map is converted to target-position weights by
   `data/difficulty.py`. Weights sum to 512 for every block; this was checked
   on all 1,035,050 train blocks, 10,558 validation blocks and 10,477 test
   blocks.
2. **Adaptive sampler interface.** `Sampler.probe_sets()` returns a dict of
   bucket name to train-only probe block IDs, or `None` if no probes are
   needed. Before each `on_eval`, the shared training loop evaluates those
   probe blocks on the training split (no grad, eval mode) and passes the
   token-weighted mean losses to `on_eval(step, tokens_seen, probe_losses=...)`.
   Probe losses are saved in `sampler_stats.jsonl`. The sampler never reads
   model or loop internals. The loop enforces the probe rules: probe IDs must
   be training-split blocks; the set must stay fixed across the run and across
   resume (SHA-1 recorded in checkpoints, logs and summary); every training
   batch is checked and training stops if a sampler draws a probe block;
   buckets must be disjoint and hold at least
   `evaluation.min_probe_blocks_per_bucket` (default 128) blocks, i.e. 65,536
   scored tokens per bucket. Probe loss uses the same `evaluate()` as
   validation: eval mode (dropout off), no grad, fixed block order, float32
   cross-entropy summed over tokens, so losses are comparable across evals.
   Gradient batches are validated before the probe check: one-dimensional,
   length = micro_batch_size, IDs in 0..num_train_blocks-1, so negative IDs
   cannot use NumPy negative indexing to bypass probe protection. Cross-run
   consistency uses the shared `probe` config (`seed: 9001`,
   `blocks_per_bucket: 128`, read from `training.yaml` by every arm). The
   sampler reports the seed, the count per bucket and a fingerprint of the
   frozen candidate bucket map (`candidate_buckets_sha1`) in `probe_info()`;
   the loop rejects a mismatch, requires exactly `blocks_per_bucket` probes
   per bucket, and saves both SHA-1s (candidate buckets and selected probes)
   in checkpoints, logs and summary. Resume rejects a changed fingerprint or
   probe seed.
3. **Budget contract.** `budget.max_tokens` must be at least one full step
   (micro-batch x grad accumulation x context), or training refuses to start.
   `total_steps = floor(max_tokens / tokens_per_step)`. Every summary records
   requested tokens, planned tokens, actual `tokens_seen`, unused budget
   tokens and utilization. Resume rejects a checkpoint with a different
   `total_steps` (the learning-rate schedule needs the same budget).
4. **Tied-weight initialization.** The shared input/output matrix is
   initialized once per init pass, not once through `wte` and again through
   `lm_head`. A test checks this for both construction and the seeded run init.

## 5.2 Stage 4: frozen reference model and difficulty scores

Reference model (`configs/reference_model.yaml`, `artifacts/reference_model/`):

- Decoder-only Transformer with the same code as the main model: 3 layers,
  4 heads x 32, hidden 128, MLP 512, context 512, vocab 8,000, tied
  embeddings, dropout 0, seed 2025. Measured parameter count: **1,681,152**.
- Training data: 4,096 fixed train-split blocks chosen at random without
  replacement (calibration seed 4242), i.e. 2,097,152 tokens per pass. Only
  the train split is used; validation and test data are never used.
- Trained for 305 steps of 32,768 tokens = 9,994,240 tokens (4.8 passes over
  the calibration blocks). Train loss 7.60 at step 25, 3.73 at step 305.
  Wall time 32.3 s, 309.5k tokens/s, fp16 on the RTX 2070 Super.
- Model file SHA-256: `2598f0dea7a685b747cdaf8420416be875ed0a5c9bb6b856ea59623175bd064a`.
  It is frozen and not overwritten; script refuses to run if metadata exists.

The reference model saw only 0.4% of the train tokens. Its scores are a
consistent relative difficulty signal under this model, not absolute story
difficulty and not a claim about the 10M main model.

Scoring (`scripts/score_difficulty.py`, `artifacts/difficulty_scores/`):

- Story score = mean next-token NLL (nats per scored token) of the story alone
  under the frozen reference model. Story tokens end with EOS; targets are
  `t[1..L-1]`; windows of at most 512 targets never cross a story boundary.
  Model is in eval mode with no gradients, fp16 autocast, float32 NLL.
- All 2,690,294 train stories scored: 528,290,607 targets, 24.4 min wall time.
  Story score mean 3.706, std 0.429, min 1.505, max 9.944. Percentiles
  1/5/25/50/75/95/99: 2.920 / 3.112 / 3.406 / 3.641 / 3.941 / 4.531 / 4.917.
- Block difficulty = target-token-weighted mean story score over `block[1:]`
  using the saved block-to-story map. Target weights sum to 512 for every one
  of the 1,035,050 train blocks (checked during the run). Block difficulty
  mean 3.748, std 0.249, min 2.921, max 7.637.
- Ten equal-count difficulty buckets of 103,505 train blocks each, sorted by
  (block difficulty, block index). `bucket_00` is the easiest; `bucket_09` is
  the hardest. Mean block difficulty per bucket:

| Bucket | Blocks | Mean difficulty | Min | Max | Probe blocks |
| --- | --- | --- | --- | --- | --- |
| bucket_00 | 103,505 | 3.363 | 2.921 | 3.448 | 128 |
| bucket_01 | 103,505 | 3.494 | 3.448 | 3.535 | 128 |
| bucket_02 | 103,505 | 3.570 | 3.535 | 3.603 | 128 |
| bucket_03 | 103,505 | 3.634 | 3.603 | 3.664 | 128 |
| bucket_04 | 103,505 | 3.695 | 3.664 | 3.725 | 128 |
| bucket_05 | 103,505 | 3.757 | 3.725 | 3.789 | 128 |
| bucket_06 | 103,505 | 3.824 | 3.789 | 3.861 | 128 |
| bucket_07 | 103,505 | 3.903 | 3.861 | 3.949 | 128 |
| bucket_08 | 103,505 | 4.008 | 3.949 | 4.078 | 128 |
| bucket_09 | 103,505 | 4.229 | 4.078 | 7.637 | 128 |

- Fixed probe sets: 128 blocks per bucket selected with probe seed 9001 (from
  the shared `probe` config, not a run seed). 1,280 probes, all disjoint.
- Fingerprints: candidate bucket map SHA-1
  `6a427de930b47f581a26f9e87ae4dc1578ce1625`; selected probe sets SHA-1
  `efcbc310b85b8be9ae4f6e8aab548443539c2a8b`.
- `scripts/verify_stage4.py` re-checked the saved files: bucket coverage (every
  train block once), increasing bucket mean difficulty, probe size and
  disjointness, score counts, finite values, and both fingerprints.
- Validation and test stories were not scored.
- Scoring speed note: padding width is rounded up to multiples of 32 (capped
  at context 512) and batch rows are 48. This cut scoring from about 4 hours
  to 24.4 minutes, because each new GPU tensor shape has a large warm-up cost
  and large batches hit the 8 GB memory limit.

## 6. Tests

The automated test suite (pytest) covers: data cleaning and split policy,
tokenizer training and round-trip, target-token-weighted block difficulty,
the causal mask, gradient flow, parameter count (10,104,960), tied-weight
initialization, checkpoint save/load, sampler epochs, probe-loss delivery to
the sampler, probe rejection in gradient batches, gradient-batch ID
validation (negative, out-of-range, wrong shape and length), probe-set
validation and fixed probe selection, bucket-map fingerprint validation and
hex SHA-1 checks, probe config checks, dropout-free probe evaluation, the
budget contract, exact resume equivalence, story-window coverage,
reference-model story scoring against a manual forward pass, score
independence from batch order, difficulty bucket assignment, and an overfit
sanity check. For the main analysis package, synthetic-fixture tests cover
statistics, decision-rule boundaries, paired contrasts, correlations,
end-to-end analysis, table/manifest generation and all 12 figures. At the
current frozen-main state **83 tests pass** (74 pre-analysis tests were run at
clean commit `5ce272b` before the analysis package was added; 9 analysis tests
were added afterward).

## 7. Micro-batch benchmark (30 optimizer steps each)

Run on the same GPU with AdamW lr 3e-4, fp16, model seeded 101. Validation
loss here was measured on 1,024 blocks (524,288 tokens) after only 30 steps,
so it reflects very early training, not model quality.

| Micro-batch | Tokens per step | Total train time (30 steps) | Steady-state throughput | Peak VRAM | Final val loss | Final test loss |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | 8,192 | 3.07 s | 104.7k tok/s (0.078 s/step) | 2,311 MB | 6.358 | 6.365 |
| 32 | 16,384 | 5.12 s | 111.3k tok/s (0.147 s/step) | 4,457 MB | 6.357 | 6.364 |
| 48 | 24,576 | 10.19 s | 115.5k tok/s (0.213 s/step) | 6,642 MB | 6.313 | 6.321 |

Throughput in the table is the measured rate of a normal training step after
the GPU is warm (taken from the step-30 log line). Total train time includes
the slower first step (the first 10-step interval ran at 54.7k, 75.5k and
41.4k tok/s for batches 16, 32 and 48).

Choice: micro-batch 32. It is only about 4% slower than 48 but uses 2.2 GB
less VRAM, leaving headroom on the 8 GB card.

Each benchmark run also spent about 19 s on evaluation and generation
(validation on 1,024 blocks, test on 2,048 blocks, and six generations), so
overall throughput including evaluation was 10.8k, 19.9k and 24.8k tok/s for
batches 16, 32 and 48.

## 8. Baseline pilot (Arm A, seed 101)

The pilot was re-run after the Stage 3 fixes above, in particular the
tied-weight initialization fix, which changes the seeded initial weights.
The numbers in this section are from `results/pilot_A_seed101_1p5M_initfix`.
The earlier pilot run is kept in `results/pilot_A_seed101_1p5M` and is
superseded.

Command:

```bash
.venv/Scripts/python scripts/run_pilot.py --run-name pilot_A_seed101_1p5M_initfix \
  --max-tokens 1500000 --eval-interval-tokens 250000 \
  --checkpoint-interval-tokens 500000 --max-val-blocks 1024 --max-test-blocks 2048
```

Setup actually used:

- Sampler: shuffled, seed 101, model init seed 101.
- Micro-batch 32, grad accumulation 1, 16,384 tokens per step.
- Budget 1,500,000 tokens; planned 91 steps = 1,490,944 tokens; actual
  `tokens_seen` = **1,490,944 tokens** (99.40% of the budget, 9,056 tokens
  unused because of whole-step spending).
- Evaluation every 250,000 tokens on 1,024 fixed validation blocks
  (524,288 tokens); test at the end on 2,048 blocks (1,048,576 tokens).
- Checkpoints every 500,000 tokens, keep last 3.
- Generation every evaluation: 2 prompts, 80 new tokens, temperature 0.8,
  top-k 50, generation seed 1234. Prompts: `Once upon a time`,
  `The little dog`.

### 8.1 Validation loss and perplexity

| Tokens seen | Step | Validation loss | Perplexity |
| --- | --- | --- | --- |
| 262,144 | 16 | 6.598 | 733.8 |
| 507,904 | 31 | 5.475 | 238.6 |
| 753,664 | 46 | 4.979 | 145.3 |
| 1,015,808 | 62 | 4.746 | 115.1 |
| 1,261,568 | 77 | 4.648 | 104.3 |
| 1,490,944 | 91 | **4.604** | **99.9** |

Test at step 91: loss **4.616**, perplexity **101.1** (2,048 blocks,
1,048,576 tokens). Test and validation are close (difference 0.012), so at
this size there is no sign of a train/test gap.

For scale: a random-init model has cross-entropy about ln(8000) = 8.99.

### 8.2 Training curve (every 10th step)

| Step | Tokens | LR | Train loss | Grad norm | Tok/s |
| --- | --- | --- | --- | --- | --- |
| 10 | 163,840 | 2.97e-4 | 8.024 | 2.086 | 70.8k |
| 20 | 327,680 | 2.79e-4 | 6.764 | 1.777 | 104.7k |
| 30 | 491,520 | 2.46e-4 | 5.862 | 1.202 | 111.9k |
| 40 | 655,360 | 2.03e-4 | 5.330 | 0.836 | 92.7k |
| 50 | 819,200 | 1.55e-4 | 5.025 | 0.682 | 112.0k |
| 60 | 983,040 | 1.09e-4 | 4.835 | 0.867 | 111.5k |
| 70 | 1,146,880 | 6.95e-5 | 4.727 | 0.589 | 105.2k |
| 80 | 1,310,720 | 4.22e-5 | 4.665 | 0.564 | 111.9k |
| 90 | 1,474,560 | 3.03e-5 | 4.623 | 0.508 | 112.0k |
| 91 | 1,490,944 | 3.01e-5 | 4.613 | 0.521 | 112.1k |

The average step time per logging interval was 0.146 to 0.231 s. The first
interval (0.231 s/step) includes GPU warm-up; normal steps were about 0.146 s.

### 8.3 Time and memory

- Wall time: **41.4 s** total.
  - Training: 17.6 s (112.1k tokens/s steady rate at the last step).
  - Evaluation, test and generation: 23.4 s.
  - Overall including evaluation: 36.0k tokens/s.
- The 23.4 s of evaluation time covers six validation checks (1,024 blocks
  each), one test pass (2,048 blocks) and six generations (2 prompts x 80
  tokens each).
- Peak VRAM: **4,457 MB**. Process RAM: about 1.35 GB at the end
  (1.19 GB after the first 10 steps).
- Each checkpoint is about 132.5 MiB (138.9 MB).

### 8.4 Data coverage in the pilot

- The sampler returned 2,912 blocks. All were unique (no block seen twice),
  which is 0.28% of the 1,035,050 training blocks.
- The shuffled sampler uses a new random permutation each epoch. Its
  distribution entropy over blocks is 13.85 nats (about ln(1,035,050)).
- One pass over all training blocks is 1.035M blocks = 530.7M tokens, so the
  1.5M-token pilot is 0.3% of one epoch. A 25M-token run is 48,800 blocks,
  about **4.7% of one epoch** (0.047 epoch; an earlier pilot note saying
  “about 1.5 epochs” was an arithmetic error and is corrected here).
- Estimated time for a 25M-token run: about 3.7 minutes of training (25M /
  112.1k tok/s = 223 s, plus about a second of warm-up), plus evaluation
  time. The pilot spent 23.4 s on 6 validation checks of 1,024 blocks, one
  test pass of 2,048 blocks and 6 generations.
- The exposure ratio `max_over_mean_exposure` reaches 355 at the end of the
  pilot. This is expected: the mean divides by all 1,035,050 train blocks,
  including the 1,032,138 blocks not drawn yet, so the ratio is not an error.

### 8.5 Generated text

Samples at step 91 (final), 80 new tokens, seed 1234:

Prompt `Once upon a time`:

> , ". The big, the her park, "Mom, "I. Sam. The boy named
> The big, Tom could be time, and thought's mom and Sam said, and. She."
> One day, a big, but you, but it is a girl named Tim and Tim the water. She was sad,, and in the sun the room. They would play with

Prompt `The little dog`:

> . The. The bird that the her mom said, fun.
> Tim. Sam. They found a big's be his mom." I on her mom.'s mom and the bird all to the ground."
> One day, and the big, and the girl and the cat. They the store. the water. She was sad. She was in the sun the room. They would play with

At step 16 the samples were mostly broken fragments (for example
`. They. He.\n were one time, loved. because can to the park.`). At step 91
they have story shape: sentences, quotes, names and a "One day ..." opening.
They are still not fluent and repeat phrases ("very happy so happy",
"play happy"). This is expected for a 10M-parameter model trained on 1.5M
tokens, and it shows that the loop, the tokenizer and generation all work
end to end.

## 9. What is verified and what is not

Verified:

- The data pipeline runs end to end and produces the counts above. Manifests
  record file sizes, SHA-256 hashes and the cleaning steps.
- The tokenizer was trained on train only and round-trips text.
- The model has the required shape and 10,104,960 parameters.
- Attention is causal.
- The training loop runs, logs losses, saves checkpoints and resumes exactly.
- The shuffled baseline learns: validation loss falls from 6.60 to 4.60 over
  91 steps, and test loss matches validation.
- Block difficulty weights sum to 512 for every block in every split.
- The adaptive-sampler probe contract (train-only, fixed, excluded from
  gradient batches, minimum bucket size, eval mode/no dropout), gradient-batch
  ID validation, candidate bucket map validation, and hex SHA-1 checks have
  tests.
- Stage 4: the reference model trained on train-only calibration blocks and is
  frozen; all train stories are scored; 10 buckets cover all train blocks;
  both fingerprints match the saved files (`scripts/verify_stage4.py`).
- Stages 5–9 / roadmap Parts I–V: B, C and D samplers, the shared four-arm
  protocol, 1.5M pilot + resume proof (`docs/pilot_report.md`), and the
  12-run 25M main matrix (12/12 validated at clean commit `5ce272b`) are
  complete; `analysis/` independently re-validates every run and regenerates
  12 figures, 17 CSV tables and the report. All 83 tests pass; `verify_stage4.py`,
  `verify_phase0.py` and `validate_run.py` (12/12) passed before analysis
  integration.

Not done yet (follow-up roadmap Parts VI–XI; requires predeclared protocols):

- Part VI: static-distribution and exposure-matched randomized controls to
  separate order from aggregate frequency/exposure.
- Part VII: adaptive sampler ablations and feedback diagnostics.
- Part VIII: longer budgets and representation/gradient instrumentation.
- Part IX: larger models, other datasets/tokenizers and OOD generalization.
- Parts X–XI: systematic literature review and public release.

Therefore the central question now has a bounded answer: in the frozen 12-run
main matrix, easy-to-hard sampling gave a small consistent improvement that is
**Suggestive** but below the 0.02-nat practical threshold and not statistically
secure (H1 p = 0.0528); hard-to-easy was consistently slightly worse; the
tested adaptive rule stayed nearly uniform and was null; no hypothesis was
**Supported**. The evidence does not yet establish a practical curriculum
learning-efficiency gain. The full report, limitations, mechanism audits and
figures are in [`docs/main_experiment_report.md`](docs/main_experiment_report.md)
and `results/`.
