# curriculum-lm-lab: results so far

This file is a complete record of everything built and measured in
`curriculum-lm-lab` up to Stage 3 of the roadmap. It does not point to other
files for the numbers; every figure below is written here in full.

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

Current status: only Arm A (shuffled) is implemented and has run. Arms B, C
and D, the reference model, difficulty scores, diagnostics and the main
experiment are not built yet. So the results below are a verified baseline and
its pilot run, not yet a test of the research question.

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
  1/sqrt(2 x 6).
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

## 6. Tests

The automated test suite (pytest) covers: data cleaning and split policy,
tokenizer training and round-trip, the causal mask, gradient flow, parameter
count (10,104,960), checkpoint save/load, sampler epochs, exact resume
equivalence, and an overfit sanity check. At the last run all **19 tests
passed**.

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

Command:

```bash
.venv/Scripts/python scripts/run_pilot.py --run-name pilot_A_seed101_1p5M \
  --max-tokens 1500000 --eval-interval-tokens 250000 \
  --checkpoint-interval-tokens 500000 --max-val-blocks 1024 --max-test-blocks 2048
```

Setup actually used:

- Sampler: shuffled, seed 101, model init seed 101.
- Micro-batch 32, grad accumulation 1, 16,384 tokens per step.
- Budget 1,500,000 tokens; realized as 91 steps = **1,490,944 tokens**
  (99.4% of the budget).
- Evaluation every 250,000 tokens on 1,024 fixed validation blocks
  (524,288 tokens); test at the end on 2,048 blocks (1,048,576 tokens).
- Checkpoints every 500,000 tokens, keep last 3.
- Generation every evaluation: 2 prompts, 80 new tokens, temperature 0.8,
  top-k 50, generation seed 1234. Prompts: `Once upon a time`,
  `The little dog`.

### 8.1 Validation loss and perplexity

| Tokens seen | Step | Validation loss | Perplexity |
| --- | --- | --- | --- |
| 262,144 | 16 | 6.768 | 869.7 |
| 507,904 | 31 | 5.597 | 269.7 |
| 753,664 | 46 | 5.046 | 155.3 |
| 1,015,808 | 62 | 4.794 | 120.8 |
| 1,261,568 | 77 | 4.690 | 108.9 |
| 1,490,944 | 91 | **4.644** | **104.0** |

Test at step 91: loss **4.655**, perplexity **105.1** (2,048 blocks,
1,048,576 tokens). Test and validation are close (difference 0.011), so at
this size there is no sign of a train/test gap.

For scale: a random-init model has cross-entropy about ln(8000) = 8.99.

### 8.2 Training curve (every 10th step)

| Step | Tokens | LR | Train loss | Grad norm | Tok/s |
| --- | --- | --- | --- | --- | --- |
| 10 | 163,840 | 2.97e-4 | 8.040 | 2.123 | 72.1k |
| 20 | 327,680 | 2.79e-4 | 7.182 | 1.800 | 107.3k |
| 30 | 491,520 | 2.46e-4 | 6.011 | 1.356 | 113.1k |
| 40 | 655,360 | 2.03e-4 | 5.432 | 0.888 | 100.5k |
| 50 | 819,200 | 1.55e-4 | 5.095 | 0.795 | 113.1k |
| 60 | 983,040 | 1.09e-4 | 4.889 | 0.776 | 113.1k |
| 70 | 1,146,880 | 6.95e-5 | 4.773 | 0.575 | 107.0k |
| 80 | 1,310,720 | 4.22e-5 | 4.706 | 0.554 | 109.7k |
| 90 | 1,474,560 | 3.03e-5 | 4.663 | 0.514 | 112.9k |
| 91 | 1,490,944 | 3.01e-5 | 4.660 | 0.525 | 113.5k |

The average step time per logging interval was 0.14 to 0.23 s. The first
interval (0.23 s/step) includes GPU warm-up; normal steps were about 0.145 s.

### 8.3 Time and memory

- Wall time: **39.7 s** total.
  - Training: 16.6 s (113.5k tokens/s).
  - Evaluation, test and generation: 22.8 s.
  - Overall including evaluation: 37.6k tokens/s.
- The 22.8 s of evaluation time covers six validation checks (1,024 blocks
  each), one test pass (2,048 blocks) and six generations (2 prompts x 80
  tokens each).
- Peak VRAM: **4,457 MB**. Process RAM: about 1.34 GB at the end
  (1.19 GB after the first 10 steps).
- Each checkpoint is about 121 MB.

### 8.4 Data coverage in the pilot

- The sampler returned 2,912 blocks. All were unique (no block seen twice),
  which is 0.28% of the 1,035,050 training blocks.
- The shuffled sampler uses a new random permutation each epoch. Its
  distribution entropy over blocks is 13.85 nats (about ln(1,035,050)).
- One pass over all training blocks is 1.035M blocks = 530.7M tokens, so the
  1.5M-token pilot is 0.3% of one epoch. A 25M-token run is about 1.5 epochs.
- Estimated time for a 25M-token run: about 4 minutes of training (25M /
  113.5k tok/s = 220 s, plus about a second of warm-up), plus evaluation
  time. The pilot spent 22.8 s on 6 validation checks of 1,024 blocks, one
  test pass of 2,048 blocks and 6 generations.

### 8.5 Generated text

Samples at step 91 (final), 80 new tokens, seed 1234:

Prompt `Once upon a time`:

> , "It's mom, the box.
> "Hello, "I. Sam. The boy named
> The big, mom." I on her mom. She was very happy so happy.
> The not on. They played with the sky.
> One day, and a girl named Tim and wanted the water. She made the ball, She in the sun the room. They would play happy

Prompt `The little dog`:

> . The. The bird that the box.
> " fun.
> Lily. Sam. The boy was a small, his mom." I on the ball. She was very happy so happy.
> The dog on the tree and saw the sky.
> One day, and a girl named Tim and Tim the water. She was sad. She was in the sun the room. They would play happy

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
- The shuffled baseline learns: validation loss falls from 6.77 to 4.64 over
  91 steps, and test loss matches validation.
- 19 automated tests pass.

Not done yet (next stages):

- Stage 4: reference model for difficulty scores, and scoring all train
  stories. No difficulty score exists yet.
- Stage 5: easy-to-hard and hard-to-easy samplers (Arms B and C).
- Stage 6: adaptive sampler (Arm D) with train-only probe sets and learning
  progress.
- Stage 7: pilot of all four arms, seed-variability estimate, diagnostic task
  families, final budget and seed count.
- Stages 8-9: main experiment and analysis.

Therefore no claim can yet be made about whether example order helps. The
current result is a trustworthy, reproducible shuffled baseline and a
measured sense of its cost and speed on this machine.
