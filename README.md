# curriculum-lm-lab

Phase One research environment: can a language model learn better with the same
architecture, data and token budget, only by changing the order of examples?

Status: Stages 1-3 of the roadmap (data pipeline, Transformer, shuffled baseline).
The other samplers are added after the baseline is verified.

## Layout

```plaintext
configs/     model.yaml, training.yaml, data.yaml, arm_a_shuffled.yaml
data/        raw/ processed/ manifests/   (large files, not in git)
artifacts/   tokenizers/ reference_model/ difficulty_scores/ checkpoints/
src/curriculum_lab/
  config.py
  data/      download.py preprocess.py tokenize.py pack.py
  model/     attention.py transformer.py
  samplers/  base.py shuffled.py
  training/  train.py optimizer.py scheduler.py checkpoint.py
  evaluation/ validation.py generation.py metrics.py
scripts/     prepare_data.py run_pilot.py
tests/
results/     one directory per run (not in git)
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
vocab 8,000. Parameter count is measured at run start: 10,104,960.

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

## Tests

```bash
.venv/Scripts/python -m pytest -q
```

## Pilot results (Stage 3, RTX 2070 Super 8 GB, seed 101)

Micro-batch benchmark (30 steps each, AdamW lr 3e-4, fp16):

| Micro-batch | Training throughput | Peak VRAM |
| ----------- | ------------------- | --------- |
| 16 | 104.7k tokens/s | 2,311 MB |
| 32 | 111.3k tokens/s | 4,457 MB |
| 48 | 115.5k tokens/s | 6,642 MB |

Pilot command (default `micro_batch_size: 32` in `configs/training.yaml`):

```bash
.venv/Scripts/python scripts/run_pilot.py --run-name pilot_A_seed101_1p5M \
  --max-tokens 1500000 --eval-interval-tokens 250000 \
  --checkpoint-interval-tokens 500000 --max-val-blocks 1024 --max-test-blocks 2048
```

Results (`results/pilot_A_seed101_1p5M/summary.json`):

- 91 optimizer steps, 1,490,944 training tokens (99.4% of the 1.5M budget),
  effective batch 16,384 tokens.
- Validation loss: 6.77 (262k tokens) -> 5.60 (508k) -> 5.05 (754k) ->
  4.79 (1.0M) -> 4.69 (1.26M) -> 4.64 (1.49M). Perplexity 104.
- Test loss 4.655 (2,048 blocks = 1.05M tokens), close to validation.
- Wall time 39.7 s: training 16.6 s (113.5k tokens/s), evaluation + test +
  generation 22.8 s. Overall 37.6k tokens/s including evaluation.
- Peak VRAM 4,457 MB; process RAM about 1.3 GB.
- 2,912 unique blocks drawn out of 1,035,050 (one epoch = 1.03M blocks, so the
  1.5M-token pilot does not complete an epoch; a 25M-token run is about 1.5
  epochs).
- Estimated time for a 25M-token run: about 4 minutes of training plus
  evaluation (full validation + test is about 21 s each).
- Generated samples at 1.5M tokens are story-shaped but not fluent yet, as
  expected for a 10M model at this budget.

Open pilot questions for Stage 7: seed variability, diagnostic task families,
final budget, and the evaluation set size for frequent validation.

## Roadmap status

| Stage | Content | Status |
| ----- | ------- | ------ |
| 1 | Environment, data pipeline, tokenizer | done |
| 2 | Transformer, attention, checkpointing | done |
| 3 | Shuffled baseline, training loop, pilot | done (pilot above) |
| 4 | Reference model + difficulty scoring | next |
| 5 | Easy-to-hard and hard-to-easy samplers | next |
| 6 | Adaptive sampler | next |
| 7 | Pilot all four arms, power analysis | next |
| 8 | Main experiment | next |
| 9 | Analysis and report | next |
