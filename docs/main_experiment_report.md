# Main experiment report: does example order improve language-model learning?

- Date: 2026-12-27
- Protocol: frozen v1.0 (`docs/experiment_protocol.md`) plus pre-main engineering addendum (`docs/experiment_protocol_addendum.md`)
- Matrix: `main_{A,B,C,D}_seed{101,202,303}_25M`, 12/12 runs validated
- Run commit: `5ce272bb10e9ac5c774f9daf71c0ce3308cf8cfe` (`dirty: false` for every run)
- Automated analysis: `python -m analysis.report` → [`results/analysis_main.json`](../results/analysis_main.json), [`results/analysis_main/summary_tables.md`](../results/analysis_main/summary_tables.md), [`results/figures/manifest.json`](../results/figures/manifest.json)
- Figure/table index: 12 figures in [`results/figures/`](../results/figures), 17 tidy CSV tables in [`results/analysis_main/`](../results/analysis_main)

## 0. Bottom line

**No pre-registered hypothesis met the protocol v1.0 criterion for “Supported”.** The 12-run main matrix gives a small, seed-consistent advantage for easy-to-hard sampling (arm B) over uniform random sampling (arm A), but it is below the pre-declared practical threshold of 0.02 nats and is only **Suggestive**. Hard-to-easy sampling (arm C) is consistently slightly worse than A, also by less than the “Contrary” threshold. The adaptive sampler (arm D) remained so close to uniform that its final loss and learning curve are practically indistinguishable from A.

| Question | Contrast | Mean improvement vs A (nats/target) | 3-seed direction | Pre-registered decision |
| --- | --- | ---: | --- | --- |
| H1: final full-validation loss | B − A | **+0.010209** | 3/3 improved | **Suggestive** (p = 0.0528) |
| H2: final full-validation loss | C − A | **−0.006454** | 0/3 improved | **Not supported** (consistently worse) |
| H3: final full-validation loss | D − A | **+0.001286** | 2/3 improved | **Not supported** |
| H4: time-averaged periodic validation | B − A | **+0.011496** | 3/3 improved | **Suggestive** (p = 0.0372) |
| H4: time-averaged periodic validation | C − A | **−0.010685** | 0/3 improved | **Not supported** (consistently worse) |
| H4: time-averaged periodic validation | D − A | **+0.000222** | 2/3 improved | **Not supported** |

Positive improvement means lower loss than A (`I_X(s) = L_A(s) − L_X(s)`). Decision counts across H1–H4: 0 Supported, 2 Suggestive, 4 Not supported, 0 Contrary.

Exploratory (not confirmatory): B had lower loss than C on the primary endpoint by 0.016664 nats on average (B lower in 3/3 seeds, two-sided paired t-test p = 0.0269), on the H4 time-averaged endpoint by 0.022181 nats (p = 0.0062), and on the secondary test endpoint by 0.016992 nats (p = 0.0281). Because B and C have nearly identical aggregate bucket frequencies and differ mainly in temporal direction, this is consistent with an order-direction effect, but n = 3 and the comparison was exploratory.

**Interpretation:** under this fixed model, data, tokenizer and 25M-token budget, changing the sampler did not produce a practically meaningful, statistically secure final-quality gain. The most that can be said is that easy-to-hard ordering is a promising direction (small positive effect, all three seeds, two suggestive time/final signals), while hard-to-easy ordering is mildly harmful and the tested adaptive rule produced essentially no useful redistribution. With three seeds these p-values and intervals are low-powered and exploratory.

## 1. Design fixed before the main matrix

The full protocol is frozen in [`docs/experiment_protocol.md`](experiment_protocol.md); it was not changed after seeing main results. The engineering addendum ([`docs/experiment_protocol_addendum.md`](experiment_protocol_addendum.md)) records checkpoint/JSONL durability and resume fixes committed before the main matrix; it does not change hypotheses, endpoints, seeds, arms, budget or decision rules.

| Item | Frozen specification |
| --- | --- |
| Model | Decoder-only Transformer, 6 layers, 5 heads × 64 dim, hidden 320, context 512, 8k BPE vocab, **10,104,960 parameters**; fp16 mixed precision |
| Dataset | TinyStories revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`; train 1,035,050 blocks (103,505/bucket), validation 10,558 blocks, test 10,477 blocks; tokenizer SHA-256 `19cd7037…c780d53` |
| Arms | **A** uniform random with replacement; **B** linear easy-to-hard; **C** linear hard-to-easy; **D** adaptive learning progress (smoothing β = 0.5, uniform mixing α = 0.2, floor 0.02, cap 0.25) |
| Seeds | 101, 202, 303; all four arms in a seed share identical initial weights; model/data/tokenizer/budget/compute fixed |
| Budget | `max_tokens = 25,000,000`; 1,525 steps × 16,384 tokens = **24,985,600 planned tokens** (48,800 block draws), dropout-free shared trainer |
| Evaluation | Fixed 1,024-block validation subset (524,288 targets) every 1M tokens at steps 62, 123, …, 1465 (24 evaluations); final full validation on all 10,558 blocks and full test on 10,477 blocks at step 1525 |
| Checkpoints | Every 5M tokens (steps 611, 916, 1221, retained) plus final (`keep_last: 3` + final) |
| Probes | Fixed train-only probe sets of 128 blocks/bucket (1,280 blocks total; probe seed 9001), excluded from gradient batches and the eligible sampling pool; 65,536 scored targets per bucket/evaluation |
| Primary endpoint | Final full-validation cross-entropy at step 1525 (nats/target, lower is better) |
| Confirmatory tests | H1 B vs A, H2 C vs A, H3 D vs A on primary; H4 B/C/D vs A on mean of the 24 periodic validation losses |
| Secondary/exploratory | Final full-test loss (descriptive); B vs C primary/periodic/test (exploratory) |
| Decision rule | Supported: mean improvement ≥ 0.02, all 3 seeds improve, two-sided paired t-test p < 0.05 (df = 2, tcrit = 4.3027). Suggestive: all 3 seeds improve and mean > 0, but either mean < 0.02 or p ≥ 0.05. Contrary: mean ≤ −0.02 with all 3 seeds worse. Otherwise Not supported. Exact sign-test p is reported; n = 3 means all p-values/CI are exploratory. |

The budget is much smaller than one pass over the training pool: 48,800 draws is **4.7% of one epoch** (1,035,050 blocks = 529,945,600 tokens). Therefore both sample coverage and repeat frequency are limited by design, not an implementation error.

## 2. Provenance, validation and integrity

All 12 expected main runs completed and passed independent validation. No run was excluded and no unexpected `main_` directory exists.

| Check | Result |
| --- | --- |
| Matrix report statuses | 12/12 `completed_validated`; 0 failed/incomplete; 0 pending; `all_valid = true` |
| Git provenance | Every run records commit `5ce272bb10e9ac5c774f9daf71c0ce3308cf8cfe`, `dirty: false` (matrix launched from a clean tree at that commit) |
| Reconstructed initial weights (CPU SHA-256) | Seed 101 `d455d563…6396aee`; seed 202 `8d21b2dc…02127e`; seed 303 `eb1e58fd…6069`; identical across arms within each seed and distinct across seeds |
| Frozen artifacts | Model config hash `48a2895c…b4`, candidate buckets SHA-1 `6a427de9…625`, probe sets SHA-1 `efcbc310…a8b`, probe seed 9001, 128 probe blocks/bucket in all runs |
| Per-run validation | `scripts/validate_run.py --run-dir results/<run>` exited 0 for all 12 runs (log: [`results/independent_validation.log`](../results/independent_validation.log)) |
| Analysis validation | `analysis.validate_results` independently re-validates every run, schedule/probe/exposure/adaptive replay and initial-state hash; `integrity.all_checks_passed = true` |
| Repository checks before analysis code integration | `pytest` 74 passed; `scripts/verify_stage4.py` and `scripts/verify_phase0.py` both passed at clean commit `5ce272b` |
| Tests after analysis package integration | 83 passed (`pytest -q`, 2026-12-27) |
| Runtime artifacts | 12 run directories preserved (~527 MB each including checkpoints); retained checkpoints `step_0000611`, `step_0000916`, `step_0001221`, `final` (~137.9 MB each); no completed run directory was overwritten |

Protocol deviations: none. The addendum covers engineering durability/resume behavior only and was committed before the main runs. The analysis package validates fingerprints, schedule generation, checksummed snapshots, final exposure totals, probe losses and adaptive updates; all seven analysis integrity checks passed (`exposure_rows_consistent`, `adaptive_checks_all_pass`, `adaptive_total_fallbacks = 0`, `adaptive_no_fallbacks`, `adaptive_and_a_probe_losses_identical_at_first_eval`, `B_C_intended_aggregate_nearly_identical`, `all_expected_6_confirmatory_tests_present`).

### Run inventory

| Run | Arm | Seed | Status | Final full-val loss | Val ppl | Final test loss | Wall time (s) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `main_A_seed101_25M` | A | 101 | completed | 2.383527 | 10.843 | 2.386556 | 469.6 |
| `main_B_seed101_25M` | B | 101 | completed | 2.372639 | 10.726 | 2.375202 | 444.5 |
| `main_C_seed101_25M` | C | 101 | completed | 2.387303 | 10.884 | 2.390478 | 451.8 |
| `main_D_seed101_25M` | D | 101 | completed | 2.380668 | 10.812 | 2.383692 | 412.1 |
| `main_A_seed202_25M` | A | 202 | completed | 2.401650 | 11.041 | 2.404137 | 471.1 |
| `main_B_seed202_25M` | B | 202 | completed | 2.395971 | 10.979 | 2.398744 | 442.9 |
| `main_C_seed202_25M` | C | 202 | completed | 2.409126 | 11.124 | 2.411774 | 435.6 |
| `main_D_seed202_25M` | D | 202 | completed | 2.402064 | 11.046 | 2.404426 | 433.5 |
| `main_A_seed303_25M` | A | 303 | completed | 2.367779 | 10.674 | 2.370621 | 438.7 |
| `main_B_seed303_25M` | B | 303 | completed | 2.353717 | 10.525 | 2.356236 | 420.8 |
| `main_C_seed303_25M` | C | 303 | completed | 2.375890 | 10.761 | 2.378905 | 435.4 |
| `main_D_seed303_25M` | D | 303 | completed | 2.366364 | 10.659 | 2.369092 | 428.2 |

Every run: 1,525 steps, 24,985,600 tokens seen, 26 evaluation records (24 periodic validation records at the frozen steps plus final full validation and test at step 1525), 25 sampler/evaluation records, 153 training metric records and 50 generation records.

## 3. Primary endpoint: final full-validation loss (H1–H3)

Cross-entropy is in nats per target token; lower is better.

| Arm | Seed 101 | Seed 202 | Seed 303 | Mean | SD (n−1) | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · uniform random | 2.383527 | 2.401650 | 2.367779 | **2.384318** | 0.016949 | 2.367779 | 2.401650 |
| B · easy-to-hard | 2.372639 | 2.395971 | 2.353717 | **2.374109** | 0.021166 | 2.353717 | 2.395971 |
| C · hard-to-easy | 2.387303 | 2.409126 | 2.375890 | **2.390773** | 0.016888 | 2.375890 | 2.409126 |
| D · adaptive | 2.380668 | 2.402064 | 2.366364 | **2.383032** | 0.017967 | 2.366364 | 2.402064 |

Per-seed paired improvements vs A (`I = L_A − L_X`; positive favors X):

| Hypothesis | Contrast | Seed 101 | Seed 202 | Seed 303 | Mean | SD | 95% t CI | t (df=2) | p | k improved | Sign-test p | Decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| H1 | B − A | +0.010887 | +0.005679 | +0.014062 | **+0.010209** | 0.004233 | [−0.000305, +0.020724] | +4.178 | 0.0528 | 3/3 | 0.250 | **Suggestive** |
| H2 | C − A | −0.003776 | −0.007476 | −0.008111 | **−0.006454** | 0.002341 | [−0.012270, −0.000639] | −4.775 | 0.0412 | 0/3 | 0.250 | **Not supported** |
| H3 | D − A | +0.002859 | −0.000414 | +0.001414 | **+0.001286** | 0.001640 | [−0.002788, +0.005360] | +1.358 | 0.3072 | 2/3 | 1.000 | **Not supported** |

Reading the primary result:

- **H1 (B vs A): Suggestive.** All three seeds improved; mean improvement 0.0102 nats (≈0.43% of A's 2.3843 loss; mean validation perplexity 10.74 vs 10.85). However, 0.0102 < 0.02 practical threshold, p = 0.0528 is just above 0.05, and the 95% CI includes zero. Under the frozen rule this is “all seeds improve, but threshold/p not both met” → **Suggestive**, not Supported.
- **H2 (C vs A): Not supported.** C was worse in all three seeds (mean −0.0065 nats, ≈0.27% higher loss; perplexity 10.92 vs 10.85), but mean harm is less than 0.02 nats, so the pre-registered “Contrary” criterion is not met. The rule label is Not supported; the descriptive direction is a small consistent degradation.
- **H3 (D vs A): Not supported.** Mean +0.0013 nats (≈0.05% of A), one seed negative, CI spans zero (p = 0.307). There is no evidence that this adaptive sampler changed final LM quality relative to uniform at this budget.

![Primary paired improvements and confidence intervals](../results/figures/fig05_paired_improvements_forest.png)

*Figure 5: paired improvements vs A for primary validation, H4 periodic validation and secondary test loss, with 95% t CIs (df = 2) and protocol labels. Forest values are in [`paired_contrasts.csv`](../results/analysis_main/paired_contrasts.csv).*

### Exploratory B vs C on the primary endpoint

Because B and C have mirror-image time schedules but nearly identical aggregate bucket frequencies, B vs C is informative about temporal direction, although it was not a confirmatory hypothesis.

| Contrast | Seed 101 | Seed 202 | Seed 303 | Mean | SD | 95% CI | t | p | B lower (of 3) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| B − C primary (negative favors B) | −0.014663 | −0.013155 | −0.022173 | **−0.016664** | 0.004831 | [−0.028663, −0.004664] | −5.975 | 0.0269 | 3/3 |

B also had lower mean time-averaged periodic loss than C by 0.022181 nats (p = 0.0062, B better 3/3) and lower test loss by 0.016992 nats (p = 0.0281, B lower 3/3). This supports following up duration/order mechanisms, not changing the confirmatory conclusion.

## 4. Secondary endpoint: final full-test loss (descriptive)

Test blocks were never used for training, scheduling, hyperparameter choice or difficulty calibration. Test loss is slightly higher than validation loss for every arm, as expected.

| Arm | Seed 101 | Seed 202 | Seed 303 | Mean | SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 2.386556 | 2.404137 | 2.370621 | **2.387105** | 0.016765 |
| B | 2.375202 | 2.398744 | 2.356236 | **2.376727** | 0.021295 |
| C | 2.390478 | 2.411774 | 2.378905 | **2.393719** | 0.016672 |
| D | 2.383692 | 2.404426 | 2.369092 | **2.385737** | 0.017756 |

| Contrast | Mean improvement vs A | SD | 95% CI | t | p | k improved | Rule label (descriptive, not confirmatory) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| B − A | +0.010377 | 0.004575 | [−0.000988, +0.021743] | +3.929 | 0.0591 | 3/3 | Suggestive |
| C − A | −0.006615 | 0.002355 | [−0.012464, −0.000765] | −4.866 | 0.0397 | 0/3 | Not supported |
| D − A | +0.001368 | 0.001583 | [−0.002565, +0.005301] | +1.496 | 0.2732 | 2/3 | Not supported |

The test contrasts mirror the validation contrasts in magnitude and sign: B is lower, C is higher, D is essentially tied with A. Test loss was not used to confirm H1–H3.

## 5. Learning efficiency: time-averaged periodic validation (H4)

H4 averages each run's 24 periodic validation losses on the fixed 1,024-block subset (steps 62…1465, 1M-token spacing), so it measures quality over the learning trajectory as well as at the end.

| Arm | Seed 101 | Seed 202 | Seed 303 | Mean | SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 2.940377 | 2.948615 | 2.929626 | **2.939539** | 0.009522 |
| B | 2.931198 | 2.939367 | 2.913565 | **2.928043** | 0.013187 |
| C | 2.949933 | 2.962657 | 2.938082 | **2.950224** | 0.012290 |
| D | 2.939025 | 2.950053 | 2.928873 | **2.939317** | 0.010593 |

| Hypothesis | Contrast | Seed 101 | Seed 202 | Seed 303 | Mean | SD | 95% t CI | t | p | k improved | Sign-test p | Decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| H4_B | B − A | +0.009179 | +0.009248 | +0.016061 | **+0.011496** | 0.003954 | [+0.001675, +0.021317] | +5.036 | 0.0372 | 3/3 | 0.250 | **Suggestive** |
| H4_C | C − A | −0.009556 | −0.014041 | −0.008457 | **−0.010685** | 0.002959 | [−0.018034, −0.003335] | −6.255 | 0.0246 | 0/3 | 0.250 | **Not supported** |
| H4_D | D − A | +0.001352 | −0.001437 | +0.000753 | **+0.000222** | 0.001468 | [−0.003425, +0.003870] | +0.262 | 0.8176 | 2/3 | 1.000 | **Not supported** |

H4_B is the only confirmatory contrast whose 95% CI excludes zero (p = 0.037), but its mean 0.0115 is still below the 0.02 practical threshold, so it is Suggestive, not Supported. H4_C is consistently negative (0/3 improve) yet below the 0.02 Contrary magnitude. H4_D is a near-perfect tie. The periodic curves (figures 1–3) show a modest B advantage emerging mid-training and a modest C penalty, with D tracking A almost exactly.

### Exploratory threshold crossings (first periodic evaluation at/below a loss level)

| Periodic loss level | A tokens (M) | B tokens (M) | C tokens (M) | D tokens (M) | Seeds reaching (A/B/C/D) |
| ---: | ---: | ---: | ---: | ---: | --- |
| 3.00 | 9.011 | 8.678 | 9.011 | 9.011 | 3/3 all arms |
| 2.75 | 12.009 | 11.676 | 12.009 | 12.009 | 3/3 all arms |
| 2.50 | 18.006 | 17.673 | 18.339 | 18.006 | 3/3 all arms |
| 2.40 | 23.003 | 22.004 | 23.503 | 23.003 | 2/3 all arms (mean includes only hits) |
| 2.30 | never | never | never | never | 0/3 all arms |

At 4.5, 4.0 and 3.5 nats all arms cross at the same evaluation steps (123, 184, 306; 2.015M, 3.015M, 5.014M tokens). Differences appear only at later thresholds: B crosses 2.50 about 0.33M tokens earlier than A and 2.40 about 1.0M tokens earlier, while C crosses 2.50 about 0.33M later. These crossings are descriptive and sparse (only 24 periodic evaluations, fixed 1,024-block subset).

### Training-loss caveat

The logged training loss curves (figure 6, [`train_loss_checkpoints.csv`](../results/analysis_main/train_loss_checkpoints.csv)) are **not** comparable across arms: each arm's training batches come from a different difficulty distribution and the curriculum changes over time. For example, C's final batches contain disproportionately easy examples (final logged training loss ~2.20) while B's final batches contain disproportionately hard examples (~2.56), yet their shared validation/test losses are close. Only validation/test losses rank arms.

## 6. Mechanism and schedule audits

### 6.1 What each sampler actually did to the bucket distribution

There are 10 frozen difficulty buckets (bucket 0 easiest mean block difficulty 3.363 → bucket 9 hardest 4.229), 103,505 train blocks each; 128 probe blocks per bucket are excluded from sampling, leaving 103,377 eligible blocks per bucket (1,033,770 total).

- **A** samples uniformly across eligible blocks → intended bucket probability 0.100 each by design.
- **B** ramps linearly from easiest to hardest over the 1,525-step horizon; **C** ramps in the mirror direction. Because the finite horizon has an odd number of steps, their aggregate intended frequencies are **nearly identical but not exactly equal**: max per-bucket difference 0.000127, L1 difference 0.000662. Both have a U-shaped aggregate distribution: intended bucket probabilities approximately `[0.1269, 0.1084, 0.0953, 0.0868, 0.0827, 0.0827, 0.0868, 0.0952, 0.1083, 0.1268]` (B; C is the mirror within 0.0001). Thus B/C vs A changes both **temporal order and aggregate bucket frequency**; the exploratory B vs C contrast is the cleaner (though imperfect and underpowered) temporal-direction contrast.
- **D** starts from uniform at the step-62 baseline evaluation, then updates after each evaluation from smoothed probe-loss learning progress with β = 0.5, mixes 20% uniform (α = 0.2), and projects to [0.02, 0.25]. In this matrix the returned probabilities stay close to uniform: per-seed probability range over all updates was 0.0909–0.1064 (seed 101), 0.0929–0.1068 (202), 0.0915–0.1077 (303); mean absolute deviation from 0.1 was ~0.0018. The final returned distribution at step 1525 (which affects no further draws) averaged `[0.0991, 0.1014, 0.0993, 0.0998, 0.1033, 0.0991, 0.0998, 0.1004, 0.0981, 0.0997]`. The floor/cap constraints were never active. All 3 runs have 25 trace events = 1 uniform baseline + 24 updates, 0 fallbacks, first update at step 123, last at step 1525, and replay checks pass. The small redistribution is why H3/H4_D are near-zero; this is a statement about the tested signal/formula at 25M tokens, not a general claim that adaptive sampling cannot help.

![Final cumulative bucket distributions](../results/figures/fig07_bucket_distributions.png)

*Figure 7: final cumulative actual bucket frequencies (bars, seed mean; circles = seeds) vs intended distribution (dashed) and uniform 0.1 (dotted). The `intended − actual` L1 errors are small (0.0134 B, 0.0132 C, 0.0128 D, 0.0123 A), showing the schedules were realized faithfully. Exact values are in [`bucket_distributions_final.csv`](../results/analysis_main/bucket_distributions_final.csv).*

![Adaptive sampler probabilities](../results/figures/fig09_adaptive_probabilities.png)

*Figure 9: arm D's returned bucket probabilities at each evaluation (top; faint = seeds, bold = seed mean) and final intended distribution (bottom). The trace remains within roughly 0.091–0.108; the step-1525 final update affects no subsequent draws.*

### 6.2 Exposure and coverage audit

All runs used 48,800 block draws from the 1,033,770-block eligible pool. Values below are means ± sample SD across three seeds (final cumulative exposure from `summary.sampler_final_stats.exposure`; independently checked against `sampled_ids.jsonl`):

| Metric | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Unique blocks drawn | 47,674.7 ± 29.7 | 47,635.3 ± 20.0 | 47,651.0 ± 27.2 | 47,692.0 ± 44.9 |
| Unique fraction of eligible pool | 0.046117 ± 0.000029 | 0.046079 ± 0.000019 | 0.046094 ± 0.000026 | 0.046134 ± 0.000043 |
| Never-seen fraction of eligible pool | 0.953883 ± 0.000029 | 0.953921 ± 0.000019 | 0.953906 ± 0.000026 | 0.953866 ± 0.000043 |
| Repeat-draw rate | 0.023060 ± 0.000609 | 0.023866 ± 0.000411 | 0.023545 ± 0.000558 | 0.022705 ± 0.000920 |
| Exposure entropy (nats) | 10.763331 ± 0.000808 | 10.762212 ± 0.000590 | 10.762650 ± 0.000854 | 10.763815 ± 0.001274 |
| Max exposure (draws of one block) | 3.7 ± 0.6 | 3.3 ± 0.6 | 3.3 ± 0.6 | 3.3 ± 0.6 |
| Max / mean exposure | 77.7 ± 12.2 | 70.6 ± 12.2 | 70.6 ± 12.2 | 70.6 ± 12.2 |
| L1 intended vs actual bucket dist. | 0.012309 ± 0.006090 | 0.013412 ± 0.004249 | 0.013155 ± 0.004163 | 0.012806 ± 0.006499 |
| L1 intended vs uniform bucket dist. | 0.000000 | 0.140892 | 0.140892 | 0.005977 ± 0.000364 |
| L1 actual vs uniform bucket dist. | 0.012309 ± 0.006090 | 0.140519 ± 0.003428 | 0.141680 ± 0.006569 | 0.014071 ± 0.003407 |

Key points: all arms draw only ~4.6% of the eligible blocks, ~95.4% are never seen, repeats are ~2.3%, and block-level exposure entropy is ~10.76 nats versus the uniform-over-eligible-pool maximum ln(1,033,770) ≈ 13.85 nats. A, B, C and D have nearly identical coverage and exposure-concentration trajectories (figure 8) because the bucket-level schedules only redistribute a sparse 48,800-draw sample. Within-bucket draws remain uniform with replacement. The L1 intended-vs-actual errors are at the level expected from finite multinomial sampling, not a sampler defect or a large deviation from the designed schedules.

Mean per-evaluation temporal schedule deviation from uniform (L1 of instantaneous intended distribution vs 0.1/bucket) is A 0.0000, B 0.2930, C 0.2930, D 0.0179. The exploratory run-level correlations between schedule deviation/concentration and improvement (figure 11; [`schedule_concentration_runs.csv`](../results/analysis_main/schedule_concentration_runs.csv)) are weak and confounded with arm identity; they are descriptive only and not causal evidence.

### 6.3 Probe-loss audit

The frozen train-only probe sets (128 blocks/bucket, disjoint across buckets, never used in gradients) evaluate the same 65,536 targets per bucket per evaluation for every arm. All arms improve substantially on all buckets, with bucket 9 hardest throughout (figure 10; [`probe_loss_by_arm_bucket.csv`](../results/analysis_main/probe_loss_by_arm_bucket.csv)). First-to-final probe-loss reductions are 2.35–2.54 nats for A, 2.40–2.49 for B, 2.32–2.59 for C and 2.35–2.54 for D. Final probe losses are close across arms (bucket 0: 1.956 A, 1.956 B, 1.950 C, 1.954 D; bucket 9: 2.948 A, 2.924 B, 2.964 C, 2.948 D), consistent with the small final validation differences. A and D have exactly identical probe losses at the first evaluation (max |diff| = 0.0 for every seed), as required by identical initial weights and identical uniform sampling for the first 62 batches; the only difference before the first evaluation update is D's baseline uniform distribution.

| Arm | First eval probe loss bucket 0 → 9 | Final eval probe loss bucket 0 → 9 |
| --- | ---: | ---: |
| A | 4.4923 → 5.3006 | 1.9556 → 2.9483 |
| B | 4.4462 → 5.3240 | 1.9557 → 2.9242 |
| C | 4.5436 → 5.2869 | 1.9499 → 2.9643 |
| D | 4.4923 → 5.3006 | 1.9538 → 2.9480 |

## 7. Compute, memory and cost

All 12 runs were executed sequentially on the same RTX 2070 Super 8 GB host. Timing is descriptive and includes host/I/O variation; sampler-only time was not instrumented separately.

| Arm | Wall time (s) | Train/non-eval (s) | Evaluation (s) | Post-train finalization (s) | Overall tokens/s | Peak VRAM allocated (MiB) | Max reserved (MiB) | Peak RSS (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 459.8 ± 18.3 | 276.7 ± 12.2 | 168.6 ± 8.2 | 14.50 ± 17.66 | 54,400 ± 2,215 | 4,457.4 | 4,910 | 1,582.6 ± 0.5 |
| B | 436.1 ± 13.2 | 268.1 ± 15.6 | 164.0 ± 1.6 | 3.99 ± 3.22 | 57,330 ± 1,771 | 4,457.4 | 4,910 | 1,585.6 ± 5.3 |
| C | 440.9 ± 9.4 | 271.6 ± 9.7 | 166.0 ± 1.9 | 3.40 ± 2.45 | 56,682 ± 1,196 | 4,457.4 | 4,910 | 1,580.2 ± 3.1 |
| D | 424.6 ± 11.2 | 255.9 ± 10.2 | 165.9 ± 3.5 | 2.79 ± 1.98 | 58,873 ± 1,567 | 4,457.4 | 4,910 | 1,582.8 ± 2.5 |

Per-run wall time ranged from 412.1 s to 471.1 s (~6.9–7.9 min), of which ~164–178 s was evaluation on the 24 periodic checks plus full validation and test. Peak allocated VRAM was identical (4,457.4 MiB) and reserved memory 4,910 MiB on an 8,192 MiB device; peak RSS ~1.58 GB. Variation in non-eval time and finalization is consistent with run/host scheduling and I/O (e.g. A seed 101 finalization 34.8 s vs ~3–6 s in other runs), not an evaluated property of the samplers. See figure 12 and [`compute_runs.csv`](../results/analysis_main/compute_runs.csv).

## 8. Figures

All figures are generated programmatically from the independently validated dataset; captions and exact source fields are in [`results/figures/manifest.json`](../results/figures/manifest.json).

| # | Figure | What it shows |
| ---: | --- | --- |
| 1 | [`fig01_validation_curves_by_seed.png`](../results/figures/fig01_validation_curves_by_seed.png) | Periodic validation loss by arm and seed on the fixed 1,024-block subset |
| 2 | [`fig02_validation_curves_by_arm.png`](../results/figures/fig02_validation_curves_by_arm.png) | Seed-averaged periodic validation loss ± 1 SD across 3 seeds |
| 3 | [`fig03_validation_vs_wallclock.png`](../results/figures/fig03_validation_vs_wallclock.png) | Periodic validation loss vs cumulative wall-clock time (descriptive) |
| 4 | [`fig04_final_losses_paired.png`](../results/figures/fig04_final_losses_paired.png) | Final validation and test loss, paired by seed, mean ± SD |
| 5 | [`fig05_paired_improvements_forest.png`](../results/figures/fig05_paired_improvements_forest.png) | Paired improvements vs A with 95% CIs and decisions (primary, H4, test) |
| 6 | [`fig06_training_loss.png`](../results/figures/fig06_training_loss.png) | Logged training loss curves and fixed-token checkpoints (not cross-arm comparable) |
| 7 | [`fig07_bucket_distributions.png`](../results/figures/fig07_bucket_distributions.png) | Final actual vs intended bucket distributions |
| 8 | [`fig08_exposure_trajectory.png`](../results/figures/fig08_exposure_trajectory.png) | Cumulative coverage and exposure entropy over training |
| 9 | [`fig09_adaptive_probabilities.png`](../results/figures/fig09_adaptive_probabilities.png) | Arm D adaptive bucket probabilities across evaluations |
| 10 | [`fig10_probe_loss_heatmaps.png`](../results/figures/fig10_probe_loss_heatmaps.png) | Fixed train-only probe losses by bucket and evaluation |
| 11 | [`fig11_improvement_vs_schedule.png`](../results/figures/fig11_improvement_vs_schedule.png) | Exploratory schedule-deviation vs improvement scatter/correlations |
| 12 | [`fig12_compute.png`](../results/figures/fig12_compute.png) | Wall-clock breakdown, throughput and memory |

The analysis tables underlying all numbers and figures are in [`results/analysis_main/`](../results/analysis_main): `runs.csv`, `arm_seed_endpoints.csv`, `paired_contrasts.csv`, `paired_per_seed.csv`, `periodic_validation.csv`, `loss_threshold_crossings.csv`, `train_loss_checkpoints.csv`, `bucket_distributions_final.csv`, `exposure_final.csv`, `exposure_history.csv`, `probe_losses_long.csv`, `probe_loss_by_arm_bucket.csv`, `adaptive_events_long.csv`, `adaptive_final_distribution.csv`, `compute_runs.csv`, `generations.csv`, `schedule_concentration_runs.csv`, and `summary_tables.md`.

## 9. Cautious interpretation and limitations

1. **No “Supported” result.** Under the frozen decision rule, H1 and H4_B are Suggestive because all three seeds improve but the mean improvement is below the 0.02-nat practical threshold (and H1's p = 0.0528 is just above 0.05). This is not a demonstration of a practically meaningful curriculum gain. The small effect (~0.01 nats, roughly 0.4% of validation loss) may matter for follow-up questions, but the protocol explicitly separates Suggestive from Supported.
2. **Low power and multiplicity.** n = 3 paired seeds gives df = 2, a large t critical value (4.303), wide intervals and coarse exact sign-test p-values (0.25 for 3/3; 1.0 for 2/3). Six confirmatory tests plus exploratory B vs C were examined; no multiplicity adjustment was pre-registered. Treat all p-values, CIs and labels as exploratory rather than definitive.
3. **H2 is “Not supported”, not “Contrary”.** C's degradation is consistent across all three seeds and the test set, but its mean magnitude (0.0065 nats) is below the pre-declared 0.02-nat Contrary threshold. It is evidence against expecting a meaningful gain from hard-to-easy ordering at this scale, not proof of a large harm.
4. **H3 is a null result for one adaptive configuration.** Arm D's returned distribution stayed nearly uniform (probabilities ~0.091–0.108, floor/cap never active), so the experiment barely varied the adaptive distribution. H3 does not rule out other adaptive objectives, hyperparameters, probe designs or longer-horizon feedback. The near-null is explained mechanically by the tiny redistribution, not by a failure of the shared trainer.
5. **Confounds in B/C vs A.** B/C aggregate bucket frequencies are non-uniform and nearly identical to each other, whereas A is uniform. Thus B vs A and C vs A combine temporal order with a change in aggregate example frequency/weighting; the near-identical aggregate distributions make B vs C the cleaner temporal-direction contrast, but B and C still have a tiny finite-horizon asymmetry (max bucket diff 1.27e-4) and neither is an exposure-matched randomized control. A Parts VI–VII static-distribution/exposure-matched follow-up is needed before attributing effects to ordering alone.
6. **Single scale, dataset and short horizon.** Result applies to one 10.1M-parameter model, TinyStories, one 8k tokenizer, one 25M-token budget (4.7% of an epoch), in-distribution validation/test, and no OOD or downstream evaluation. Longer budgets, larger models/datasets and OOD generalization are untested.
7. **Difficulty proxy.** Buckets come from a small 1.68M-parameter reference model trained on 2.1M tokens of 4,096 train blocks (0.4% of train tokens); “easy” and “hard” are relative to that reference, not absolute difficulty or human judgment. Reference training saw no validation/test data.
8. **Measurement scope.** Only loss/ppl, fixed probes, exposure, adaptive trace and compute were audited. No gradient/representation instrumentation, sample-efficiency-by-task-family, generation-quality blind rating or optimizer/architecture variants were run; generation samples are archived in [`generations.csv`](../results/analysis_main/generations.csv) but are not evidence of quality.
9. **Timing is descriptive.** Runs were sequential on one GPU and host; evaluation and finalization times vary for non-sampler reasons. No claim is made that any arm trains faster per token or is cheaper in wall-clock time; sampler-only cost was not separately instrumented.

## 10. Next steps (not started here)

The confirmatory main matrix is complete and frozen; follow-up research should be predeclared and committed before running, and must not retroactively alter this report. Planned follow-up parts from the updated roadmap:

- **Part VI — Mechanism / static-distribution controls:** run static non-uniform bucket distributions with the same aggregate frequencies as B/C, plus exposure-matched controls, to separate temporal order from aggregate frequency/exposure.
- **Part VII — Exposure-matched randomized control and adaptive ablations:** randomized exposure-matched schedules, adaptive learning-progress objective/hyperparameter ablations (smoothing, mixing, floor/cap), and sanity checks where adaptive redistribution is guaranteed to vary.
- **Part VIII — Longer budgets, representation/gradient instrumentation:** multi-epoch/longer token horizons and gradient/representation diagnostics explaining when order matters.
- **Part IX — Generalization:** larger model/data scales, other datasets/tokenizers and OOD/downstream evaluations.
- **Part X–XI — Literature/release:** systematic literature positioning and public release of code, protocols and derived artifacts (not raw run dirs/checkpoints by default).

Until those predeclared follow-ups exist, the defensible conclusion is: **in this frozen 12-run matrix, easy-to-hard sampling showed a small, consistent but below-threshold and only suggestive improvement over uniform random sampling; hard-to-easy was mildly worse; the tested adaptive rule was essentially uniform and null; and no sampler produced a Supported practical learning-efficiency gain.**

## 11. Reproduce the analysis

From the repository root with the 12 completed run directories under `results/`, `data/` and `artifacts/` present:

```bash
.venv/Scripts/python -m pytest -q
.venv/Scripts/python scripts/verify_stage4.py
.venv/Scripts/python scripts/verify_phase0.py
.venv/Scripts/python scripts/validate_run.py --run-dir results/main_A_seed101_25M
# ... repeat validate_run.py for all 12 run dirs ...
.venv/Scripts/python -m analysis.validate_results
.venv/Scripts/python -m analysis.report
```

`python -m analysis.report` independently validates all 12 runs (including CPU reconstruction of initial weights), checks schedule/probe/exposure/adaptive replay, writes `results/analysis_main.json` (combined validated dataset + derived analysis), the 17 CSV tables, regenerates the 12 figures and manifest, and rebuilds `results/analysis_main/summary_tables.md`. `python -m analysis.validate_results` alone writes the validated dataset to `results/validated_main_dataset.json` and does not clobber the combined report artifact. Tests for the analysis package use a fully synthetic 12-run fixture and do not depend on the gitignored multi-GB run directories.
