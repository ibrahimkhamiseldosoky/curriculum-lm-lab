# Main matrix: computed summary tables

Generated programmatically by `python -m analysis.report` from the validated dataset; these tables feed `docs/main_experiment_report.md`. All losses are cross-entropy in nats per target token (lower is better); paired improvement `I_X(s) = L_A(s) - L_X(s)` is positive when arm X is better.

## Provenance and inventory

- Validated runs: 12 / 12; all checks passed: True
- Expected frozen commit: `5ce272bb10e9ac5c774f9daf71c0ce3308cf8cfe`; recorded commits: ['5ce272bb10e9ac5c774f9daf71c0ce3308cf8cfe']; dirty values: [False]
- Reconstructed initial state hashes by seed: `{"101": "d455d563750c42e1f3ecf930f12004c3648fc55e070df97c3ffb21c5d6396aee", "202": "8d21b2dc4f8e8dfa677a9edf97cd77a3490cf8d53d8dd1b6ff652b2b6602127e", "303": "eb1e58fd61266344b2890e0ef708f2ca954cd2bb8b030e58e3354e91856a6069"}`
- All arms share initial weights per seed: True

| run | arm | seed | status | commit | dirty | final val loss | val ppl | final test loss | wall s | peak VRAM MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main_A_seed101_25M | A | 101 | completed | 5ce272b | False | 2.383527 | 10.843 | 2.386556 | 469.6 | 4457.4 |
| main_B_seed101_25M | B | 101 | completed | 5ce272b | False | 2.372639 | 10.726 | 2.375202 | 444.5 | 4457.4 |
| main_C_seed101_25M | C | 101 | completed | 5ce272b | False | 2.387303 | 10.884 | 2.390478 | 451.8 | 4457.4 |
| main_D_seed101_25M | D | 101 | completed | 5ce272b | False | 2.380668 | 10.812 | 2.383692 | 412.1 | 4457.4 |
| main_A_seed202_25M | A | 202 | completed | 5ce272b | False | 2.401650 | 11.041 | 2.404137 | 471.1 | 4457.4 |
| main_B_seed202_25M | B | 202 | completed | 5ce272b | False | 2.395971 | 10.979 | 2.398744 | 442.9 | 4457.4 |
| main_C_seed202_25M | C | 202 | completed | 5ce272b | False | 2.409126 | 11.124 | 2.411774 | 435.6 | 4457.4 |
| main_D_seed202_25M | D | 202 | completed | 5ce272b | False | 2.402064 | 11.046 | 2.404426 | 433.5 | 4457.4 |
| main_A_seed303_25M | A | 303 | completed | 5ce272b | False | 2.367779 | 10.674 | 2.370621 | 438.7 | 4457.4 |
| main_B_seed303_25M | B | 303 | completed | 5ce272b | False | 2.353717 | 10.525 | 2.356236 | 420.8 | 4457.4 |
| main_C_seed303_25M | C | 303 | completed | 5ce272b | False | 2.375890 | 10.761 | 2.378905 | 435.4 | 4457.4 |
| main_D_seed303_25M | D | 303 | completed | 5ce272b | False | 2.366364 | 10.659 | 2.369092 | 428.2 | 4457.4 |

## Primary endpoint: final full-validation loss (H1–H3)

| arm | seed 101 | seed 202 | seed 303 | mean | SD (n−1) | min | max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 2.383527 | 2.401650 | 2.367779 | 2.384318 | 0.016949 | 2.367779 | 2.401650 |
| B | 2.372639 | 2.395971 | 2.353717 | 2.374109 | 0.021166 | 2.353717 | 2.395971 |
| C | 2.387303 | 2.409126 | 2.375890 | 2.390773 | 0.016888 | 2.375890 | 2.409126 |
| D | 2.380668 | 2.402064 | 2.366364 | 2.383032 | 0.017967 | 2.366364 | 2.402064 |

### H1–H3 paired contrasts vs arm A

| hyp | contrast | I(101) / I(202) / I(303) | mean I | SD | 95% t CI | t (df=2) | p | k improved | sign-test p | decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H1 | B−A | +0.010887 / +0.005679 / +0.014062 | +0.010209 | 0.004233 | [-0.000305, +0.020724] | +4.178 | 0.0528 | 3/3 | 0.250 | Suggestive |
| H2 | C−A | -0.003776 / -0.007476 / -0.008111 | -0.006454 | 0.002341 | [-0.012270, -0.000639] | -4.775 | 0.0412 | 0/3 | 0.250 | Not supported |
| H3 | D−A | +0.002859 / -0.000414 / +0.001414 | +0.001286 | 0.001640 | [-0.002788, +0.005360] | +1.358 | 0.3072 | 2/3 | 1.000 | Not supported |

### Exploratory B vs C (primary endpoint; L_B − L_C, negative favors B)

| seeds | L_B − L_C per seed | mean | SD | 95% CI | t | p | B lower k/3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101/202/303 | -0.014663 / -0.013155 / -0.022173 | -0.016664 | 0.004831 | [-0.028663, -0.004664] | -5.975 | 0.0269 | 3/3 |

## H4: time-averaged periodic validation loss (24 fixed-subset evals)

| arm | seed 101 | seed 202 | seed 303 | mean | SD (n−1) | min | max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 2.940377 | 2.948615 | 2.929626 | 2.939539 | 0.009522 | 2.929626 | 2.948615 |
| B | 2.931198 | 2.939367 | 2.913565 | 2.928043 | 0.013187 | 2.913565 | 2.939367 |
| C | 2.949933 | 2.962657 | 2.938082 | 2.950224 | 0.012290 | 2.938082 | 2.962657 |
| D | 2.939025 | 2.950053 | 2.928873 | 2.939317 | 0.010593 | 2.928873 | 2.950053 |

### H4 paired contrasts vs arm A

| hyp | contrast | I(101) / I(202) / I(303) | mean I | SD | 95% t CI | t (df=2) | p | k improved | sign-test p | decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H4_B | B−A | +0.009179 / +0.009248 / +0.016061 | +0.011496 | 0.003954 | [+0.001675, +0.021317] | +5.036 | 0.0372 | 3/3 | 0.250 | Suggestive |
| H4_C | C−A | -0.009556 / -0.014041 / -0.008457 | -0.010685 | 0.002959 | [-0.018034, -0.003335] | -6.255 | 0.0246 | 0/3 | 0.250 | Not supported |
| H4_D | D−A | +0.001352 / -0.001437 / +0.000753 | +0.000222 | 0.001468 | [-0.003425, +0.003870] | +0.262 | 0.8176 | 2/3 | 1.000 | Not supported |

### Best periodic validation loss by arm (exploratory secondary)

| arm | seed | best periodic loss | ppl | step | tokens | wall s at eval |
| --- | --- | --- | --- | --- | --- | --- |
| A | 101 | 2.393843 | 10.956 | 1465 | 24.0026M | 385.9 |
| A | 202 | 2.409186 | 11.125 | 1465 | 24.0026M | 419.2 |
| A | 303 | 2.377928 | 10.783 | 1465 | 24.0026M | 384.9 |
| B | 101 | 2.383323 | 10.841 | 1465 | 24.0026M | 397.6 |
| B | 202 | 2.401414 | 11.039 | 1465 | 24.0026M | 388.1 |
| B | 303 | 2.361603 | 10.608 | 1465 | 24.0026M | 368.2 |
| C | 101 | 2.396683 | 10.987 | 1465 | 24.0026M | 399.5 |
| C | 202 | 2.416841 | 11.210 | 1465 | 24.0026M | 386.4 |
| C | 303 | 2.382894 | 10.836 | 1465 | 24.0026M | 382.7 |
| D | 101 | 2.391728 | 10.932 | 1465 | 24.0026M | 360.6 |
| D | 202 | 2.408229 | 11.114 | 1465 | 24.0026M | 383.6 |
| D | 303 | 2.377105 | 10.774 | 1465 | 24.0026M | 377.3 |

## Secondary endpoint: final full-test loss

| arm | seed 101 | seed 202 | seed 303 | mean | SD (n−1) |
| --- | --- | --- | --- | --- | --- |
| A | 2.386556 | 2.404137 | 2.370621 | 2.387105 | 0.016765 |
| B | 2.375202 | 2.398744 | 2.356236 | 2.376727 | 0.021295 |
| C | 2.390478 | 2.411774 | 2.378905 | 2.393719 | 0.016672 |
| D | 2.383692 | 2.404426 | 2.369092 | 2.385737 | 0.017756 |

| contrast | I(101) / I(202) / I(303) | mean I | SD | 95% t CI | t (df=2) | p | k improved | sign-test p | rule label (descriptive) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B−A | +0.011354 / +0.005393 / +0.014385 | +0.010377 | 0.004575 | [-0.000988, +0.021743] | +3.929 | 0.0591 | 3/3 | 0.250 | Suggestive |
| C−A | -0.003921 / -0.007638 / -0.008284 | -0.006615 | 0.002355 | [-0.012464, -0.000765] | -4.866 | 0.0397 | 0/3 | 0.250 | Not supported |
| D−A | +0.002864 / -0.000290 / +0.001529 | +0.001368 | 0.001583 | [-0.002565, +0.005301] | +1.496 | 0.2732 | 2/3 | 1.000 | Not supported |

## Training loss at fixed token checkpoints (mean across seeds)

| arm | 5M tokens | 10M tokens | 15M tokens | 20M tokens | 24.9856M tokens |
| --- | --- | --- | --- | --- | --- |
| A | 3.4564 | 2.8487 | 2.5935 | 2.4539 | 2.4030 |
| B | 3.3652 | 2.8060 | 2.6215 | 2.5426 | 2.5604 |
| C | 3.5708 | 2.8977 | 2.5702 | 2.3690 | 2.2037 |
| D | 3.4553 | 2.8484 | 2.5930 | 2.4532 | 2.4001 |

Final logged training loss (step 1525; mean ± SD): A 2.4030 ± 0.0544; B 2.5604 ± 0.0475; C 2.2037 ± 0.0142; D 2.4001 ± 0.0620

### Exploratory loss-threshold crossing times (first periodic eval at/below threshold)

| loss threshold | A | B | C | D |
| --- | --- | --- | --- | --- |
| 4.50 | 3/3; mean 2.015M tokens (step 123.0); wall 0.5 min | 3/3; mean 2.015M tokens (step 123.0); wall 0.5 min | 3/3; mean 2.015M tokens (step 123.0); wall 0.5 min | 3/3; mean 2.015M tokens (step 123.0); wall 0.5 min |
| 4.00 | 3/3; mean 3.015M tokens (step 184.0); wall 0.7 min | 3/3; mean 3.015M tokens (step 184.0); wall 0.7 min | 3/3; mean 3.015M tokens (step 184.0); wall 0.8 min | 3/3; mean 3.015M tokens (step 184.0); wall 0.7 min |
| 3.50 | 3/3; mean 5.014M tokens (step 306.0); wall 1.2 min | 3/3; mean 5.014M tokens (step 306.0); wall 1.2 min | 3/3; mean 5.014M tokens (step 306.0); wall 1.3 min | 3/3; mean 5.014M tokens (step 306.0); wall 1.2 min |
| 3.00 | 3/3; mean 9.011M tokens (step 550.0); wall 2.4 min | 3/3; mean 8.678M tokens (step 529.7); wall 2.2 min | 3/3; mean 9.011M tokens (step 550.0); wall 2.3 min | 3/3; mean 9.011M tokens (step 550.0); wall 2.2 min |
| 2.75 | 3/3; mean 12.009M tokens (step 733.0); wall 3.4 min | 3/3; mean 11.676M tokens (step 712.7); wall 3.1 min | 3/3; mean 12.009M tokens (step 733.0); wall 3.1 min | 3/3; mean 12.009M tokens (step 733.0); wall 3.1 min |
| 2.50 | 3/3; mean 18.006M tokens (step 1099.0); wall 5.1 min | 3/3; mean 17.673M tokens (step 1078.7); wall 4.8 min | 3/3; mean 18.339M tokens (step 1119.3); wall 4.8 min | 3/3; mean 18.006M tokens (step 1099.0); wall 4.7 min |
| 2.40 | 2/3; mean 23.003M tokens (step 1404.0); wall 6.2 min | 2/3; mean 22.004M tokens (step 1343.0); wall 5.9 min | 2/3; mean 23.503M tokens (step 1434.5); wall 6.4 min | 2/3; mean 23.003M tokens (step 1404.0); wall 5.9 min |
| 2.30 | 0/3 (never) | 0/3 (never) | 0/3 (never) | 0/3 (never) |

## Final exposure audit (1,033,770 eligible blocks; 48,800 draws/run)

| metric (mean ± SD across 3 seeds) | A | B | C | D |
| --- | --- | --- | --- | --- |
| unique blocks | 47674.7 ± 29.7 | 47635.3 ± 20.0 | 47651.0 ± 27.2 | 47692.0 ± 44.9 |
| unique fraction | 0.046117 ± 0.000029 | 0.046079 ± 0.000019 | 0.046094 ± 0.000026 | 0.046134 ± 0.000043 |
| never-seen fraction | 0.953883 ± 0.000029 | 0.953921 ± 0.000019 | 0.953906 ± 0.000026 | 0.953866 ± 0.000043 |
| repeat rate | 0.023060 ± 0.000609 | 0.023866 ± 0.000411 | 0.023545 ± 0.000558 | 0.022705 ± 0.000920 |
| exposure entropy (nats) | 10.763331 ± 0.000808 | 10.762212 ± 0.000590 | 10.762650 ± 0.000854 | 10.763815 ± 0.001274 |
| bucket entropy (nats) | 2.302446 ± 0.000122 | 2.290193 ± 0.000908 | 2.289994 ± 0.001230 | 2.302414 ± 0.000083 |
| max exposure | 3.7 ± 0.6 | 3.3 ± 0.6 | 3.3 ± 0.6 | 3.3 ± 0.6 |
| max/mean exposure | 77.67 ± 12.23 | 70.61 ± 12.23 | 70.61 ± 12.23 | 70.61 ± 12.23 |
| L1 intended vs actual | 0.012309 ± 0.006090 | 0.013412 ± 0.004249 | 0.013155 ± 0.004163 | 0.012806 ± 0.006499 |
| intended vs uniform L1 | 0.000000 ± 0.000000 | 0.140892 ± 0.000000 | 0.140892 ± 0.000000 | 0.005977 ± 0.000364 |
| actual vs uniform L1 | 0.012309 ± 0.006090 | 0.140519 ± 0.003428 | 0.141680 ± 0.006569 | 0.014071 ± 0.003407 |

### Final intended vs actual bucket probabilities (mean across seeds)

| bucket (intended / actual) | A | B | C | D |
| --- | --- | --- | --- | --- |
| bucket_00 | 0.1000 / 0.0996 | 0.1269 / 0.1261 | 0.1268 / 0.1267 | 0.0996 / 0.0992 |
| bucket_01 | 0.1000 / 0.1003 | 0.1084 / 0.1080 | 0.1083 / 0.1082 | 0.1006 / 0.1008 |
| bucket_02 | 0.1000 / 0.0995 | 0.0953 / 0.0949 | 0.0952 / 0.0944 | 0.1002 / 0.0996 |
| bucket_03 | 0.1000 / 0.0995 | 0.0868 / 0.0863 | 0.0868 / 0.0860 | 0.1007 / 0.1001 |
| bucket_04 | 0.1000 / 0.1015 | 0.0827 / 0.0842 | 0.0827 / 0.0846 | 0.1000 / 0.1016 |
| bucket_05 | 0.1000 / 0.0998 | 0.0827 / 0.0834 | 0.0827 / 0.0829 | 0.1008 / 0.1008 |
| bucket_06 | 0.1000 / 0.0993 | 0.0868 / 0.0862 | 0.0868 / 0.0860 | 0.1006 / 0.0997 |
| bucket_07 | 0.1000 / 0.0995 | 0.0952 / 0.0948 | 0.0953 / 0.0952 | 0.1002 / 0.0997 |
| bucket_08 | 0.1000 / 0.1009 | 0.1083 / 0.1091 | 0.1084 / 0.1089 | 0.0993 / 0.1007 |
| bucket_09 | 0.1000 / 0.1000 | 0.1268 / 0.1271 | 0.1269 / 0.1271 | 0.0981 / 0.0977 |

Temporal schedule deviation (mean per-eval L1 of instantaneous intended distribution vs uniform, mean across seeds): A 0.0000; B 0.2930; C 0.2930; D 0.0179

B vs C aggregate intended frequency difference: max per-bucket difference 0.000127, L1 0.000662 (nearly identical finite-horizon asymmetry; both still far from uniform)

## Fixed train-only probe losses (nats/target; 128 blocks = 65,536 targets per bucket/eval)

| arm | bucket | first eval mean | final eval mean | final SD | reduction (first−final) |
| --- | --- | --- | --- | --- | --- |
| A | bucket_00 | 4.4923 | 1.9556 | 0.0173 | 2.5367 |
| A | bucket_01 | 4.6142 | 2.0887 | 0.0167 | 2.5255 |
| A | bucket_02 | 4.6808 | 2.1877 | 0.0180 | 2.4930 |
| A | bucket_03 | 4.7514 | 2.2590 | 0.0174 | 2.4924 |
| A | bucket_04 | 4.7948 | 2.3204 | 0.0166 | 2.4744 |
| A | bucket_05 | 4.8619 | 2.3850 | 0.0179 | 2.4769 |
| A | bucket_06 | 4.9276 | 2.4721 | 0.0155 | 2.4555 |
| A | bucket_07 | 4.9962 | 2.5571 | 0.0170 | 2.4392 |
| A | bucket_08 | 5.0791 | 2.6827 | 0.0189 | 2.3964 |
| A | bucket_09 | 5.3006 | 2.9483 | 0.0134 | 2.3523 |
| B | bucket_00 | 4.4462 | 1.9557 | 0.0232 | 2.4906 |
| B | bucket_01 | 4.5780 | 2.0855 | 0.0213 | 2.4926 |
| B | bucket_02 | 4.6518 | 2.1808 | 0.0230 | 2.4710 |
| B | bucket_03 | 4.7297 | 2.2485 | 0.0210 | 2.4811 |
| B | bucket_04 | 4.7750 | 2.3117 | 0.0207 | 2.4633 |
| B | bucket_05 | 4.8487 | 2.3741 | 0.0225 | 2.4747 |
| B | bucket_06 | 4.9185 | 2.4600 | 0.0210 | 2.4585 |
| B | bucket_07 | 4.9952 | 2.5419 | 0.0213 | 2.4532 |
| B | bucket_08 | 5.0854 | 2.6646 | 0.0230 | 2.4208 |
| B | bucket_09 | 5.3240 | 2.9242 | 0.0187 | 2.3998 |
| C | bucket_00 | 4.5436 | 1.9499 | 0.0194 | 2.5937 |
| C | bucket_01 | 4.6574 | 2.0879 | 0.0163 | 2.5694 |
| C | bucket_02 | 4.7151 | 2.1899 | 0.0162 | 2.5251 |
| C | bucket_03 | 4.7790 | 2.2620 | 0.0164 | 2.5171 |
| C | bucket_04 | 4.8190 | 2.3272 | 0.0177 | 2.4919 |
| C | bucket_05 | 4.8789 | 2.3917 | 0.0176 | 2.4872 |
| C | bucket_06 | 4.9394 | 2.4811 | 0.0158 | 2.4582 |
| C | bucket_07 | 5.0037 | 2.5685 | 0.0166 | 2.4353 |
| C | bucket_08 | 5.0817 | 2.6924 | 0.0173 | 2.3893 |
| C | bucket_09 | 5.2869 | 2.9643 | 0.0157 | 2.3225 |
| D | bucket_00 | 4.4923 | 1.9538 | 0.0182 | 2.5386 |
| D | bucket_01 | 4.6142 | 2.0877 | 0.0183 | 2.5265 |
| D | bucket_02 | 4.6808 | 2.1860 | 0.0192 | 2.4948 |
| D | bucket_03 | 4.7514 | 2.2564 | 0.0187 | 2.4950 |
| D | bucket_04 | 4.7948 | 2.3190 | 0.0174 | 2.4758 |
| D | bucket_05 | 4.8619 | 2.3839 | 0.0192 | 2.4780 |
| D | bucket_06 | 4.9276 | 2.4705 | 0.0171 | 2.4571 |
| D | bucket_07 | 4.9962 | 2.5563 | 0.0185 | 2.4399 |
| D | bucket_08 | 5.0791 | 2.6813 | 0.0195 | 2.3977 |
| D | bucket_09 | 5.3006 | 2.9480 | 0.0155 | 2.3526 |

## Arm D adaptive trace audit

| seed | events | baseline | updates | fallbacks | first update step | last update step | min prob | max prob | mean |p−0.1| | max |p−0.1| | snapshots match updates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | 25 | 1 | 24 | 0 | 123 | 1525 | 0.0909 | 0.1064 | 0.0018 | 0.0091 | True |
| 202 | 25 | 1 | 24 | 0 | 123 | 1525 | 0.0929 | 0.1068 | 0.0018 | 0.0071 | True |
| 303 | 25 | 1 | 24 | 0 | 123 | 1525 | 0.0915 | 0.1077 | 0.0018 | 0.0085 | True |

Final adaptive intended distribution (mean across seeds): bucket_00=0.0991, bucket_01=0.1014, bucket_02=0.0993, bucket_03=0.0998, bucket_04=0.1033, bucket_05=0.0991, bucket_06=0.0998, bucket_07=0.1004, bucket_08=0.0981, bucket_09=0.0997

A vs D first-evaluation probe-loss equality (identical init + first 62 batches): seed 101: max |diff|=0.0e+00, identical=True; seed 202: max |diff|=0.0e+00, identical=True; seed 303: max |diff|=0.0e+00, identical=True

## Compute (mean ± SD across 3 seeds; sequential single-GPU runs)

| arm | wall s | train/non-eval s | eval s | finalization s | overall tok/s | peak VRAM MiB | max reserved MiB | peak RSS MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 459.8 ± 18.3 | 276.7 ± 12.2 | 168.6 ± 8.2 | 14.50 ± 17.66 | 54400 ± 2215 | 4457.4 ± 0.0 | 4910.0 ± 0.0 | 1582.6 ± 0.5 |
| B | 436.1 ± 13.2 | 268.1 ± 15.6 | 164.0 ± 1.6 | 3.99 ± 3.22 | 57330 ± 1771 | 4457.4 ± 0.0 | 4910.0 ± 0.0 | 1585.6 ± 5.3 |
| C | 440.9 ± 9.4 | 271.6 ± 9.7 | 166.0 ± 1.9 | 3.40 ± 2.45 | 56682 ± 1196 | 4457.4 ± 0.0 | 4910.0 ± 0.0 | 1580.2 ± 3.1 |
| D | 424.6 ± 11.2 | 255.9 ± 10.2 | 165.9 ± 3.5 | 2.79 ± 1.98 | 58873 ± 1567 | 4457.4 ± 0.0 | 4910.0 ± 0.0 | 1582.8 ± 2.5 |

Note: sampler-only wall time was not instrumented separately; train/non-eval includes sampler/data work, setup, periodic checkpoints and logging.

## Exploratory schedule deviation / concentration correlations

| x | y | Pearson r (12) | Spearman ρ (12) | Pearson r (9) | Spearman ρ (9) |
| --- | --- | --- | --- | --- | --- |
| mean_snapshot_intended_vs_uniform_l1 | primary_improvement_vs_A | +0.101 | +0.042 | +0.039 | +0.020 |
| mean_snapshot_intended_vs_uniform_l1 | periodic_improvement_vs_A | +0.019 | +0.042 | +0.009 | +0.020 |
| final_intended_vs_uniform_l1 | primary_improvement_vs_A | +0.100 | +0.295 | +0.038 | +0.449 |
| final_intended_vs_uniform_l1 | periodic_improvement_vs_A | +0.018 | +0.295 | +0.009 | +0.449 |
| final_intended_vs_actual_l1 | primary_improvement_vs_A | +0.196 | +0.190 | +0.229 | +0.133 |
| final_intended_vs_actual_l1 | periodic_improvement_vs_A | +0.187 | +0.225 | +0.226 | +0.217 |
| final_actual_vs_uniform_l1 | primary_improvement_vs_A | +0.098 | +0.021 | +0.038 | -0.033 |
| final_actual_vs_uniform_l1 | periodic_improvement_vs_A | +0.012 | +0.000 | +0.001 | -0.083 |
| unique_fraction_of_eligible | primary_improvement_vs_A | -0.193 | -0.095 | -0.189 | -0.268 |
| unique_fraction_of_eligible | periodic_improvement_vs_A | -0.187 | -0.085 | -0.201 | -0.243 |
| exposure_entropy_nats | primary_improvement_vs_A | -0.200 | -0.063 | -0.195 | -0.217 |
| exposure_entropy_nats | periodic_improvement_vs_A | -0.190 | -0.049 | -0.202 | -0.183 |
| max_over_mean_exposure | primary_improvement_vs_A | +0.098 | +0.123 | +0.161 | +0.183 |
| max_over_mean_exposure | periodic_improvement_vs_A | -0.007 | +0.025 | -0.001 | +0.000 |

These correlations are descriptive only and confounded with arm identity; n=9 excludes baseline A whose paired improvement is identically zero.

## Pre-registered decision summary

| hypothesis | metric | contrast | mean improvement | p | k improved | decision |
| --- | --- | --- | --- | --- | --- | --- |
| H1 | primary_final_validation_loss | B vs A | +0.010209 | 0.0528 | 3/3 | Suggestive |
| H2 | primary_final_validation_loss | C vs A | -0.006454 | 0.0412 | 0/3 | Not supported |
| H3 | primary_final_validation_loss | D vs A | +0.001286 | 0.3072 | 2/3 | Not supported |
| H4_B | time_averaged_periodic_validation_loss | B vs A | +0.011496 | 0.0372 | 3/3 | Suggestive |
| H4_C | time_averaged_periodic_validation_loss | C vs A | -0.010685 | 0.0246 | 0/3 | Not supported |
| H4_D | time_averaged_periodic_validation_loss | D vs A | +0.000222 | 0.8176 | 2/3 | Not supported |

Decision counts across H1–H4: {'Supported': 0, 'Suggestive': 2, 'Not supported': 4, 'Contrary': 0}

Practical threshold: 0.02 nats; alpha=0.05; t critical (df=2, two-sided 95%) = 4.3027; n=3 paired seeds. With n=3, p-values and intervals are exploratory/low-powered.

## Integrity checks

- exposure_rows_consistent: True
- adaptive_checks_all_pass: True
- adaptive_total_fallbacks: 0
- adaptive_no_fallbacks: True
- adaptive_and_a_probe_losses_identical_at_first_eval: True
- B_C_intended_aggregate_nearly_identical: True
- all_expected_6_confirmatory_tests_present: True
- dataset all_checks_passed: True
- excluded runs: []
- unexpected main_ directories: []

## Figures

1. `results/figures/fig01_validation_curves_by_seed.png` — Periodic validation loss on the fixed 1,024-block subset, by arm and seed
2. `results/figures/fig02_validation_curves_by_arm.png` — Periodic validation loss by arm: mean ± 1 SD across 3 seeds
3. `results/figures/fig03_validation_vs_wallclock.png` — Periodic validation loss vs cumulative wall-clock time
4. `results/figures/fig04_final_losses_paired.png` — Final validation and test loss by arm, paired by seed
5. `results/figures/fig05_paired_improvements_forest.png` — Paired improvements vs arm A with 95% confidence intervals
6. `results/figures/fig06_training_loss.png` — Training loss curves and fixed-token checkpoints
7. `results/figures/fig07_bucket_distributions.png` — Final cumulative bucket distributions: actual vs intended
8. `results/figures/fig08_exposure_trajectory.png` — Cumulative eligible-pool coverage and exposure entropy over training
9. `results/figures/fig09_adaptive_probabilities.png` — Arm D adaptive bucket probabilities across evaluations
10. `results/figures/fig10_probe_loss_heatmaps.png` — Fixed train-only probe losses by difficulty bucket across evaluations
11. `results/figures/fig11_improvement_vs_schedule.png` — Exploratory relationship between schedule deviation and paired improvement
12. `results/figures/fig12_compute.png` — Compute time, throughput and memory

