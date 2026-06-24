# Ablation: test split

Point estimate with 95% bootstrap CI (2000 resamples over test images; i.i.d.; this dataset has no instrument/deployment grouping to cluster on).

| regime | test acc | macro-F1 | many | medium | few |
| --- | --- | --- | --- | --- | --- |
| frozen probe | 0.578 [0.564, 0.592] | 0.352 [0.329, 0.363] | 0.625 | 0.306 | 0.022 |
| fine-tune | 0.702 [0.689, 0.716] | 0.472 [0.444, 0.483] | 0.749 | 0.432 | 0.133 |
| fine-tune + balanced | 0.634 [0.620, 0.648] | 0.506 [0.474, 0.518] | 0.642 | 0.583 | 0.511 |
| fine-tune + logit-adjusted | 0.667 [0.654, 0.682] | 0.512 [0.484, 0.525] | 0.682 | 0.581 | 0.489 |
| fine-tune (tuned LR+WD) | 0.747 [0.735, 0.760] | 0.631 [0.590, 0.641] | 0.770 | 0.619 | 0.444 |
| fine-tune + balanced (tuned LR+WD) | 0.705 [0.691, 0.718] | 0.604 [0.571, 0.616] | 0.712 | 0.677 | 0.467 |
| fine-tune + logit-adjusted (tuned LR+WD) | 0.717 [0.703, 0.730] | 0.601 [0.567, 0.613] | 0.724 | 0.674 | 0.600 |
| cRT (decoupled) | 0.714 [0.701, 0.727] | 0.599 [0.565, 0.610] | 0.724 | 0.665 | 0.467 |

## Paired differences (delta = second - first; CI excluding 0 => significant)

| comparison | delta accuracy | delta macro-F1 | McNemar p (acc) |
| --- | --- | --- | --- |
| fine-tune - frozen probe | +0.124 [+0.111, +0.137] | +0.120 [+0.096, +0.140] | 2.3e-77 |
| fine-tune + balanced - fine-tune | -0.069 [-0.080, -0.057] | +0.034 [+0.011, +0.053] | 2.1e-30 |
| fine-tune + logit-adjusted - fine-tune | -0.035 [-0.046, -0.025] | +0.040 [+0.021, +0.061] | 1.8e-10 |
| fine-tune + logit-adjusted - fine-tune + balanced | +0.034 [+0.023, +0.044] | +0.006 [-0.007, +0.024] | 5.2e-11 |
| fine-tune (tuned LR+WD) - fine-tune | +0.045 [+0.035, +0.055] | +0.158 [+0.126, +0.177] | 1.7e-17 |
| fine-tune (tuned LR+WD) - fine-tune + balanced | +0.114 [+0.101, +0.126] | +0.125 [+0.097, +0.141] | 7.2e-71 |
| fine-tune (tuned LR+WD) - fine-tune + logit-adjusted | +0.080 [+0.069, +0.091] | +0.118 [+0.087, +0.134] | 1.9e-42 |
| fine-tune + balanced (tuned LR+WD) - fine-tune + balanced | +0.071 [+0.059, +0.083] | +0.098 [+0.077, +0.116] | 2.5e-31 |
| fine-tune + logit-adjusted (tuned LR+WD) - fine-tune + logit-adjusted | +0.050 [+0.039, +0.061] | +0.089 [+0.066, +0.106] | 6.2e-19 |
| fine-tune (tuned LR+WD) - fine-tune + balanced (tuned LR+WD) | +0.043 [+0.032, +0.053] | +0.027 [+0.004, +0.040] | 9.2e-15 |
| fine-tune (tuned LR+WD) - fine-tune + logit-adjusted (tuned LR+WD) | +0.031 [+0.021, +0.040] | +0.029 [+0.006, +0.044] | 4.3e-10 |
| cRT (decoupled) - fine-tune (tuned LR+WD) | -0.034 [-0.043, -0.025] | -0.031 [-0.045, -0.013] | 7.1e-13 |
| cRT (decoupled) - fine-tune + balanced | +0.080 [+0.068, +0.093] | +0.093 [+0.071, +0.111] | 5.3e-37 |

_Generated: git 4ae6a85 | python 3.12.3 | numpy 2.4.4 | scipy 1.17.1 | sklearn 1.9.0 | torch 2.7.1+cu118 | timm 1.0.27 | seed 42 | n_boot 2000._