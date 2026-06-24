# Ablation: test split

Point estimate with 95% bootstrap CI (2000 resamples over test images; i.i.d.; this dataset has no instrument/deployment grouping to cluster on).

| regime | test acc | macro-F1 | many | medium | few |
| --- | --- | --- | --- | --- | --- |
| frozen probe | 0.575 [0.560, 0.589] | 0.360 [0.336, 0.372] | 0.614 | 0.349 | 0.044 |
| fine-tune | 0.696 [0.682, 0.709] | 0.465 [0.441, 0.476] | 0.739 | 0.453 | 0.044 |
| fine-tune + balanced | 0.628 [0.614, 0.643] | 0.483 [0.455, 0.496] | 0.638 | 0.583 | 0.378 |

## Paired differences (delta = second - first; CI excluding 0 => significant)

| comparison | delta accuracy | delta macro-F1 | McNemar p (acc) |
| --- | --- | --- | --- |
| fine-tune - frozen probe | +0.121 [+0.108, +0.135] | +0.104 [+0.085, +0.123] | 3.9e-73 |
| fine-tune + balanced - fine-tune | -0.068 [-0.079, -0.055] | +0.018 [-0.004, +0.040] | 4e-29 |

_Generated: git 4ae6a85 | python 3.12.3 | numpy 2.4.4 | scipy 1.17.1 | sklearn 1.9.0 | torch 2.7.1+cu118 | timm 1.0.27 | seed 42 | n_boot 2000._