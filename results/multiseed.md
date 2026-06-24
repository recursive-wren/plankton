# Multi-seed robustness (test split)

Each seed **redraws the stratified split and reinitializes training**, so the spread captures split + optimization variance together; distinct from the bootstrap CIs in `ablation.md`, which resample the fixed test set. The two are complementary; headline numbers are seed 42.

| regime | seeds | test acc (mean +/- sd) | macro-F1 (mean +/- sd) |
| --- | --- | --- | --- |
| frozen probe | 42,123,7 | 0.573 +/- 0.013 | 0.355 +/- 0.012 |
| fine-tune | 42,123,7 | 0.697 +/- 0.009 | 0.461 +/- 0.010 |
| fine-tune + balanced | 42,123,7 | 0.633 +/- 0.009 | 0.506 +/- 0.015 |
| fine-tune + logit-adjusted | 42,123,7 | 0.668 +/- 0.006 | 0.519 +/- 0.009 |

_Generated: git 4ae6a85 | python 3.12.3 | numpy 2.4.4 | scipy 1.17.1 | sklearn 1.9.0 | torch 2.7.1+cu118 | timm 1.0.27 | seeds 42,123,7._
