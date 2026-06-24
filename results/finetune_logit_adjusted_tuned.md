# fine-tune + logit-adjusted (tuned LR+WD): test results

Checkpoint `finetune_logit_adjusted_tuned/best.pth` (best val macro-F1 0.5972 @ epoch 19); test set = 4560 images.

## Overall (point [95% bootstrap CI] over test images)

| accuracy | macro-F1 | weighted-F1 | top-label ECE |
| --- | --- | --- | --- |
| 0.717 [0.703, 0.730] | 0.601 [0.567, 0.613] | 0.726 | 0.0605 |

## Calibration: temperature scaling (T fit on val; predictions unchanged)

| | top-label ECE |
| --- | --- |
| uncalibrated (T = 1) | 0.0605 |
| temperature-scaled (T = 1.240) | 0.0199 |

![reliability](reliability_finetune_logit_adjusted_tuned.png)

## Accuracy by support bucket (train count: many >=100, medium 20-99, few <20)

| bucket | #classes | #test images | accuracy |
| --- | --- | --- | --- |
| many | 52 | 3930 | 0.7244 |
| medium | 51 | 585 | 0.6735 |
| few | 18 | 45 | 0.6000 |

## Coverage vs. accuracy (auto-accept where max-softmax >= t)

| threshold | coverage | accuracy | #accepted |
| --- | --- | --- | --- |
| 0.00 | 1.0000 | 0.7167 | 4560 |
| 0.50 | 0.8393 | 0.7959 | 3827 |
| 0.70 | 0.6656 | 0.8662 | 3035 |
| 0.80 | 0.5684 | 0.8958 | 2592 |
| 0.90 | 0.4458 | 0.9351 | 2033 |
| 0.95 | 0.3522 | 0.9564 | 1606 |
