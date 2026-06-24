# fine-tune + logit-adjusted: test results

Checkpoint `finetune_logit_adjusted/best.pth` (best val macro-F1 0.5000 @ epoch 19); test set = 4560 images.

## Overall (point [95% bootstrap CI] over test images)

| accuracy | macro-F1 | weighted-F1 | top-label ECE |
| --- | --- | --- | --- |
| 0.667 [0.654, 0.682] | 0.512 [0.484, 0.525] | 0.674 | 0.0847 |

## Calibration: temperature scaling (T fit on val; predictions unchanged)

| | top-label ECE |
| --- | --- |
| uncalibrated (T = 1) | 0.0847 |
| temperature-scaled (T = 0.830) | 0.0143 |

![reliability](reliability_finetune_logit_adjusted.png)

## Accuracy by support bucket (train count: many >=100, medium 20-99, few <20)

| bucket | #classes | #test images | accuracy |
| --- | --- | --- | --- |
| many | 52 | 3930 | 0.6819 |
| medium | 51 | 585 | 0.5812 |
| few | 18 | 45 | 0.4889 |

## Coverage vs. accuracy (auto-accept where max-softmax >= t)

| threshold | coverage | accuracy | #accepted |
| --- | --- | --- | --- |
| 0.00 | 1.0000 | 0.6671 | 4560 |
| 0.50 | 0.5910 | 0.8542 | 2695 |
| 0.70 | 0.3912 | 0.9350 | 1784 |
| 0.80 | 0.2862 | 0.9586 | 1305 |
| 0.90 | 0.1410 | 0.9720 | 643 |
| 0.95 | 0.0697 | 0.9874 | 318 |
