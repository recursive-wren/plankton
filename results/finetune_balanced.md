# fine-tune + balanced: test results

Checkpoint `finetune_balanced/best.pth` (best val macro-F1 0.4949 @ epoch 17); test set = 4560 images.

## Overall (point [95% bootstrap CI] over test images)

| accuracy | macro-F1 | weighted-F1 | top-label ECE |
| --- | --- | --- | --- |
| 0.634 [0.620, 0.648] | 0.506 [0.474, 0.518] | 0.637 | 0.0959 |

## Calibration: temperature scaling (T fit on val; predictions unchanged)

| | top-label ECE |
| --- | --- |
| uncalibrated (T = 1) | 0.0959 |
| temperature-scaled (T = 0.820) | 0.0232 |

![reliability](reliability_finetune_balanced.png)

## Accuracy by support bucket (train count: many >=100, medium 20-99, few <20)

| bucket | #classes | #test images | accuracy |
| --- | --- | --- | --- |
| many | 52 | 3930 | 0.6425 |
| medium | 51 | 585 | 0.5829 |
| few | 18 | 45 | 0.5111 |

## Coverage vs. accuracy (auto-accept where max-softmax >= t)

| threshold | coverage | accuracy | #accepted |
| --- | --- | --- | --- |
| 0.00 | 1.0000 | 0.6336 | 4560 |
| 0.50 | 0.5118 | 0.8475 | 2334 |
| 0.70 | 0.3057 | 0.9347 | 1394 |
| 0.80 | 0.2011 | 0.9542 | 917 |
| 0.90 | 0.0950 | 0.9561 | 433 |
| 0.95 | 0.0432 | 0.9848 | 197 |
