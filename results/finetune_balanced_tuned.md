# fine-tune + balanced (tuned LR+WD): test results

Checkpoint `finetune_balanced_tuned/best.pth` (best val macro-F1 0.5988 @ epoch 19); test set = 4560 images.

## Overall (point [95% bootstrap CI] over test images)

| accuracy | macro-F1 | weighted-F1 | top-label ECE |
| --- | --- | --- | --- |
| 0.705 [0.691, 0.718] | 0.604 [0.571, 0.616] | 0.710 | 0.0478 |

## Calibration: temperature scaling (T fit on val; predictions unchanged)

| | top-label ECE |
| --- | --- |
| uncalibrated (T = 1) | 0.0478 |
| temperature-scaled (T = 1.220) | 0.0231 |

![reliability](reliability_finetune_balanced_tuned.png)

## Accuracy by support bucket (train count: many >=100, medium 20-99, few <20)

| bucket | #classes | #test images | accuracy |
| --- | --- | --- | --- |
| many | 52 | 3930 | 0.7117 |
| medium | 51 | 585 | 0.6769 |
| few | 18 | 45 | 0.4667 |

## Coverage vs. accuracy (auto-accept where max-softmax >= t)

| threshold | coverage | accuracy | #accepted |
| --- | --- | --- | --- |
| 0.00 | 1.0000 | 0.7048 | 4560 |
| 0.50 | 0.8178 | 0.7879 | 3729 |
| 0.70 | 0.6215 | 0.8701 | 2834 |
| 0.80 | 0.5206 | 0.9124 | 2374 |
| 0.90 | 0.3930 | 0.9381 | 1792 |
| 0.95 | 0.3020 | 0.9579 | 1377 |
