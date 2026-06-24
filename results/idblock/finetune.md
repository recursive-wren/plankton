# fine-tune: test results

Checkpoint `finetune/best.pth` (best val macro-F1 0.4689 @ epoch 20); test set = 4560 images.

## Overall (point [95% bootstrap CI] over test images)

| accuracy | macro-F1 | weighted-F1 | top-label ECE |
| --- | --- | --- | --- |
| 0.696 [0.682, 0.709] | 0.465 [0.441, 0.476] | 0.679 | 0.0197 |

## Calibration: temperature scaling (T fit on val; predictions unchanged)

| | top-label ECE |
| --- | --- |
| uncalibrated (T = 1) | 0.0197 |
| temperature-scaled (T = 0.940) | 0.0155 |

![reliability](reliability_finetune.png)

## Accuracy by support bucket (train count: many >=100, medium 20-99, few <20)

| bucket | #classes | #test images | accuracy |
| --- | --- | --- | --- |
| many | 52 | 3930 | 0.7394 |
| medium | 51 | 585 | 0.4530 |
| few | 18 | 45 | 0.0444 |

## Coverage vs. accuracy (auto-accept where max-softmax >= t)

| threshold | coverage | accuracy | #accepted |
| --- | --- | --- | --- |
| 0.00 | 1.0000 | 0.6958 | 4560 |
| 0.50 | 0.7241 | 0.8171 | 3302 |
| 0.70 | 0.5125 | 0.8990 | 2337 |
| 0.80 | 0.4107 | 0.9349 | 1873 |
| 0.90 | 0.3011 | 0.9629 | 1373 |
| 0.95 | 0.2081 | 0.9821 | 949 |
