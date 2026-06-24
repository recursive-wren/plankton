# fine-tune (tuned LR+WD): test results

Checkpoint `finetune_tuned/best.pth` (best val macro-F1 0.6284 @ epoch 20); test set = 4560 images.

## Overall (point [95% bootstrap CI] over test images)

| accuracy | macro-F1 | weighted-F1 | top-label ECE |
| --- | --- | --- | --- |
| 0.747 [0.735, 0.760] | 0.631 [0.590, 0.641] | 0.743 | 0.0607 |

## Calibration: temperature scaling (T fit on val; predictions unchanged)

| | top-label ECE |
| --- | --- |
| uncalibrated (T = 1) | 0.0607 |
| temperature-scaled (T = 1.280) | 0.0081 |

![reliability](reliability_finetune_tuned.png)

## Accuracy by support bucket (train count: many >=100, medium 20-99, few <20)

| bucket | #classes | #test images | accuracy |
| --- | --- | --- | --- |
| many | 52 | 3930 | 0.7700 |
| medium | 51 | 585 | 0.6188 |
| few | 18 | 45 | 0.4444 |

## Coverage vs. accuracy (auto-accept where max-softmax >= t)

| threshold | coverage | accuracy | #accepted |
| --- | --- | --- | --- |
| 0.00 | 1.0000 | 0.7474 | 4560 |
| 0.50 | 0.8818 | 0.8055 | 4021 |
| 0.70 | 0.7173 | 0.8685 | 3271 |
| 0.80 | 0.6239 | 0.9016 | 2845 |
| 0.90 | 0.4998 | 0.9412 | 2279 |
| 0.95 | 0.4061 | 0.9617 | 1852 |
