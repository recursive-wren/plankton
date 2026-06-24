# fine-tune: test results

Checkpoint `finetune/best.pth` (best val macro-F1 0.4619 @ epoch 17); test set = 4560 images.

## Overall (point [95% bootstrap CI] over test images)

| accuracy | macro-F1 | weighted-F1 | top-label ECE |
| --- | --- | --- | --- |
| 0.702 [0.689, 0.716] | 0.472 [0.444, 0.483] | 0.686 | 0.0226 |

## Calibration: temperature scaling (T fit on val; predictions unchanged)

| | top-label ECE |
| --- | --- |
| uncalibrated (T = 1) | 0.0226 |
| temperature-scaled (T = 0.935) | 0.0185 |

![reliability](reliability_finetune.png)

## Accuracy by support bucket (train count: many >=100, medium 20-99, few <20)

| bucket | #classes | #test images | accuracy |
| --- | --- | --- | --- |
| many | 52 | 3930 | 0.7489 |
| medium | 51 | 585 | 0.4325 |
| few | 18 | 45 | 0.1333 |

## Coverage vs. accuracy (auto-accept where max-softmax >= t)

| threshold | coverage | accuracy | #accepted |
| --- | --- | --- | --- |
| 0.00 | 1.0000 | 0.7022 | 4560 |
| 0.50 | 0.7230 | 0.8262 | 3297 |
| 0.70 | 0.5294 | 0.9047 | 2414 |
| 0.80 | 0.4204 | 0.9431 | 1917 |
| 0.90 | 0.2976 | 0.9735 | 1357 |
| 0.95 | 0.2094 | 0.9843 | 955 |
