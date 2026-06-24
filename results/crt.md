# cRT (decoupled): test results

Checkpoint `crt/best.pth` (best val macro-F1 0.6179 @ epoch 9); test set = 4560 images.

## Overall (point [95% bootstrap CI] over test images)

| accuracy | macro-F1 | weighted-F1 | top-label ECE |
| --- | --- | --- | --- |
| 0.714 [0.701, 0.727] | 0.599 [0.565, 0.610] | 0.721 | 0.0944 |

## Calibration: temperature scaling (T fit on val; predictions unchanged)

| | top-label ECE |
| --- | --- |
| uncalibrated (T = 1) | 0.0944 |
| temperature-scaled (T = 1.380) | 0.0181 |

![reliability](reliability_crt.png)

## Accuracy by support bucket (train count: many >=100, medium 20-99, few <20)

| bucket | #classes | #test images | accuracy |
| --- | --- | --- | --- |
| many | 52 | 3930 | 0.7239 |
| medium | 51 | 585 | 0.6650 |
| few | 18 | 45 | 0.4667 |

## Coverage vs. accuracy (auto-accept where max-softmax >= t)

| threshold | coverage | accuracy | #accepted |
| --- | --- | --- | --- |
| 0.00 | 1.0000 | 0.7138 | 4560 |
| 0.50 | 0.8761 | 0.7775 | 3995 |
| 0.70 | 0.7132 | 0.8429 | 3252 |
| 0.80 | 0.6270 | 0.8790 | 2859 |
| 0.90 | 0.5114 | 0.9194 | 2332 |
| 0.95 | 0.4208 | 0.9468 | 1919 |
