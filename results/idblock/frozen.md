# frozen probe: test results

Checkpoint `frozen/best.pth` (best val macro-F1 0.3584 @ epoch 16); test set = 4560 images.

## Overall (point [95% bootstrap CI] over test images)

| accuracy | macro-F1 | weighted-F1 | top-label ECE |
| --- | --- | --- | --- |
| 0.575 [0.560, 0.589] | 0.360 [0.336, 0.372] | 0.545 | 0.0451 |

## Calibration: temperature scaling (T fit on val; predictions unchanged)

| | top-label ECE |
| --- | --- |
| uncalibrated (T = 1) | 0.0451 |
| temperature-scaled (T = 0.925) | 0.0224 |

![reliability](reliability_frozen.png)

## Accuracy by support bucket (train count: many >=100, medium 20-99, few <20)

| bucket | #classes | #test images | accuracy |
| --- | --- | --- | --- |
| many | 52 | 3930 | 0.6142 |
| medium | 51 | 585 | 0.3487 |
| few | 18 | 45 | 0.0444 |

## Coverage vs. accuracy (auto-accept where max-softmax >= t)

| threshold | coverage | accuracy | #accepted |
| --- | --- | --- | --- |
| 0.00 | 1.0000 | 0.5746 | 4560 |
| 0.50 | 0.4890 | 0.7964 | 2230 |
| 0.70 | 0.2695 | 0.9081 | 1229 |
| 0.80 | 0.2002 | 0.9441 | 913 |
| 0.90 | 0.1375 | 0.9777 | 627 |
| 0.95 | 0.1000 | 0.9846 | 456 |
