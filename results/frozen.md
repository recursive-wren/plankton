# frozen probe: test results

Checkpoint `frozen/best.pth` (best val macro-F1 0.3509 @ epoch 19); test set = 4560 images.

## Overall (point [95% bootstrap CI] over test images)

| accuracy | macro-F1 | weighted-F1 | top-label ECE |
| --- | --- | --- | --- |
| 0.578 [0.564, 0.592] | 0.352 [0.329, 0.363] | 0.550 | 0.0445 |

## Calibration: temperature scaling (T fit on val; predictions unchanged)

| | top-label ECE |
| --- | --- |
| uncalibrated (T = 1) | 0.0445 |
| temperature-scaled (T = 0.910) | 0.0200 |

![reliability](reliability_frozen.png)

## Accuracy by support bucket (train count: many >=100, medium 20-99, few <20)

| bucket | #classes | #test images | accuracy |
| --- | --- | --- | --- |
| many | 52 | 3930 | 0.6249 |
| medium | 51 | 585 | 0.3060 |
| few | 18 | 45 | 0.0222 |

## Coverage vs. accuracy (auto-accept where max-softmax >= t)

| threshold | coverage | accuracy | #accepted |
| --- | --- | --- | --- |
| 0.00 | 1.0000 | 0.5781 | 4560 |
| 0.50 | 0.4914 | 0.7988 | 2241 |
| 0.70 | 0.2857 | 0.9041 | 1303 |
| 0.80 | 0.2147 | 0.9408 | 979 |
| 0.90 | 0.1410 | 0.9736 | 643 |
| 0.95 | 0.1000 | 0.9868 | 456 |
