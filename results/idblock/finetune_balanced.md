# fine-tune + balanced: test results

Checkpoint `finetune_balanced/best.pth` (best val macro-F1 0.4947 @ epoch 18); test set = 4560 images.

## Overall (point [95% bootstrap CI] over test images)

| accuracy | macro-F1 | weighted-F1 | top-label ECE |
| --- | --- | --- | --- |
| 0.628 [0.614, 0.643] | 0.483 [0.455, 0.496] | 0.627 | 0.0824 |

## Calibration: temperature scaling (T fit on val; predictions unchanged)

| | top-label ECE |
| --- | --- |
| uncalibrated (T = 1) | 0.0824 |
| temperature-scaled (T = 0.840) | 0.0184 |

![reliability](reliability_finetune_balanced.png)

## Accuracy by support bucket (train count: many >=100, medium 20-99, few <20)

| bucket | #classes | #test images | accuracy |
| --- | --- | --- | --- |
| many | 52 | 3930 | 0.6379 |
| medium | 51 | 585 | 0.5829 |
| few | 18 | 45 | 0.3778 |

## Coverage vs. accuracy (auto-accept where max-softmax >= t)

| threshold | coverage | accuracy | #accepted |
| --- | --- | --- | --- |
| 0.00 | 1.0000 | 0.6283 | 4560 |
| 0.50 | 0.5219 | 0.8332 | 2380 |
| 0.70 | 0.3121 | 0.9037 | 1423 |
| 0.80 | 0.2186 | 0.9248 | 997 |
| 0.90 | 0.0963 | 0.9544 | 439 |
| 0.95 | 0.0456 | 0.9615 | 208 |
