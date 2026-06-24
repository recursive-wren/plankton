# Learning-rate robustness (not tuning)

Fine-tune and class-balanced re-run at LR x3 and /3 (seed 42, same 20-epoch protocol), scored on the seed-42 test split. This checks the headline ordering is not an artifact of the learning rate; **no LR is selected on val and none is reported as "best".**

| regime | lr 3.3e-5 (acc / macro-F1) | lr 1e-4 (headline) (acc / macro-F1) | lr 3e-4 (acc / macro-F1) |
| --- | --- | --- | --- |
| fine-tune | 0.596 / 0.267 | 0.702 / 0.472 | 0.737 / 0.597 |
| fine-tune + balanced | 0.536 / 0.350 | 0.634 / 0.506 | 0.687 / 0.572 |

**Ordering check**: (class-balanced - fine-tune) macro-F1 per LR: 3.3e-5: +0.083, 1e-4 (headline): +0.034, 3e-4: -0.025. Class-balanced **does not win** macro-F1 at every LR tested.

_Generated: git 7c70be3 | python 3.12.3 | numpy 2.4.4 | scipy 1.17.1 | sklearn 1.9.0 | torch 2.7.1+cu118 | timm 1.0.27 | seed 42._
