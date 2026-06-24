# Plankton fine-tuning ablation

[![CI](https://github.com/recursive-wren/plankton/actions/workflows/ci.yml/badge.svg)](https://github.com/recursive-wren/plankton/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue)

Fine-tunes an ImageNet-pretrained `resnet18` on the long-tailed **Data Science Bowl
2015** plankton dataset (121 classes, ~30k grayscale images) to answer one question:

> **When does end-to-end fine-tuning actually beat a frozen-feature linear probe, and
> what does a long-tail loss buy?**

**Short answer:** fine-tuning beats the probe decisively, and a *properly tuned* plain fine-tune
posts the best macro-F1. But its edge over the long-tail losses is mostly a **tuning-budget
artifact**: give every method the same learning-rate + weight-decay grid and the long-tail losses
climb too (~0.51 -> ~0.60), converging to within ~0.03 macro-F1 (0.63 vs 0.60): the plain base
stays nominally ahead, small enough to read as convergence, not a decisive win. The rest of the
repo backs this with bootstrap CIs and paired significance, a
per-class account of what the long-tail losses trade, calibration and representation checks, and
multi-seed + learning-rate robustness.

**Scope & requirements:** a training + evaluation pipeline (six regimes, tables, figures), not an
inference service; needs Python >=3.10 and a CUDA GPU to reproduce the tables (the pinned build
targets a Pascal GTX 1080 / CUDA 11.8; tests and the smoke run work on CPU). MIT-licensed (see
[License](#license)).

## The experiment

Six training regimes, one backbone, everything else held fixed. The first four use a fixed,
predetermined LR rather than one selected on validation (the three fine-tune regimes share 1e-4;
the linear probe uses 1e-3); the last two (added after a literature review) tune
the base properly and decouple the classifier. Model selection is on validation
macro-F1; all numbers below are on the held-out test split (4,560 images).

| regime | what it does |
| --- | --- |
| `frozen` | freeze the backbone; train only the linear head (the linear-probe baseline) |
| `finetune` | unfreeze the whole network; plain cross-entropy (fixed LR 1e-4) |
| `finetune_balanced` | class-balanced CE (effective number, Cui et al. 2019): long-tail via re-weighting |
| `finetune_logit_adjusted` | logit-adjusted CE (Menon et al. 2021): long-tail via a margin shift |
| `finetune_tuned` | plain CE, but LR + weight-decay selected on validation (fine-tuning done properly) |
| `crt` | decoupling (Kang et al. 2020): freeze the tuned backbone, retrain only the classifier with class-balanced sampling |

The two long-tail losses attack the tail by different mechanisms (re-weighting vs. a margin
shift); `finetune_tuned` and `crt` then test whether those losses still earn their keep once
the base is tuned well and once rebalancing is *decoupled* from feature learning. For the
budget-matched comparison (Claim 2) the two long-tail losses are also rerun under that same
tuned grid, so the results table below has eight rows from these six regimes.

## Results: the ablation

| regime | test acc | macro-F1 | many | medium | few |
| --- | --- | --- | --- | --- | --- |
| frozen probe | 0.578 [0.564, 0.592] | 0.352 [0.329, 0.363] | 0.625 | 0.306 | 0.022 |
| fine-tune (fixed LR) | 0.702 [0.689, 0.716] | 0.472 [0.444, 0.483] | 0.749 | 0.432 | 0.133 |
| fine-tune + balanced | 0.634 [0.620, 0.648] | 0.506 [0.474, 0.518] | 0.642 | 0.583 | 0.511 |
| fine-tune + logit-adjusted | 0.667 [0.654, 0.682] | 0.512 [0.484, 0.525] | 0.682 | 0.581 | 0.489 |
| **fine-tune (tuned LR+WD)** | **0.747** [0.735, 0.760] | **0.631** [0.590, 0.641] | **0.770** | 0.619 | 0.444 |
| fine-tune + balanced (tuned LR+WD) | 0.705 [0.691, 0.718] | 0.604 [0.571, 0.616] | 0.712 | **0.677** | 0.467 |
| fine-tune + logit-adjusted (tuned LR+WD) | 0.717 [0.703, 0.730] | 0.601 [0.567, 0.613] | 0.724 | 0.674 | **0.600** |
| cRT (decoupled) | 0.714 [0.701, 0.727] | 0.599 [0.565, 0.610] | 0.724 | 0.665 | 0.467 |

Values are point estimate with 95% bootstrap CI; buckets are `many` >=100 train images (52
classes / 3,930 test imgs) / `medium` 20-99 (51 / 585) / `few` <20 (18 / 45). The bucket-accuracy
cells are point estimates; the `few` numbers rest on 45 test images, so read them as indicative
(see Caveats), not to the same precision as the CI'd macro-F1. ![training curves](results/training_curves.png)

**Reading it.** Three findings, most important first. (1) **Tuning the base dominates:** a
plain fine-tune with LR + weight-decay selected on validation reaches macro-F1 0.631,
best of all eight, +0.16 over the fixed-LR fine-tune (0.472) and well above the long-tail
losses (~0.51). (2) **Most of the long-tail losses' apparent deficit was a tuning-budget artifact:** at the fixed
protocol LR they beat plain fine-tune, but giving *every* method the same LR+weight-decay grid lifts
the long-tail losses from ~0.51 to ~0.60; they benefit from tuning too. Budget-matched, the
methods converge to within ~0.03 macro-F1 (plain base nominally ahead, 0.631 vs 0.604 balanced /
0.601 logit); the headline gap collapses from +0.125/+0.118 to +0.027/+0.029 (see [the budget-matched comparison](#tuning-the-base-vs-the-long-tail-losses)). So ~75-78% of the apparent advantage
was the confound, and the residual edge is small enough that the methods have effectively converged.
(3) **The tail still favors the long-tail losses:** under matched tuning they keep the `medium`
bucket (0.677 / 0.674 vs 0.619, n=585) and `few` trends their way too (though `few` is 45 images and
not significant), so for rare/medium-class recall the long-tail methods still earn their place. `cRT`
(decoupling) beats the re-weighting loss but does *not* beat the strong tuned base.

### Significance testing

Resampling the *same* test images for each regime (a paired bootstrap) and McNemar on
paired accuracy, a CI excluding 0 means significant:

| comparison (delta = second - first) | delta accuracy | delta macro-F1 | McNemar p (acc) |
| --- | --- | --- | --- |
| fine-tune - frozen | +0.124 [+0.111, +0.137] | +0.120 [+0.096, +0.140] | 2e-77 |
| balanced - fine-tune | -0.069 [-0.080, -0.057] | +0.034 [+0.011, +0.053] | 2e-30 |
| logit-adjusted - fine-tune | -0.035 [-0.046, -0.025] | +0.040 [+0.021, +0.061] | 2e-10 |
| logit-adjusted - balanced | +0.034 [+0.023, +0.044] | +0.006 [-0.007, +0.024] | 5e-11 |
| tuned - fine-tune (fixed LR) | +0.045 [+0.035, +0.055] | **+0.158 [+0.126, +0.177]** | 2e-17 |
| tuned - balanced (fixed-LR) | +0.114 [+0.101, +0.126] | +0.125 [+0.097, +0.141] | 7e-71 |
| tuned - logit-adj (fixed-LR) | +0.080 [+0.069, +0.091] | +0.118 [+0.087, +0.134] | 2e-42 |
| tuned - balanced (both tuned) | +0.043 [+0.032, +0.053] | **+0.027 [+0.004, +0.040]** | 9e-15 |
| tuned - logit-adj (both tuned) | +0.031 [+0.021, +0.040] | **+0.029 [+0.006, +0.044]** | 4e-10 |
| cRT - tuned | -0.034 [-0.043, -0.025] | -0.031 [-0.045, -0.013] | 7e-13 |
| cRT - balanced | +0.080 [+0.068, +0.093] | +0.093 [+0.071, +0.111] | 5e-37 |

The headline rows: tuning the base is a large, significant macro-F1 jump (+0.158
[+0.126, +0.177] over the fixed-LR fine-tune). Against the *fixed-LR* long-tail losses the tuned base
leads by +0.125 / +0.118, but that gap is mostly the tuning-budget confound: giving the long-tail
losses the same grid shrinks it to +0.027 [+0.004, +0.040] and +0.029 [+0.006, +0.044], small but
still significant: the budget-matched edge. **cRT is significantly *worse* than the tuned
base** (-0.031) even
though it clearly beats the re-weighting loss (+0.093): decoupling rebalances toward
medium/few but can't out-do a strong base. Among the fixed-LR regimes, both long-tail losses
significantly beat plain fine-tune on macro-F1 and are tied with each other (CI includes 0).
The pairing matters: `fine-tune` and `balanced` have *overlapping* marginal macro-F1 CIs, yet
their paired difference is clearly > 0, and pairing removes the test-set variance common to both.

## Tuning the base vs. the long-tail losses

`finetune_tuned` and `cRT` were added after a short literature review, and the result lines up
with it. For a small CNN the lever that matters is learning rate + weight decay, not exotic
tricks: discriminative layer-wise LRs, warmup duration (at a fixed target LR, longer
warmup adds little; Kalra & Barkeshli, NeurIPS 2024), and AdamW-vs-SGD are marginal at this
scale. And long-tail-loss gains shrink once
the base is well-tuned: on CIFAR100-LT, tuning weight decay alone outperforms most SOTA long-tail
methods, including LDAM-DRW, logit-adjustment, and class-balanced CE (Alshammari, CVPR 2022). We tested this directly by giving
the long-tail losses the same 4-config LR x weight-decay grid as the plain base. They benefit
substantially too (class-balanced 0.506 -> 0.604, logit-adjusted 0.512 -> 0.601), and the three converge to
within ~0.03 macro-F1: the plain base is nominally ahead by +0.027 [+0.004, +0.040] and +0.029
[+0.006, +0.044], versus the +0.125 / +0.118 gap against the *under-tuned* losses. `results/ablation.md` reports 13 pairwise comparisons; the table above shows 11, dropping the two
within-method tuning lifts. None use a multiple-comparison correction: the large jumps survive any
correction, and the budget-matched edges have lower CI bounds barely above 0, so read them as
convergence, not a decisive win. So ~75-78% of the apparent advantage was a tuning-budget artifact (the confound the
long-tail literature rarely controls); the long-tail losses keep their medium-bucket advantage
(0.677 / 0.674 vs 0.619); the confound is the result here, and the leftover edge is minor.

`cRT` (decoupling: train features with plain CE, then freeze and retrain only the classifier
with class-balanced sampling; Kang et al. 2020) is the standard long-tail move, and it does
beat the re-weighting loss (+0.093 macro-F1), but it does not beat the strong tuned base
(-0.031). It shifts the profile toward the tail (higher `medium` and `few`
than the tuned base) at a cost to `many`: the right tool only when rare/medium recall is the
objective. (Calibration flips too: the well-tuned higher-LR models are mildly *over*-confident,
T ~ 1.3, vs the under-confident under-trained regimes; ECE still scales to ~ 0.008-0.023.)

**Not pursued:** LP-FT (linear-probe-then-
fine-tune; Kumar 2022): its benefit is out-of-distribution robustness (~10% OOD vs ~1% ID) and this
split is in-distribution; layer-wise LR decay / warmup tuning /
optimizer sweeps: marginal for a small CNN; mixup/CutMix and a backbone swap: no evidence of a
clear win at this scale; stacking class-balanced + logit-adjusted: largely mutually exclusive,
not additive; label smoothing as a calibration fix: the "free calibration" claim doesn't hold.
The cited magnitudes are *motivation* (other datasets/scales); the directions transfer, the exact
numbers don't.

## What the long-tail losses change (mechanism)

Per-class F1 change from `fine-tune` -> `fine-tune + balanced`, by support bucket (top
rescues/regressions + full bucket breakdown: [`results/f1_deltas.md`](results/f1_deltas.md)):

| bucket | #classes | mean delta-F1 |
| --- | --- | --- |
| many | 52 | -0.066 |
| medium | 51 | +0.086 |
| few | 18 | +0.173 |

The re-weighting rescues rare classes (several tail classes go from F1 0.00 to 0.3-0.7)
while the big head classes pay (-0.066 mean F1; overall accuracy -0.069, paired test above):
exactly the intended trade, now quantified per class. Restricted to the 18 rare classes, the
recall gain is significant: +0.378 [+0.244, +0.511] (balanced - fine-tune, paired bootstrap;
few-bucket McNemar p = 1.5e-05, n=45; see [`results/f1_deltas.md`](results/f1_deltas.md)). A
row-normalized confusion matrix ([`results/confusion_finetune_balanced.png`](results/confusion_finetune_balanced.png))
and the most-confused pairs ([`results/confusions_finetune_balanced.md`](results/confusions_finetune_balanced.md))
show the residual errors concentrate among visually similar sub-types (e.g. chaetognath, trichodesmium,
and protist variants, each confused with its own kind).

## Representation & interpretability

Class separability in the 512-d penultimate features (full features, not a 2-D projection;
[`results/representation.md`](results/representation.md)): fine-tuning lifts the silhouette from
-0.042 to +0.043, from slightly-overlapping to marginally separable. Both values sit near zero,
so this is a *supporting* signal (fine-tuning reorganizes the representation, not just the
classifier head), not a strong result. Grad-CAM
([`results/gradcam_examples.png`](results/gradcam_examples.png)) shows the fine-tuned model
attends to the organism body where the frozen backbone (carrying ImageNet features
re-weighted by the head) is more diffuse.

## Calibration & confidence for review

![reliability](results/reliability_finetune_balanced.png)

A single temperature `T` fit on val (predictions unchanged) tightens top-label ECE for every
regime. The four fixed-LR regimes fit **T < 1** (mildly *under*-confident, most so the balanced
model, T = 0.82, which hedges toward rare classes on a head-heavy test set), while the four
tuned higher-LR regimes flip to **T > 1** (*over*-confident, the usual sign of a
better-fit net), a small, real calibration consequence of training the base harder:

| regime | ECE (raw) | ECE (T-scaled) | T |
| --- | --- | --- | --- |
| frozen probe | 0.045 | 0.020 | 0.91 |
| fine-tune | 0.023 | 0.019 | 0.94 |
| fine-tune + balanced | 0.096 | 0.023 | 0.82 |
| fine-tune + logit-adjusted | 0.085 | 0.014 | 0.83 |
| fine-tune (tuned LR+WD) | 0.061 | 0.008 | 1.28 |
| fine-tune + balanced (tuned LR+WD) | 0.048 | 0.023 | 1.22 |
| fine-tune + logit-adjusted (tuned LR+WD) | 0.061 | 0.020 | 1.24 |
| cRT (decoupled) | 0.094 | 0.018 | 1.38 |

For a human-review workflow, the headline tuned model auto-accepting at
max-softmax >= 0.90 covers ~50% of images at ~94% accuracy (full curve in
[`results/finetune_tuned.md`](results/finetune_tuned.md)):

| threshold | coverage | accuracy on accepted |
| --- | --- | --- |
| 0.00 | 1.000 | 0.747 |
| 0.70 | 0.717 | 0.869 |
| 0.90 | 0.500 | 0.941 |

## Robustness across seeds

Each seed redraws the stratified split and reinitializes training, so this spread is
training + split variance, a *different* uncertainty than the bootstrap above (which
resamples the fixed test set). They are complementary and not pooled; headline numbers are
seed 42.

| regime | test acc (mean +/- sd) | macro-F1 (mean +/- sd) |
| --- | --- | --- |
| frozen probe | 0.573 +/- 0.013 | 0.355 +/- 0.012 |
| fine-tune | 0.697 +/- 0.009 | 0.461 +/- 0.010 |
| fine-tune + balanced | 0.633 +/- 0.009 | 0.506 +/- 0.015 |
| fine-tune + logit-adjusted | 0.668 +/- 0.006 | 0.519 +/- 0.009 |

The regime ranking is stable across 3 seeds (n=3, so treat sd as indicative).

## Learning-rate robustness (not tuning)

Re-running `fine-tune` and `fine-tune + balanced` at LR x3 and /3 (seed 42, same 20-epoch
protocol; scored on the seed-42 test split). No LR is selected on val and none is reported
as "best"; this only probes whether the headline ordering is an artifact of the rate.

| regime | LR 3.3e-5 (/3) | LR 1e-4 (headline) | LR 3e-4 (x3) |
| --- | --- | --- | --- |
| fine-tune | 0.596 / 0.267 | 0.702 / 0.472 | 0.737 / 0.597 |
| fine-tune + balanced | 0.536 / 0.350 | 0.634 / 0.506 | 0.687 / 0.572 |

Cells are test acc / macro-F1; delta macro-F1 (balanced - fine-tune) per LR: +0.083, +0.034, -0.025.

**Two takeaways.** (1) The long-tail advantage is LR-sensitive: class-balanced
wins macro-F1 at the protocol LR and below, but at 3x LR plain fine-tune optimizes well
enough to *overtake* it (0.597 vs 0.572). (2) The protocol LR (1e-4, held fixed)
under-trained fine-tuning: at 3e-4 plain fine-tune reaches macro-F1 0.597 (vs 0.472 at
the headline LR). This is what motivated the `finetune_tuned` regime above (LR + weight decay
selected on val), which confirms it: budget-matched, the methods converge to within ~0.03 macro-F1 (the plain
base nominally ahead), and the larger apparent gap was mostly a tuning-budget artifact (see
above). The protocol LR stays fixed, and this sensitivity is reported alongside it.

## When a frozen probe is enough

The `frozen probe` row is the reference point: the same ImageNet backbone, head-only, and here
the weakest of the six (macro-F1 0.352). The takeaway is about *when* that cheap option suffices.
A frozen linear probe is the right call when compute is tight and the pretraining domain is close
to the target; but under real domain shift (ImageNet -> grayscale plankton), with labels and a
little GPU time, end-to-end fine-tuning is worth it (macro-F1 0.352 -> 0.631), and once the
base is tuned an explicit long-tail method helps mainly the rarest classes rather than the whole
table. The lever underneath is backbone quality x domain distance: a frozen probe is only as good
as its features on the target domain. Strong self-supervised backbones (DINOv2-class) on a near domain
can ship frozen; resnet18's ImageNet features transfer poorly to grayscale plankton, which is exactly
why the probe is weak *here* and fine-tuning earns its keep.

## Caveats

- **Random stratified split (in-distribution by design).** A single-cruise benchmark (one ISIIS
  deployment), so a random stratified 70/15/15 split is the standard NDSB protocol and measures
  *in-distribution* classification, not novel-deployment transfer. The Kaggle competition images are
  metadata-scrubbed (no per-image frame/time), but the global numeric ROI IDs form a monotonic
  cross-class sequence (plausibly extraction order), so an ID-contiguous-block split is a usable
  sequence-grouped sensitivity check, and the source release (PlanktonSet 1.0, NCEI 0127422) retains
  the provenance for a true tow/time-disjoint split. The reproducible leakage check is the
  ID-block (sequence-disjoint) split ([`results/idblock/ablation.md`](results/idblock/ablation.md)): under it macro-F1 moves <=0.023 vs random (frozen
  +0.008, fine-tune -0.007, balanced -0.023), so leakage is not materially inflating the reported
  i.i.d. numbers. That balanced drop is the largest of the three and it lands in the tail
  comparison: the balanced-over-fine-tune macro-F1 gap goes from +0.034 [+0.011, +0.053] (random,
  significant) to +0.018 [-0.004, +0.040] (ID-block, not significant), so the tail-rescue result is
  the least robust of the three findings to this proxy (a different split, different fits, and a
  45-image tail bound rather than isolate an adjacency effect); the check covers the three v1
  regimes, not the tuned ones. The ID-block split is a *cheap* content/sequence proxy (it assumes the numeric IDs
  track acquisition order); the definitive test, a tow/time-disjoint split from PlanktonSet 1.0's
  provenance, is the deferred next step, skipped here because the proxy already bounds the
  in-distribution effect at <=0.023, so it is unlikely to overturn these numbers. What that real split
  would actually test is novel-deployment transfer, which this single-cruise benchmark cannot
  answer either way.
- **Noisy tail.** The `few` bucket is 18 classes / 45 test images; its accuracies and the
  macro-F1 CIs are wide/conservative by construction (rare classes vanish in many bootstrap
  resamples). n=3 seeds.
- **Calibration / selection.** Fixed-LR models are mildly under-confident, the well-tuned
  ones mildly over-confident; temperature scaling (fit on val, predictions unchanged) brings
  all to aggregate top-label ECE ~ 0.008-0.023 (no per-class calibration). Model selection, `T`, and
  the tuned LR+WD are all chosen on val.
- **Scope.** Single dataset, single backbone. The four core regimes hold hyperparameters
  fixed (a controlled comparison); `finetune_tuned` uses a small val-based LRxWD grid (4
  configs): model selection on val, not an exhaustive sweep. The extended analysis was added
  after the v1 table shipped; the v1 headline numbers are unchanged.
- **The long-tail result is base-dependent (now budget-matched).** Given every method the same LR x
  weight-decay grid, the regimes converge to within ~0.03 macro-F1 (plain base nominally ahead), the
  long-tail losses keeping the medium/few buckets; most of the apparent under-tuned gap was a
  tuning-budget artifact. Full numbers in
  [the budget-matched comparison](#tuning-the-base-vs-the-long-tail-losses).

## Environment

Developed on a Pascal GPU (GTX 1080 / sm_61), CUDA 11.8, and Python >=3.10 (on 3.12). Pascal is
not required: any CUDA GPU works with its matching torch build (swap the cu118 wheel below for
cu121/cu124), and the unit tests + smoke run work on CPU. The cu118 pin is for exact
reproduction on this hardware. torch/torchvision are not in `requirements.txt`: `timm` depends
on torch, so a plain `pip install` would pull a wheel that doesn't match this GPU. Install from a
clean checkout in this order:

```bash
# 1. the Pascal cu118 build FIRST, so timm does not drag a wrong torch from PyPI. extra-index-url
#    (not index-url) lets PyPI serve the pure-Python deps; the +cu118 tag still pins torch to cu118.
pip install torch==2.7.1+cu118 torchvision==0.22.1+cu118 \
  --extra-index-url https://download.pytorch.org/whl/cu118
# 2. the pinned light extras (numpy/scipy/scikit-learn/pillow/matplotlib/tqdm/timm/pytest)
pip install -r requirements.txt
```

`requirements.txt` is pinned to the versions these results were produced with. The stats use numpy +
scipy, the silhouette uses scikit-learn, and Grad-CAM is hand-rolled.

**Security.** torch 2.7.1 is pinned to the hardware and carries known CVEs that cannot be patched
without changing hardware; this pipeline runs on trusted local data and checkpoints, and every
`torch.load` uses `weights_only=True`, which closes the pickle-deserialization class on torch >=2.6.0
(2.6.0 patched CVE-2025-32434, the earlier `weights_only` load-time bypass). It is research code
for trusted inputs, not a service for untrusted uploads.

## Data

Not downloaded automatically. Expected layout
`data/train/<class_name>/<image>.jpg`:

```bash
kaggle competitions download -c datasciencebowl -f train.zip -p data
unzip -n -q data/train.zip -d data        # -> data/train/<class>/*.jpg
make data                                  # verifies 121 class folders
```

Splits come from the labeled `train/` folder (stratified 70/15/15, seed 42; manifest at
`outputs/split_manifest.csv`). The competition's own `test` set is unlabeled and unused.

**Data & weights provenance.** The dataset is obtained under the Kaggle competition rules and is not
redistributed here (`data/` is gitignored); verify those rules before any commercial use. The
`resnet18` weights are ImageNet-pretrained via timm, and both timm's code and its default weights
(`resnet18.a1_in1k`) are Apache-2.0. The "research-use" restriction belongs to the ImageNet
*dataset*, not to weights trained from it, so it does not apply to these weights.

## Reproduce

```bash
make test            # unit tests: numerics + losses + split logic (no GPU or data needed)
make smoke           # 1-epoch subset run to prove wiring
make all             # frozen + fine-tune + balanced (3-row table)
make all-extended    # full 8-row headline + LR robustness + ID-block leakage (needs GPU + data)
make multiseed-train multiseed   # seeds 123,7 for the four core regimes, then the mean +/- sd table
```

`make all` reproduces three of the four core regimes (a 3-row ablation); `make all-extended` reproduces the
full 8-row headline table (the four-loss ablation, tuned-LR/cRT, and the budget-matched long-tail that
backs Claim 2), the LR-robustness table, and the ID-block leakage tables. The multi-seed sweep stays a
separate opt-in (heavy). Seeds fixed (42);
`outputs/` gitignored, `results/` committed. A selected `best.pth` records its seed, epoch, and val
macro-F1, and the headline tables stamp the git SHA, so a chosen checkpoint can be archived and traced.

## License

MIT (see [`LICENSE`](LICENSE)). The dataset and pretrained weights carry their own terms (see Data).
