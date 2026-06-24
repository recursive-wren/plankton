"""Multi-seed robustness: evaluate each regime's per-seed checkpoint on the test split and
report mean +/- sd of the headline metrics.

Each seed **redraws the stratified split and reinitializes training**, so the spread
captures split + optimization variance together; a DIFFERENT uncertainty than the
bootstrap CIs in `ablation.md` (which resample the fixed test set). The two are
complementary and are not pooled. Headline numbers in the ablation table are seed 42.

Checkpoints: seed 42 at outputs/<regime>/best.pth; other seeds at
outputs/<regime>/seed<seed>/best.pth (train.py --seed-subdir). Each checkpoint is scored
on the test split of ITS OWN seed (matching the split it was trained on).
"""
from __future__ import annotations

import argparse
import logging
import os

import numpy as np
import torch

import data as datamod
import evaluate as E
import metrics as M
import provenance
from logconf import setup_logging

REGIMES = ("frozen", "finetune", "finetune_balanced", "finetune_logit_adjusted")


def _ckpt_path(output_dir, regime, seed, headline_seed):
    p = (os.path.join(output_dir, regime, "best.pth") if seed == headline_seed
         else os.path.join(output_dir, regime, f"seed{seed}", "best.pth"))
    return p if os.path.exists(p) else None


def eval_seed(regime, seed, args, device):
    path = _ckpt_path(args.output_dir, regime, seed, args.headline_seed)
    if path is None:
        return None
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = E.load_model(ckpt, device)
    bundle = datamod.build_dataloaders(args.data_dir, batch_size=args.batch_size,
                                       img_size=ckpt.get("img_size", 224),
                                       seed=seed, num_workers=args.num_workers)
    y_true, logits = E.collect_logits(model, bundle["test_loader"], device, device.type == "cuda")
    y_pred = logits.argmax(1)
    return (M.accuracy_metric(y_true, y_pred),
            M.macro_f1_metric(y_true, y_pred, ckpt["num_classes"]))


def _mean_sd(xs):
    if len(xs) > 1:
        return f"{np.mean(xs):.3f} +/- {np.std(xs, ddof=1):.3f}"
    return f"{xs[0]:.3f} (n=1)"


def main():
    setup_logging()
    ap = argparse.ArgumentParser(description="Multi-seed robustness aggregation")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 7])
    ap.add_argument("--headline-seed", type=int, default=42)
    ap.add_argument("--data-dir", default=datamod.DEFAULT_DATA_DIR)
    ap.add_argument("--output-dir", default="outputs")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for regime in REGIMES:
        accs, f1s, used = [], [], []
        for seed in args.seeds:
            r = eval_seed(regime, seed, args, device)
            if r:
                accs.append(r[0])
                f1s.append(r[1])
                used.append(seed)
                logging.info(f"{regime} seed{seed}: acc {r[0]:.4f} macroF1 {r[1]:.4f}")
        if accs:
            rows.append((regime, used, accs, f1s))

    L = ["# Multi-seed robustness (test split)", "",
         "Each seed **redraws the stratified split and reinitializes training**, so the spread "
         "captures split + optimization variance together; distinct from the bootstrap CIs in "
         "`ablation.md`, which resample the fixed test set. The two are complementary; headline "
         "numbers are seed 42.", "",
         "| regime | seeds | test acc (mean +/- sd) | macro-F1 (mean +/- sd) |",
         "| --- | --- | --- | --- |"]
    for regime, used, accs, f1s in rows:
        L.append(f"| {E.REGIME_LABEL.get(regime, regime)} | {','.join(map(str, used))} "
                 f"| {_mean_sd(accs)} | {_mean_sd(f1s)} |")
    L += ["", provenance.provenance_line(extra={"seeds": ",".join(map(str, args.seeds))})]

    os.makedirs(args.results_dir, exist_ok=True)
    path = os.path.join(args.results_dir, "multiseed.md")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    logging.info(f"wrote {path}")


if __name__ == "__main__":
    main()
