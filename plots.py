"""Training-curve plots from the per-epoch CSV logs -> results/training_curves.png.

Two panels: train/val loss per regime, and val macro-F1 per regime (the model-selection
metric). The confusion matrix lives in the analysis step (`analysis.py --confusion`).
"""
from __future__ import annotations

import argparse
import csv
import logging
import os

import matplotlib

from logconf import setup_logging

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

REGIMES = ("frozen", "finetune", "finetune_balanced", "finetune_logit_adjusted",
           "finetune_tuned", "crt")


def read_log(path) -> dict:
    cols = ["epoch", "train_loss", "val_loss", "val_acc", "val_macro_f1"]
    rows = {c: [] for c in cols}
    with open(path) as f:
        for r in csv.DictReader(f):
            for c in cols:
                rows[c].append(float(r[c]))
    return rows


def main():
    setup_logging()
    ap = argparse.ArgumentParser(description="Plot training curves")
    ap.add_argument("--output-dir", default="outputs")
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()

    logs = {}
    for r in REGIMES:
        p = os.path.join(args.output_dir, r, "log.csv")
        if os.path.exists(p):
            logs[r] = read_log(p)
    if not logs:
        logging.warning(f"no log.csv under {args.output_dir}/<regime>/; train first.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for r, lg in logs.items():
        axes[0].plot(lg["epoch"], lg["train_loss"], "--", alpha=0.8, label=f"{r} train")
        axes[0].plot(lg["epoch"], lg["val_loss"], "-", label=f"{r} val")
        axes[1].plot(lg["epoch"], lg["val_macro_f1"], "-o", ms=3, label=r)
    axes[0].set(title="Loss", xlabel="epoch", ylabel="cross-entropy")
    axes[0].legend(fontsize=7)
    axes[1].set(title="Validation macro-F1", xlabel="epoch", ylabel="macro-F1")
    axes[1].legend(fontsize=8)
    fig.tight_layout()

    os.makedirs(args.results_dir, exist_ok=True)
    out = os.path.join(args.results_dir, "training_curves.png")
    fig.savefig(out, dpi=130, metadata={"Software": None})
    logging.info(f"wrote {out}")


if __name__ == "__main__":
    main()
