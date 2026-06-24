"""Promote the best-by-VALIDATION grid candidate of a regime to outputs/<regime>/best.pth.

The finetune_tuned (LR x weight-decay) grid trains each config into
<grid-dir>/<config>/<regime>/best.pth (each checkpoint carries best_val_macro_f1). We pick
the max on the VALIDATION metric (no test leakage) and copy its checkpoint + log.csv up to
outputs/<regime>/ (the canonical path evaluate.py reads).
"""
from __future__ import annotations

import argparse
import glob
import logging
import os
import shutil

import torch

from logconf import setup_logging


def main():
    setup_logging()
    ap = argparse.ArgumentParser(description="Select best-by-val grid candidate for a regime")
    ap.add_argument("--regime", required=True)
    ap.add_argument("--grid-dir", required=True,
                    help="dir holding <config>/<regime>/best.pth candidates")
    ap.add_argument("--output-dir", default="outputs")
    args = ap.parse_args()

    candidates = sorted(glob.glob(os.path.join(args.grid_dir, "*", args.regime, "best.pth")))
    if not candidates:
        logging.warning(f"no candidates under {args.grid_dir}/*/{args.regime}/best.pth")
        return

    best = None  # (val_macro_f1, ckpt_path)
    for path in candidates:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        val = float(ckpt.get("best_val_macro_f1", -1.0))
        logging.info(f"{os.path.relpath(path, args.grid_dir)}: val macro-F1 {val:.4f}")
        if best is None or val > best[0]:
            best = (val, path)

    val, path = best
    src_dir = os.path.dirname(path)
    dest = os.path.join(args.output_dir, args.regime)
    os.makedirs(dest, exist_ok=True)
    shutil.copy(path, os.path.join(dest, "best.pth"))
    log = os.path.join(src_dir, "log.csv")
    if os.path.exists(log):
        shutil.copy(log, os.path.join(dest, "log.csv"))
    logging.info(f"selected {os.path.relpath(path, args.grid_dir)} "
          f"(val macro-F1 {val:.4f}) -> {dest}/best.pth")


if __name__ == "__main__":
    main()
