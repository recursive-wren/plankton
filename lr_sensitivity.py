"""Learning-rate robustness (NOT tuning).

Re-evaluates fine-tune and class-balanced at LR x3 and /3 (seed 42, same protocol) to check the
headline ordering is not an artifact of the chosen rate. We never select an LR on val and do not
report a "best" LR; this only probes whether the headline ordering survives the perturbation. It
does not fully: class-balanced wins macro-F1 at the protocol LR and below but is overtaken at 3x
LR (the LR-sensitivity finding reported in the README).

Checkpoints: lr=1e-4 (headline) at outputs/<regime>/best.pth; swept LRs at
outputs/lrsweep/<tag>/<regime>/best.pth (train.py --lr --output-dir; no code change).
"""
from __future__ import annotations

import argparse
import logging
import os

import torch

import data as datamod
import evaluate as E
import metrics as M
import provenance
from logconf import setup_logging

REGIMES = ("finetune", "finetune_balanced")
# (column label, subdir under --output-dir; "" = the headline lr=1e-4 run in --output-dir itself)
LR_POINTS = [("3.3e-5", "lrsweep/lr3.3e-5"), ("1e-4 (headline)", ""), ("3e-4", "lrsweep/lr3e-4")]


def eval_ckpt(path, seed, args, device):
    if not os.path.exists(path):
        return None
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = E.load_model(ckpt, device)
    bundle = datamod.build_dataloaders(args.data_dir, batch_size=args.batch_size,
                                       img_size=ckpt.get("img_size", 224),
                                       seed=seed, num_workers=args.num_workers)
    y_true, logits = E.collect_logits(model, bundle["test_loader"], device, device.type == "cuda")
    y_pred = logits.argmax(1)
    return M.accuracy_metric(y_true, y_pred), M.macro_f1_metric(y_true, y_pred, ckpt["num_classes"])


def main():
    setup_logging()
    ap = argparse.ArgumentParser(description="LR robustness aggregation")
    ap.add_argument("--data-dir", default=datamod.DEFAULT_DATA_DIR)
    ap.add_argument("--output-dir", default="outputs")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--seed", type=int, default=datamod.SEED)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = {r: {} for r in REGIMES}  # results[regime][label] = (acc, macro_f1)
    for label, sub in LR_POINTS:
        base = args.output_dir if sub == "" else os.path.join(args.output_dir, sub)
        for regime in REGIMES:
            r = eval_ckpt(os.path.join(base, regime, "best.pth"), args.seed, args, device)
            if r:
                results[regime][label] = r
                logging.info(f"{regime} {label}: acc {r[0]:.4f} macroF1 {r[1]:.4f}")

    labels = [lab for lab, _ in LR_POINTS]
    header = ["regime"] + [f"lr {lab} (acc / macro-F1)" for lab in labels]
    L = ["# Learning-rate robustness (not tuning)", "",
         "Fine-tune and class-balanced re-run at LR x3 and /3 (seed 42, same 20-epoch protocol), "
         "scored on the seed-42 test split. This checks the headline ordering is not an artifact of "
         "the learning rate; **no LR is selected on val and none is reported as \"best\".**", "",
         "| " + " | ".join(header) + " |",
         "| " + " | ".join("---" for _ in header) + " |"]
    for regime in REGIMES:
        cells = [E.REGIME_LABEL.get(regime, regime)]
        for lab in labels:
            ac = results[regime].get(lab)
            cells.append(f"{ac[0]:.3f} / {ac[1]:.3f}" if ac else "n/a")
        L.append("| " + " | ".join(cells) + " |")

    deltas = []
    for lab in labels:
        if lab in results["finetune"] and lab in results["finetune_balanced"]:
            deltas.append((lab, results["finetune_balanced"][lab][1] - results["finetune"][lab][1]))
    if deltas:
        ok = all(d > 0 for _, d in deltas)
        shown = ", ".join(f"{lab}: {d:+.3f}" for lab, d in deltas)
        L += ["",
              f"**Ordering check**: (class-balanced - fine-tune) macro-F1 per LR: {shown}. "
              f"Class-balanced **{'wins' if ok else 'does not win'}** macro-F1 at every LR tested."]
    L += ["", provenance.provenance_line(seed=args.seed)]

    os.makedirs(args.results_dir, exist_ok=True)
    out = os.path.join(args.results_dir, "lr_sensitivity.md")
    with open(out, "w") as f:
        f.write("\n".join(L) + "\n")
    logging.info(f"wrote {out}")


if __name__ == "__main__":
    main()
