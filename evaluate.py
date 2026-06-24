"""Evaluate trained checkpoints on the test split and write results/ tables.

Per regime -> results/<regime>.md: overall (accuracy / macro-F1 / weighted-F1 / top-label
ECE), accuracy by support bucket, and a coverage/accuracy table.
--ablation collates the three regimes into results/ablation.md.

Usage:
  python evaluate.py --all          # evaluate every regime with a checkpoint + write ablation.md
  python evaluate.py --regime frozen
  python evaluate.py --ablation     # rebuild results/ablation.md from cached summaries
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from functools import partial

import numpy as np
import timm
import torch
from torch.amp import autocast

import calibration
import data as datamod
import metrics as M
import provenance
import stats
import viz
from logconf import setup_logging

REGIMES = ("frozen", "finetune", "finetune_balanced", "finetune_logit_adjusted",
           "finetune_tuned", "finetune_balanced_tuned", "finetune_logit_adjusted_tuned", "crt")
REGIME_LABEL = {
    "frozen": "frozen probe",
    "finetune": "fine-tune",
    "finetune_balanced": "fine-tune + balanced",
    "finetune_logit_adjusted": "fine-tune + logit-adjusted",
    "finetune_tuned": "fine-tune (tuned LR+WD)",
    "finetune_balanced_tuned": "fine-tune + balanced (tuned LR+WD)",
    "finetune_logit_adjusted_tuned": "fine-tune + logit-adjusted (tuned LR+WD)",
    "crt": "cRT (decoupled)",
}


def _fmt(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x:.4f}"


def _fmt3(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x:.3f}"


def load_model(ckpt, device):
    model = timm.create_model(ckpt["backbone"], pretrained=False, num_classes=ckpt["num_classes"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def collect_logits(model, loader, device, use_amp):
    """Return (labels, logits) over a loader; full logits are kept for temperature scaling."""
    logits_all, trues = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=use_amp):
            logits = model(x)
        logits_all.append(logits.float().cpu().numpy())
        trues.append(y.numpy())
    return np.concatenate(trues), np.concatenate(logits_all)


def write_regime_md(regime, ckpt, n_test, overall, ece, by_sup, cov, path, temperature, ece_after,
                    acc_ci, f1_ci):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    L = [f"# {REGIME_LABEL.get(regime, regime)}: test results", ""]
    L.append(f"Checkpoint `{regime}/best.pth` (best val macro-F1 "
             f"{_fmt(ckpt.get('best_val_macro_f1'))} @ epoch {ckpt.get('epoch', '?')}); "
             f"test set = {n_test} images.")
    L += ["", "## Overall (point [95% bootstrap CI] over test images)", "",
          "| accuracy | macro-F1 | weighted-F1 | top-label ECE |",
          "| --- | --- | --- | --- |",
          f"| {acc_ci.point:.3f} [{acc_ci.low:.3f}, {acc_ci.high:.3f}] "
          f"| {f1_ci.point:.3f} [{f1_ci.low:.3f}, {f1_ci.high:.3f}] "
          f"| {overall['weighted_f1']:.3f} | {ece:.4f} |", ""]
    L += ["## Calibration: temperature scaling (T fit on val; predictions unchanged)", "",
          "| | top-label ECE |",
          "| --- | --- |",
          f"| uncalibrated (T = 1) | {ece:.4f} |",
          f"| temperature-scaled (T = {temperature:.3f}) | {ece_after:.4f} |", "",
          f"![reliability](reliability_{regime}.png)", ""]
    L += ["## Accuracy by support bucket (train count: many >=100, medium 20-99, few <20)", "",
          "| bucket | #classes | #test images | accuracy |",
          "| --- | --- | --- | --- |"]
    for b in ("many", "medium", "few"):
        d = by_sup[b]
        L.append(f"| {b} | {d['n_classes']} | {d['n_samples']} | {_fmt(d['accuracy'])} |")
    L += ["", "## Coverage vs. accuracy (auto-accept where max-softmax >= t)", "",
          "| threshold | coverage | accuracy | #accepted |",
          "| --- | --- | --- | --- |"]
    for r in cov:
        L.append(f"| {r['threshold']:.2f} | {r['coverage']:.4f} | {_fmt(r['accuracy'])} | {r['n']} |")
    L.append("")
    with open(path, "w") as f:
        f.write("\n".join(L))
    logging.info(f"wrote {path}")


def _load_preds(output_dir, regime):
    p = os.path.join(output_dir, regime, "preds.npz")
    return np.load(p) if os.path.exists(p) else None


def build_ablation(summaries, results_dir, output_dir="outputs", seed=datamod.SEED):
    summaries = [s for s in summaries if s]
    rank = {r: i for i, r in enumerate(REGIMES)}
    summaries.sort(key=lambda s: rank.get(s["regime"], 99))
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, "ablation.md")

    def ci(s, key):
        c = s.get(key)
        return f" [{c[0]:.3f}, {c[1]:.3f}]" if c else ""

    L = ["# Ablation: test split", "",
         "Point estimate with 95% bootstrap CI (2000 resamples over test images; i.i.d.; this "
         "dataset has no instrument/deployment grouping to cluster on).", "",
         "| regime | test acc | macro-F1 | many | medium | few |",
         "| --- | --- | --- | --- | --- | --- |"]
    for s in summaries:
        L.append(f"| {REGIME_LABEL.get(s['regime'], s['regime'])} "
                 f"| {s['accuracy']:.3f}{ci(s, 'acc_ci')} | {s['macro_f1']:.3f}{ci(s, 'f1_ci')} "
                 f"| {_fmt3(s['many'])} | {_fmt3(s['medium'])} | {_fmt3(s['few'])} |")
    L.append("")

    # Paired differences: resample test images once per replicate, apply to BOTH regimes.
    present = {s["regime"] for s in summaries}
    diff_lines = []
    for a, b in (("frozen", "finetune"),
                 ("finetune", "finetune_balanced"),
                 ("finetune", "finetune_logit_adjusted"),
                 ("finetune_balanced", "finetune_logit_adjusted"),
                 ("finetune", "finetune_tuned"),
                 ("finetune_balanced", "finetune_tuned"),
                 ("finetune_logit_adjusted", "finetune_tuned"),
                 ("finetune_balanced", "finetune_balanced_tuned"),
                 ("finetune_logit_adjusted", "finetune_logit_adjusted_tuned"),
                 ("finetune_balanced_tuned", "finetune_tuned"),
                 ("finetune_logit_adjusted_tuned", "finetune_tuned"),
                 ("finetune_tuned", "crt"),
                 ("finetune_balanced", "crt")):
        if not (a in present and b in present):
            continue
        pa, pb = _load_preds(output_dir, a), _load_preds(output_dir, b)
        if pa is None or pb is None:
            continue
        yt = pa["y_true_test"]
        assert np.array_equal(yt, pb["y_true_test"]), f"test order mismatch: {a} vs {b}"
        pred_a, pred_b = pa["logits_test"].argmax(1), pb["logits_test"].argmax(1)
        ncls = pa["logits_test"].shape[1]
        acc_d = stats.paired_diff_ci(yt, pred_a, pred_b, M.accuracy_metric, seed=seed)
        f1_d = stats.paired_diff_ci(
            yt, pred_a, pred_b, partial(M.macro_f1_metric, num_classes=ncls), seed=seed)
        mc = stats.mcnemar_exact(yt, pred_a, pred_b)
        diff_lines.append(
            f"| {REGIME_LABEL.get(b, b)} - {REGIME_LABEL.get(a, a)} "
            f"| {acc_d.point:+.3f} [{acc_d.low:+.3f}, {acc_d.high:+.3f}] "
            f"| {f1_d.point:+.3f} [{f1_d.low:+.3f}, {f1_d.high:+.3f}] | {mc['p_value']:.2g} |")
    if diff_lines:
        L += ["## Paired differences (delta = second - first; CI excluding 0 => significant)", "",
              "| comparison | delta accuracy | delta macro-F1 | McNemar p (acc) |",
              "| --- | --- | --- | --- |", *diff_lines, ""]

    L.append(provenance.provenance_line(seed=seed, extra={"n_boot": 2000}))
    with open(path, "w") as f:
        f.write("\n".join(L))
    logging.info(f"wrote {path}")


def evaluate_regime(regime, args, device):
    ckpt_path = os.path.join(args.output_dir, regime, "best.pth")
    if not os.path.exists(ckpt_path):
        logging.warning(f"skip {regime}: no checkpoint at {ckpt_path}")
        return None
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = load_model(ckpt, device)
    bundle = datamod.build_dataloaders(
        args.data_dir, batch_size=args.batch_size,
        img_size=ckpt.get("img_size", args.img_size),
        seed=args.seed, num_workers=args.num_workers,
        split_mode=args.split_mode,
    )
    if ckpt["num_classes"] != bundle["num_classes"]:
        raise ValueError(
            f"checkpoint '{regime}' has {ckpt['num_classes']} classes but the data has "
            f"{bundle['num_classes']}; the checkpoint and data directory are out of sync."
        )
    use_amp = device.type == "cuda"
    y_true, logits = collect_logits(model, bundle["test_loader"], device, use_amp)
    y_val, logits_val = collect_logits(model, bundle["val_loader"], device, use_amp)
    counts = np.asarray(ckpt["train_class_counts"])

    # Cache predictions so the analysis steps (CIs, confusion) need no GPU and
    # so the paired bootstrap can align regimes by test-image row (test loader is unshuffled).
    np.savez(os.path.join(args.output_dir, regime, "preds.npz"),
             y_true_test=y_true, logits_test=logits, y_true_val=y_val, logits_val=logits_val)

    conf = calibration.apply_temperature(logits, 1.0).max(axis=1)
    y_pred = logits.argmax(axis=1)
    correct = (y_true == y_pred).astype(int)

    overall = M.overall_metrics(y_true, y_pred)
    ece = M.top_label_ece(conf, correct, n_bins=15)
    by_sup = M.by_support_accuracy(y_true, y_pred, counts)
    cov = M.coverage_accuracy_table(conf, correct)

    # Post-hoc temperature scaling: fit T on val logits, recompute test ECE (predictions unchanged).
    temperature = calibration.fit_temperature(logits_val, y_val)
    conf_cal = calibration.apply_temperature(logits, temperature).max(axis=1)
    ece_after = M.top_label_ece(conf_cal, correct, n_bins=15)

    # 95% bootstrap CIs over test images (i.i.d.; no grouping metadata exists).
    num_classes = ckpt["num_classes"]
    acc_ci = stats.bootstrap_metric_ci(y_true, y_pred, M.accuracy_metric, seed=args.seed)
    f1_ci = stats.bootstrap_metric_ci(
        y_true, y_pred, partial(M.macro_f1_metric, num_classes=num_classes), seed=args.seed)

    # Reliability diagram before vs after temperature scaling (binning shared with the ECE).
    viz.plot_reliability(
        [(f"uncalibrated (ECE {ece:.3f})", M.reliability_bins(conf, correct)),
         (f"T-scaled (ECE {ece_after:.3f})", M.reliability_bins(conf_cal, correct))],
        os.path.join(args.results_dir, f"reliability_{regime}.png"),
        title=f"{REGIME_LABEL.get(regime, regime)}: reliability",
    )

    write_regime_md(regime, ckpt, len(y_true), overall, ece, by_sup, cov,
                    os.path.join(args.results_dir, f"{regime}.md"), temperature, ece_after,
                    acc_ci, f1_ci)
    logging.info(f"{regime}: acc {acc_ci.point:.3f}[{acc_ci.low:.3f},{acc_ci.high:.3f}] | "
          f"macroF1 {f1_ci.point:.3f}[{f1_ci.low:.3f},{f1_ci.high:.3f}] | "
          f"ECE {ece:.4f}->{ece_after:.4f} (T={temperature:.2f}) | "
          f"many {_fmt(by_sup['many']['accuracy'])} medium {_fmt(by_sup['medium']['accuracy'])} "
          f"few {_fmt(by_sup['few']['accuracy'])}")
    return {
        "regime": regime, "n_test": int(len(y_true)),
        # Point estimates come from the same estimators as their CIs (fixed label set),
        # matching the per-regime tables, so a point can never diverge from its interval.
        "accuracy": acc_ci.point, "macro_f1": f1_ci.point,
        "weighted_f1": overall["weighted_f1"], "ece": ece,
        "ece_cal": ece_after, "temperature": temperature,
        "acc_ci": [acc_ci.low, acc_ci.high], "f1_ci": [f1_ci.low, f1_ci.high],
        "many": by_sup["many"]["accuracy"], "medium": by_sup["medium"]["accuracy"],
        "few": by_sup["few"]["accuracy"],
    }


def main():
    setup_logging()
    ap = argparse.ArgumentParser(description="Evaluate plankton ablation checkpoints")
    ap.add_argument("--all", action="store_true", help="evaluate every regime with a checkpoint")
    ap.add_argument("--ablation", action="store_true", help="rebuild results/ablation.md from cache")
    ap.add_argument("--regime", choices=REGIMES)
    ap.add_argument("--data-dir", default=datamod.DEFAULT_DATA_DIR)
    ap.add_argument("--output-dir", default="outputs")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--img-size", type=int, default=datamod.DEFAULT_IMG_SIZE)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=datamod.SEED)
    ap.add_argument("--split-mode", default="random", choices=["random", "id_block"])
    args = ap.parse_args()

    summary_cache = os.path.join(args.output_dir, "eval_summary.json")

    # --ablation alone: just rebuild the table from cached summaries.
    if args.ablation and not args.all and not args.regime:
        if os.path.exists(summary_cache):
            with open(summary_cache) as f:
                build_ablation(json.load(f), args.results_dir, args.output_dir, args.seed)
        else:
            logging.warning(f"no {summary_cache}; run `python evaluate.py --all` first.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        logging.info(f"device: {torch.cuda.get_device_name(0)}")
    regimes = [args.regime] if args.regime else list(REGIMES)
    summaries = [s for s in (evaluate_regime(r, args, device) for r in regimes) if s]
    if summaries:
        with open(summary_cache, "w") as f:
            json.dump(summaries, f, indent=2)
        build_ablation(summaries, args.results_dir, args.output_dir, args.seed)
    else:
        logging.warning("no checkpoints evaluated.")


if __name__ == "__main__":
    main()
