"""Mechanistic + representation analysis on the trained checkpoints (no retraining).

Reads cached predictions (outputs/<regime>/preds.npz) and checkpoints, and writes:
  --confusion : row-normalized confusion heatmap for a regime         -> results/confusion_<regime>.png
  --pairs     : most-confused class pairs (with support buckets)      -> results/confusions_<regime>.md
  --deltas    : per-class F1 change finetune -> finetune_balanced     -> results/f1_deltas.md
  --embed     : silhouette of penultimate features (512-d), frozen vs finetune -> results/representation.md
  --gradcam   : Grad-CAM panel, frozen vs finetune                    -> results/gradcam_examples.png
  --all runs everything.  Use --device cpu to stay off the GPU while training runs.
"""
from __future__ import annotations

import argparse
import logging
import os

import numpy as np
import timm
import torch

import data as datamod
import metrics as M
import stats
import viz
from logconf import setup_logging

REGIME_LABEL = {"frozen": "frozen probe", "finetune": "fine-tune",
                "finetune_balanced": "fine-tune + balanced",
                "finetune_logit_adjusted": "fine-tune + logit-adjusted"}
IMAGENET_MEAN = np.array(datamod.IMAGENET_MEAN)
IMAGENET_STD = np.array(datamod.IMAGENET_STD)

# Silhouette (run_embed): test subsample size for the 512-d class-separability check.
EMBED_SUBSAMPLE = 2500
EMBED_SUBSAMPLE_SMOKE = 200


def bucket_of(count) -> str:
    if count >= datamod.MANY_MIN:
        return "many"
    if count < datamod.FEW_MAX:
        return "few"
    return "medium"


def _resolve_device(arg):
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(arg)


def _load_preds(output_dir, regime):
    path = os.path.join(output_dir, regime, "preds.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"missing {path}; run `make all` (train + evaluate) first.")
    return np.load(path)


def _load_ckpt(output_dir, regime, device):
    path = os.path.join(output_dir, regime, "best.pth")
    if not os.path.exists(path):
        raise FileNotFoundError(f"missing {path}; train regime '{regime}' first (see README).")
    return torch.load(path, map_location=device, weights_only=True)


def _build_model(ckpt, device):
    m = timm.create_model(ckpt["backbone"], pretrained=False, num_classes=ckpt["num_classes"])
    m.load_state_dict(ckpt["state_dict"])
    return m.to(device).eval()


def _md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def _write(path, lines):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    logging.info(f"wrote {path}")


# Phase B: mechanistic analysis (predictions only)
def run_confusion(args):
    regime = args.regime
    preds = _load_preds(args.output_dir, regime)
    ckpt = _load_ckpt(args.output_dir, regime, torch.device("cpu"))
    classes = list(ckpt["classes"])
    y_true = preds["y_true_test"]
    y_pred = preds["logits_test"].argmax(1)
    true_names = [classes[i] for i in y_true]
    pred_names = [classes[i] for i in y_pred]
    viz.plot_confusion_matrix(true_names, pred_names, classes,
                              os.path.join(args.results_dir, f"confusion_{regime}.png"),
                              title=f"{REGIME_LABEL.get(regime, regime)}: confusion (row-normalized)")


def run_pairs(args):
    regime = args.regime
    preds = _load_preds(args.output_dir, regime)
    ckpt = _load_ckpt(args.output_dir, regime, torch.device("cpu"))
    classes = list(ckpt["classes"])
    counts = np.asarray(ckpt["train_class_counts"])
    y_true = preds["y_true_test"]
    y_pred = preds["logits_test"].argmax(1)
    n = len(classes)
    conf = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred, strict=True):
        conf[t, p] += 1
    support = conf.sum(axis=1)
    pairs = []
    for t in range(n):
        for p in range(n):
            if t != p and conf[t, p] > 0:
                pairs.append((conf[t, p], t, p))
    pairs.sort(reverse=True)
    rows = []
    for count, t, p in pairs[:args.top_n]:
        rate = count / support[t] if support[t] else 0.0
        rows.append([classes[t], f"{bucket_of(counts[t])}", classes[p], count,
                     f"{rate:.2f}", int(support[t])])
    lines = [f"# {REGIME_LABEL.get(regime, regime)}: most-confused class pairs", "",
             f"Top {args.top_n} off-diagonal confusions on the test split "
             f"(rate = count / true-class test support).", ""]
    lines += _md_table(["true class", "bucket", "predicted as", "count", "rate", "support"], rows)
    _write(os.path.join(args.results_dir, f"confusions_{regime}.md"), lines)


def run_deltas(args):
    a, b = "finetune", "finetune_balanced"
    ckpt = _load_ckpt(args.output_dir, b, torch.device("cpu"))
    classes = list(ckpt["classes"])
    counts = np.asarray(ckpt["train_class_counts"])
    rep = {}
    pred_cache = {}
    for regime in (a, b):
        preds = _load_preds(args.output_dir, regime)
        y_true = preds["y_true_test"]
        y_pred = preds["logits_test"].argmax(1)
        rep[regime] = M.per_class_report(y_true, y_pred, classes)
        pred_cache[regime] = (y_true, y_pred)

    deltas = []  # (delta_f1, class_name, bucket, count, f1_a, f1_b)
    for i, name in enumerate(classes):
        fa = rep[a].get(name, {}).get("f1-score", 0.0)
        fb = rep[b].get(name, {}).get("f1-score", 0.0)
        deltas.append((fb - fa, name, bucket_of(counts[i]), int(counts[i]), fa, fb))
    deltas.sort(reverse=True)

    def fmt_rows(items):
        return [[name, bucket, count, f"{fa:.3f}", f"{fb:.3f}", f"{d:+.3f}"]
                for d, name, bucket, count, fa, fb in items]

    headers = ["class", "bucket", "train n", "F1 finetune", "F1 balanced", "delta-F1"]
    rescues = [d for d in deltas if d[0] > 0][:12]
    regressions = [d for d in deltas if d[0] < 0][-12:][::-1]

    lines = ["# Per-class F1: fine-tune -> fine-tune + balanced", "",
             "What the class-balanced loss rescues vs. sacrifices (test split).", "",
             "## Mean delta-F1 by support bucket", ""]
    bucket_rows = []
    for bk in ("many", "medium", "few"):
        ds = [d[0] for d in deltas if d[2] == bk]
        bucket_rows.append([bk, len(ds), f"{np.mean(ds):+.3f}" if ds else "n/a"])
    lines += _md_table(["bucket", "#classes", "mean delta-F1"], bucket_rows)

    # Rare-class (few-bucket) significance of the recall gain (sources the README claim).
    yt, pe = pred_cache[a]
    _, pb = pred_cache[b]
    few = datamod.support_buckets(counts)["few"]
    fmask = np.isin(yt, few)
    rec_a = float((pe[fmask] == yt[fmask]).mean())
    rec_b = float((pb[fmask] == yt[fmask]).mean())
    n_improved = int(sum((pb[yt == c] == c).mean() > (pe[yt == c] == c).mean()
                         for c in few if (yt == c).any()))
    rec_ci = stats.paired_diff_ci(yt[fmask], pe[fmask], pb[fmask],
                                  M.accuracy_metric, seed=datamod.SEED)
    mc = stats.mcnemar_exact(yt[fmask], pe[fmask], pb[fmask])
    lines += ["",
              f"Rare-class (few bucket): {len(few)} classes / {int(fmask.sum())} test images; "
              f"recall {rec_a:.3f} (fine-tune) -> {rec_b:.3f} (balanced); "
              f"{n_improved} of {len(few)} classes improve recall; "
              f"aggregate gain {rec_ci.point:+.3f} [{rec_ci.low:+.3f}, {rec_ci.high:+.3f}] "
              f"(paired bootstrap), few-bucket McNemar p = {mc['p_value']:.1e}."]
    lines += ["", "## Biggest tail rescues (top delta-F1)", ""]
    lines += _md_table(headers, fmt_rows(rescues))
    lines += ["", "## Biggest head regressions (most negative delta-F1)", ""]
    lines += _md_table(headers, fmt_rows(regressions))
    _write(os.path.join(args.results_dir, "f1_deltas.md"), lines)


# Phase C: representation + interpretability (needs the model; runs on cpu or cuda)
def extract_features(model, loader, device, max_n=None):
    """Penultimate (post global-pool) features via a forward hook -> (labels, features)."""
    store = {}
    handle = model.global_pool.register_forward_hook(lambda m, i, o: store.__setitem__("f", o.detach()))
    feats, ys = [], []
    seen = 0
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            model(x)
            feats.append(store["f"].cpu().numpy())
            ys.append(y.numpy())
            seen += len(y)
            if max_n and seen >= max_n:
                break
    handle.remove()
    return np.concatenate(ys), np.concatenate(feats)


def run_embed(args):
    from sklearn.metrics import silhouette_score

    device = _resolve_device(args.device)
    n_sub = EMBED_SUBSAMPLE_SMOKE if args.smoke else EMBED_SUBSAMPLE
    sub_idx = None
    rows = []
    for regime in ("frozen", "finetune"):
        ckpt = _load_ckpt(args.output_dir, regime, device)
        model = _build_model(ckpt, device)
        bundle = datamod.build_dataloaders(
            args.data_dir, batch_size=128, img_size=ckpt.get("img_size", 224),
            seed=args.seed, num_workers=args.num_workers,
            smoke=args.smoke, smoke_eval_n=n_sub)
        y, feats = extract_features(model, bundle["test_loader"], device)
        if sub_idx is None:  # one seeded subset, reused across regimes (same images)
            rng = np.random.default_rng(args.seed)
            k = min(n_sub, len(y))
            sub_idx = np.sort(rng.choice(len(y), size=k, replace=False))
        sub_feats, sub_y = feats[sub_idx], y[sub_idx]
        try:
            sil = silhouette_score(sub_feats, sub_y)  # class separability in the 512-d space
        except Exception:
            sil = float("nan")
        logging.info("%s features: silhouette %.3f (n=%d, dim=%d)", regime, sil, len(sub_y),
                     sub_feats.shape[1])
        rows.append([REGIME_LABEL[regime], f"{sil:+.3f}", len(sub_y), int(sub_feats.shape[1])])
    lines = ["# Representation: class separability (penultimate features)", "",
             f"Silhouette over a seeded {n_sub}-image test subsample, on the full penultimate "
             "features (not a 2-D projection). Higher = better class separability; near zero = "
             "overlapping classes.", ""]
    lines += _md_table(["regime", "silhouette", "n", "dim"], rows)
    _write(os.path.join(args.results_dir, "representation.md"), lines)


def grad_cam(model, x, target, device):
    """Grad-CAM heatmap on layer4 for one image x (1,3,H,W). Returns (H,W) in [0,1]."""
    acts, grads = {}, {}
    h1 = model.layer4.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = model.layer4.register_full_backward_hook(lambda m, _gi, go: grads.__setitem__("g", go[0]))
    model.eval()
    x = x.to(device).clone().requires_grad_(True)
    with torch.set_grad_enabled(True):
        logits = model(x)
        model.zero_grad(set_to_none=True)
        logits[0, target].backward()
    a, g = acts["a"][0], grads["g"][0]            # (512,7,7)
    cam = torch.relu((g.mean(dim=(1, 2))[:, None, None] * a).sum(0))
    cam = torch.nn.functional.interpolate(cam[None, None], size=x.shape[-2:],
                                          mode="bilinear", align_corners=False)[0, 0]
    cam = cam / (cam.max() + 1e-8)
    h1.remove()
    h2.remove()
    return cam.detach().cpu().numpy()


def _denorm(t):
    img = t.cpu().numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(img, 0.0, 1.0)


def run_gradcam(args):
    device = _resolve_device(args.device)
    fe, fr = _load_preds(args.output_dir, "finetune"), _load_preds(args.output_dir, "frozen")
    yt = fe["y_true_test"]
    fe_pred, fr_pred = fe["logits_test"].argmax(1), fr["logits_test"].argmax(1)
    rng = np.random.default_rng(args.seed)

    def pick(mask, k):
        idx = np.where(mask)[0]
        return list(rng.choice(idx, size=min(k, len(idx)), replace=False)) if len(idx) else []

    n_each = 1 if args.smoke else 2
    rescued = pick((fe_pred == yt) & (fr_pred != yt), n_each + 1)
    both_right = pick((fe_pred == yt) & (fr_pred == yt), n_each)
    both_wrong = pick((fe_pred != yt) & (fr_pred != yt), n_each)
    chosen = [("rescued", i) for i in rescued] + [("both right", i) for i in both_right] \
        + [("both wrong", i) for i in both_wrong]

    models, classes = {}, None
    for regime in ("frozen", "finetune"):
        ckpt = _load_ckpt(args.output_dir, regime, device)
        models[regime] = _build_model(ckpt, device)
        if classes is None:
            classes = list(ckpt["classes"])
    bundle = datamod.build_dataloaders(args.data_dir, batch_size=1,
                                       img_size=224, seed=args.seed, num_workers=0)
    test_ds = bundle["test_loader"].dataset

    rows = []
    for tag, i in chosen:
        img_t, label = test_ds[i]
        x = img_t.unsqueeze(0)
        cams = {regime: grad_cam(models[regime], x, int(label), device) for regime in ("frozen", "finetune")}
        caption = f"{tag}\ntrue: {classes[label][:16]}\nFT:{classes[fe_pred[i]][:10]}/FZ:{classes[fr_pred[i]][:10]}"
        rows.append({"image": _denorm(img_t), "cams": cams, "caption": caption})
    viz.plot_gradcam_panel(rows, os.path.join(args.results_dir, "gradcam_examples.png"),
                           title="Grad-CAM (layer4): frozen vs fine-tune")


def main():
    setup_logging()
    ap = argparse.ArgumentParser(description="Mechanistic + representation analysis")
    ap.add_argument("--confusion", action="store_true")
    ap.add_argument("--pairs", action="store_true")
    ap.add_argument("--deltas", action="store_true")
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("--gradcam", action="store_true")
    ap.add_argument("--all", action="store_true", help="run every analysis")
    ap.add_argument("--regime", default="finetune_balanced", help="regime for confusion/pairs")
    ap.add_argument("--top-n", type=int, default=15)
    ap.add_argument("--data-dir", default=datamod.DEFAULT_DATA_DIR)
    ap.add_argument("--output-dir", default="outputs")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=datamod.SEED)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    def want(flag):
        return args.all or getattr(args, flag)

    if want("confusion"):
        run_confusion(args)
    if want("pairs"):
        run_pairs(args)
    if want("deltas"):
        run_deltas(args)
    if want("embed"):
        run_embed(args)
    if want("gradcam"):
        run_gradcam(args)
    logging.info("done")


if __name__ == "__main__":
    main()
