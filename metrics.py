"""Classification metrics for the Plankton ablation.

sklearn for the standard metrics; hand-written top-label ECE + coverage/accuracy table
(the two implemented by hand for transparency). All functions take numpy arrays.

Tested in tests/test_metrics.py.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score

from data import support_buckets


def overall_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def accuracy_metric(y_true, y_pred) -> float:
    """Accuracy as a bare (y_true, y_pred) callable for the bootstrap."""
    return float(accuracy_score(y_true, y_pred))


def macro_f1_metric(y_true, y_pred, num_classes: int) -> float:
    """Macro-F1 over a FIXED label set range(num_classes); pass via functools.partial.

    The fixed label set is essential under bootstrap resampling: rare classes vanish in
    many replicates, and inferring labels from the resample would inflate macro-F1. Using
    all classes with zero_division=0 instead makes tail-heavy resamples conservative.
    """
    return float(f1_score(y_true, y_pred, labels=list(range(num_classes)),
                          average="macro", zero_division=0))


def per_class_report(y_true, y_pred, class_names) -> dict:
    """sklearn classification_report (dict form) over all classes."""
    return classification_report(
        y_true, y_pred, labels=list(range(len(class_names))),
        target_names=class_names, output_dict=True, zero_division=0,
    )


def by_support_accuracy(y_true, y_pred, train_class_counts) -> dict:
    """Accuracy within each support bucket; a test sample is bucketed by its TRUE class."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = {}
    for name, classes in support_buckets(train_class_counts).items():
        mask = np.isin(y_true, classes)
        n = int(mask.sum())
        acc = float((y_pred[mask] == y_true[mask]).mean()) if n else float("nan")
        out[name] = {"accuracy": acc, "n_classes": int(len(classes)), "n_samples": n}
    return out


def reliability_bins(confidences, correct, n_bins: int = 15) -> list:
    """Per-bin {conf, acc, count} for equal-width bins on the max-softmax confidence.

    Shared by `top_label_ece` and the reliability diagram so the number and the picture
    use identical binning.
    """
    confidences = np.asarray(confidences, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if len(confidences) == 0:
        return []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(confidences, edges) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        in_bin = idx == b
        cnt = int(in_bin.sum())
        if cnt:
            rows.append({"conf": float(confidences[in_bin].mean()),
                         "acc": float(correct[in_bin].mean()), "count": cnt})
    return rows


def top_label_ece(confidences, correct, n_bins: int = 15) -> float:
    """Top-label expected calibration error (support-weighted |confidence - accuracy|)."""
    n = len(confidences)
    if n == 0:
        return float("nan")
    return float(sum(r["count"] / n * abs(r["conf"] - r["acc"])
                     for r in reliability_bins(confidences, correct, n_bins)))


def coverage_accuracy_table(confidences, correct,
                            thresholds=(0.0, 0.5, 0.7, 0.8, 0.9, 0.95)) -> list:
    """For each t: coverage = frac(max-softmax >= t); accuracy = accuracy on that slice."""
    confidences = np.asarray(confidences)
    correct = np.asarray(correct, dtype=np.float64)
    n = len(confidences)
    rows = []
    for t in thresholds:
        sel = confidences >= t
        cov = float(sel.mean()) if n else 0.0
        acc = float(correct[sel].mean()) if sel.any() else float("nan")
        rows.append({"threshold": float(t), "coverage": cov, "accuracy": acc, "n": int(sel.sum())})
    return rows
