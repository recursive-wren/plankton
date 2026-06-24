"""Figures for the extended analysis: reliability diagrams, confusion heatmaps, Grad-CAM panels.

Headless Agg backend, dpi 120, green accent, tight layout; matplotlib is imported lazily so
importing this module stays cheap.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _pyplot() -> Any:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(plt: Any, fig: Any, path: str | Path) -> Path:
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, metadata={"Software": None})
    plt.close(fig)
    return out


def plot_reliability(curves, path, title: str = "") -> Path:
    """Reliability diagram. `curves` = list of (label, bins) where bins is a list of
    {conf, acc, count} dicts (from metrics.reliability_bins). Plots mean confidence vs
    accuracy per bin against the perfect-calibration diagonal."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="#999999", label="perfect")
    for label, bins in curves:
        conf = [b["conf"] for b in bins]
        acc = [b["acc"] for b in bins]
        ax.plot(conf, acc, "o-", ms=4, label=label)
    ax.set_xlabel("mean confidence")
    ax.set_ylabel("accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend(fontsize=8)
    return _save(plt, fig, path)


def plot_confusion_matrix(true, predicted, labels, path, title: str) -> Path:
    """Row-normalized confusion heatmap (cell = P(predicted | true))."""
    plt = _pyplot()
    index = {label: i for i, label in enumerate(labels)}
    n = len(labels)
    matrix = np.zeros((n, n))
    for t, p in zip(true, predicted, strict=True):
        matrix[index[t], index[p]] += 1
    row_sums = matrix.sum(axis=1, keepdims=True)
    normed = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0)
    fig, ax = plt.subplots(figsize=(max(6.0, 0.09 * n), max(6.0, 0.09 * n)))
    im = ax.imshow(normed, cmap="magma", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="P(predicted | true)")
    return _save(plt, fig, path)


def plot_gradcam_panel(rows, path, title: str = "") -> Path:
    """Grid of Grad-CAM overlays. `rows` = list of dicts with keys:
    image[H,W,3] in [0,1], and one cam[H,W] per column under `cams` (dict col->cam),
    plus a `caption`. First column shows the raw image."""
    plt = _pyplot()
    col_labels = ["input"] + list(rows[0]["cams"].keys())
    nrow, ncol = len(rows), len(col_labels)
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.4 * ncol, 2.6 * nrow), squeeze=False)
    for r, row in enumerate(rows):
        axes[r][0].imshow(row["image"])
        axes[r][0].set_ylabel(row.get("caption", ""), fontsize=7, rotation=0, ha="right", va="center")
        for c, col in enumerate(col_labels[1:], start=1):
            axes[r][c].imshow(row["image"])
            axes[r][c].imshow(row["cams"][col], cmap="jet", alpha=0.45)
        for c in range(ncol):
            axes[r][c].set_xticks([])
            axes[r][c].set_yticks([])
            if r == 0:
                axes[r][c].set_title(col_labels[c], fontsize=9)
    fig.suptitle(title)
    return _save(plt, fig, path)
