"""Post-hoc temperature scaling (Guo et al. 2017).

Fit one scalar T > 0 on validation logits (minimizing NLL), then divide test logits by T
before softmax. Dividing every logit by the same positive constant leaves the argmax
unchanged, so accuracy / macro-F1 are untouched; only the confidence (and thus ECE)
changes. T is found by a deterministic line search (the objective is 1-D and smooth).

Tested in tests/test_calibration.py.
"""
from __future__ import annotations

import numpy as np


def apply_temperature(logits, temperature: float = 1.0) -> np.ndarray:
    """Softmax probabilities after dividing logits by temperature (numerically stable)."""
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _nll(logits, labels, temperature) -> float:
    p = apply_temperature(logits, temperature)
    rows = np.arange(len(labels))
    return float(-np.log(np.clip(p[rows, labels], 1e-12, 1.0)).mean())


def fit_temperature(val_logits, val_labels) -> float:
    """Fit T > 0 minimizing validation NLL via a coarse-then-fine line search."""
    logits = np.asarray(val_logits, dtype=np.float64)
    labels = np.asarray(val_labels)
    coarse = min(np.linspace(0.5, 5.0, 46), key=lambda t: _nll(logits, labels, t))  # step 0.1
    lo, hi = max(0.05, coarse - 0.1), coarse + 0.1
    fine = min(np.linspace(lo, hi, 41), key=lambda t: _nll(logits, labels, t))       # step ~0.005
    return float(fine)
