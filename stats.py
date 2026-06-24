"""Bootstrap confidence intervals + McNemar for the ablation metrics.

The percentile bootstrap resamples individual TEST IMAGES i.i.d. (singleton clusters): this
dataset ships pre-cropped with no instrument/deployment grouping metadata, so there is no cluster
structure to respect (a named limitation; a site- or recording-grouped bootstrap would be needed
if there were). Paired differences resample once per replicate and apply the SAME indices to both
regimes, so the interval is on the true paired difference.

Tested in tests/test_stats.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Interval:
    point: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.point:.3f} [{self.low:.3f}, {self.high:.3f}]"


def _percentile_bounds(estimates, alpha: float):
    """Two-sided (low, high) percentile bounds at level `alpha` (pure, unit-testable)."""
    ordered = sorted(estimates)
    n = len(ordered)
    return ordered[int(alpha / 2 * n)], ordered[int((1 - alpha / 2) * n) - 1]


def bootstrap_metric_ci(y_true, y_pred, metric, n_boot: int = 2000,
                        alpha: float = 0.05, seed: int = 0) -> Interval:
    """Percentile CI for `metric(y_true, y_pred)` resampling test images i.i.d."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    point = metric(y_true, y_pred)
    rng = np.random.default_rng(seed)
    est = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = metric(y_true[idx], y_pred[idx])
        if not np.isnan(v):
            est.append(v)
    low, high = _percentile_bounds(est, alpha)
    return Interval(float(point), float(low), float(high))


def paired_diff_ci(y_true, pred_a, pred_b, metric, n_boot: int = 2000,
                   alpha: float = 0.05, seed: int = 0) -> Interval:
    """CI on metric(b) - metric(a). Same resample indices applied to both per replicate."""
    y_true = np.asarray(y_true)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)
    n = len(y_true)
    point = metric(y_true, pred_b) - metric(y_true, pred_a)
    rng = np.random.default_rng(seed)
    est = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d = metric(y_true[idx], pred_b[idx]) - metric(y_true[idx], pred_a[idx])
        if not np.isnan(d):
            est.append(d)
    low, high = _percentile_bounds(est, alpha)
    return Interval(float(point), float(low), float(high))


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    """Exact two-sided McNemar on paired correctness (secondary accuracy check).

    b = a-correct & b-wrong, c = a-wrong & b-correct; p from an exact binomial on the
    discordant pairs against 0.5. No statsmodels dependency.
    """
    from scipy.stats import binomtest

    y_true = np.asarray(y_true)
    a_correct = np.asarray(pred_a) == y_true
    b_correct = np.asarray(pred_b) == y_true
    b = int(np.sum(a_correct & ~b_correct))
    c = int(np.sum(~a_correct & b_correct))
    n = b + c
    p = float(binomtest(min(b, c), n, 0.5).pvalue) if n > 0 else 1.0
    return {"b": b, "c": c, "p_value": p}
