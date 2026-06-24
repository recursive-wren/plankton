import numpy as np

from stats import _percentile_bounds, bootstrap_metric_ci, mcnemar_exact, paired_diff_ci


def _acc(yt, yp):
    return float((yt == yp).mean())


def _eighty_percent():
    rng = np.random.default_rng(0)
    yt = rng.integers(0, 5, 500)
    yp = yt.copy()
    yp[rng.choice(500, 100, replace=False)] ^= 1  # flip exactly 100 -> accuracy 0.80
    return yt, yp


def test_percentile_bounds_on_known_distribution():
    assert _percentile_bounds(list(range(100)), 0.05) == (2, 96)


def test_bootstrap_ci_brackets_point():
    yt, yp = _eighty_percent()
    ci = bootstrap_metric_ci(yt, yp, _acc, seed=1)
    assert abs(ci.point - 0.80) < 1e-9
    assert ci.low <= ci.point <= ci.high


def test_bootstrap_ci_seed_reproducible():
    yt, yp = _eighty_percent()
    assert bootstrap_metric_ci(yt, yp, _acc, seed=1) == bootstrap_metric_ci(yt, yp, _acc, seed=1)


def test_paired_diff_against_self_is_zero():
    yt, yp = _eighty_percent()
    d = paired_diff_ci(yt, yp, yp, _acc, seed=1)
    assert d.point == 0.0
    assert d.low <= 0.0 <= d.high


def test_mcnemar_counts_discordant_pairs():
    yt = np.zeros(100, int)
    pred_a = np.zeros(100, int)       # all correct
    pred_b = np.zeros(100, int)
    pred_b[:10] = 1                   # 10 wrong, disagreeing only one way
    m = mcnemar_exact(yt, pred_a, pred_b)
    assert m["b"] == 10 and m["c"] == 0 and m["p_value"] < 0.01
