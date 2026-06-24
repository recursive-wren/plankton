from itertools import pairwise

import numpy as np

from metrics import by_support_accuracy, coverage_accuracy_table, top_label_ece


def test_ece_calibrated_is_near_zero():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0, 1, size=20000)
    correct = (rng.uniform(0, 1, size=20000) < conf).astype(int)
    assert top_label_ece(conf, correct) < 0.02


def test_ece_overconfident_is_large():
    rng = np.random.default_rng(0)
    conf = np.full(10000, 0.95)
    correct = (rng.uniform(0, 1, 10000) < 0.5).astype(int)
    assert top_label_ece(conf, correct) > 0.4


def test_coverage_non_increasing_in_threshold():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0, 1, size=20000)
    correct = (rng.uniform(0, 1, size=20000) < conf).astype(int)
    cov = [r["coverage"] for r in coverage_accuracy_table(conf, correct)]
    assert all(a >= b for a, b in pairwise(cov))


def test_by_support_buckets_split_on_train_count():
    yt = np.array([0, 0, 1, 1, 2, 2])
    yp = np.array([0, 1, 1, 0, 2, 0])
    out = by_support_accuracy(yt, yp, np.array([150, 50, 5]))  # many / medium / few
    assert out["many"]["accuracy"] == 0.5
    assert out["medium"]["accuracy"] == 0.5
    assert out["few"]["accuracy"] == 0.5
