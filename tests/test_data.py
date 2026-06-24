import numpy as np
import pytest

from data import (
    ListDataset,
    effective_number_weights,
    load_split,
    stratified_split_indices,
    support_buckets,
)


def test_split_partitions_indices():
    # Every index lands in exactly one split (disjoint + complete) - split-disjointness
    # (file-level; this dataset has no group/instrument metadata to do cluster-level control).
    rng = np.random.default_rng(0)
    targets = rng.integers(0, 5, size=200)
    tr, va, te = stratified_split_indices(targets, seed=42)
    assert sorted(tr + va + te) == list(range(len(targets)))
    assert set(tr).isdisjoint(va)
    assert set(tr).isdisjoint(te)
    assert set(va).isdisjoint(te)


def test_split_is_seed_deterministic():
    targets = np.array([0, 1, 2] * 40)
    assert stratified_split_indices(targets, seed=42) == stratified_split_indices(targets, seed=42)


def test_split_is_stratified_per_class():
    targets = np.array([0] * 100 + [1] * 100)
    tr, va, te = stratified_split_indices(targets, seed=42, fracs=(0.70, 0.15, 0.15))
    c0_train = sum(i < 100 for i in tr)  # class 0 occupies indices 0..99
    assert 65 <= c0_train <= 75          # ~70 per class, allowing rounding


def test_effective_number_weights_average_to_one():
    w = effective_number_weights(np.array([1000, 100, 10]), beta=0.9999)
    assert abs(float(w.mean()) - 1.0) < 1e-5


def test_effective_number_weights_zero_count_guard():
    counts = np.array([100, 0, 10])
    w = effective_number_weights(counts)
    assert w[1] == 0.0                                   # absent class -> weight 0
    present = counts > 0
    assert abs(float(w[present].mean()) - 1.0) < 1e-5    # mean still 1 over present classes


def test_support_buckets_boundaries():
    # many >=100, medium 20..99, few <20
    b = support_buckets(np.array([100, 99, 20, 19, 1]))
    assert b["many"].tolist() == [0]
    assert b["medium"].tolist() == [1, 2]
    assert b["few"].tolist() == [3, 4]


def test_load_split_missing_dir_raises_clearly():
    with pytest.raises(FileNotFoundError):
        load_split("/nonexistent/data/dir")


def test_listdataset_skips_unreadable_image(tmp_path, caplog):
    from PIL import Image

    good = tmp_path / "good.png"
    Image.new("L", (8, 8)).save(good)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"definitely not an image")

    ds = ListDataset([(str(bad), 0), (str(good), 1)])  # index 0 is unreadable
    with caplog.at_level("WARNING"):
        img, label = ds[0]
    assert img.size == (8, 8)   # fell back to the readable sample
    assert label == 1
    assert any("unreadable image" in r.message for r in caplog.records)


def test_id_block_split_is_deterministic_and_id_ordered():
    from data import id_block_split_indices
    samples = [(f"a/c/{i}.jpg", 0) for i in [50, 10, 30, 20, 40, 5, 35, 15, 25, 45]]
    tr, va, te = id_block_split_indices(samples, fracs=(0.6, 0.2, 0.2))
    assert sorted(tr + va + te) == list(range(10))                               # complete partition
    assert id_block_split_indices(samples, fracs=(0.6, 0.2, 0.2)) == (tr, va, te)  # deterministic
    rid = {i: int(p.split("/")[-1][:-4]) for i, (p, _) in enumerate(samples)}
    assert max(rid[i] for i in tr) < min(rid[i] for i in te)   # contiguous: train ids below test ids
