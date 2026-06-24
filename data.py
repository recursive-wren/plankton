"""Data loading + deterministic stratified split for the Plankton ablation.

Expected layout:  data/train/<class_name>/<image>.jpg   (folder-per-class, 121 classes)

Provides:
  - deterministic, per-class stratified 70/15/15 split (seed 42) + a manifest CSV
  - train/val/test DataLoaders with domain-aware augmentation (full rotation/flips:
    plankton have no canonical orientation)
  - per-class train counts, support buckets, and effective-number class weights

Run `python data.py` for a sanity check (split sizes, long-tail head/tail, one batch).
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.datasets import ImageFolder

from logconf import setup_logging

# ImageNet normalization (the timm resnet18 backbone is ImageNet-pretrained).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEFAULT_DATA_DIR = "data/train"
DEFAULT_IMG_SIZE = 224
SEED = 42

# Support buckets by TRAIN count (ImageNet-LT convention): many >=100, medium 20..99, few <20.
MANY_MIN = 100
FEW_MAX = 20

# Tolerate up to this many consecutive unreadable images per access before giving up, so one
# corrupt/truncated file does not abort a multi-hour run (see ListDataset.__getitem__).
MAX_BAD_IMAGE_RETRIES = 10


def build_transforms(img_size: int = DEFAULT_IMG_SIZE, train: bool = False):
    """Train: domain-aware aug (no canonical orientation). Val/test: resize + center crop."""
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(180),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class ListDataset(Dataset):
    """Dataset over an explicit list of (path, label) tuples; grayscale -> 3-channel RGB."""

    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # Tolerate a few unreadable/corrupt images: log and advance to the next sample rather
        # than crashing a long run. Fail loudly only if many in a row cannot be read.
        n = len(self.samples)
        for offset in range(MAX_BAD_IMAGE_RETRIES):
            path, label = self.samples[(idx + offset) % n]
            try:
                img = Image.open(path).convert("RGB")
            except Exception as e:
                logging.warning("unreadable image %s: %s; using another sample", path, e)
                continue
            if self.transform is not None:
                img = self.transform(img)
            return img, label
        raise RuntimeError(
            f"{MAX_BAD_IMAGE_RETRIES} consecutive unreadable images starting at index {idx}"
        )


def stratified_split_indices(targets, seed: int = SEED, fracs=(0.70, 0.15, 0.15)):
    """Per-class stratified split. Deterministic given seed. Returns (train, val, test) idx lists."""
    assert abs(sum(fracs) - 1.0) < 1e-6, "fracs must sum to 1"
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    train_idx, val_idx, test_idx = [], [], []
    for c in np.unique(targets):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_train = min(int(round(fracs[0] * n)), n)
        n_val = min(int(round(fracs[1] * n)), n - n_train)
        train_idx.extend(idx[:n_train].tolist())
        val_idx.extend(idx[n_train:n_train + n_val].tolist())
        test_idx.extend(idx[n_train + n_val:].tolist())
    return sorted(train_idx), sorted(val_idx), sorted(test_idx)


def _image_id(path: str) -> int:
    m = re.search(r"(\d+)\.[^.]+$", path)
    return int(m.group(1)) if m else -1


def id_block_split_indices(samples, fracs=(0.70, 0.15, 0.15)):
    """Per-class split by CONTIGUOUS global-ID blocks (sequence-grouped, no shuffle).

    For each class, sort its samples by the global numeric ROI id and take the first `fracs[0]`
    as train, the next `fracs[1]` as val, the rest as test. Near-duplicate sequence-adjacent
    same-class ROIs (close ids) then land in the same split, so a macro-F1 drop vs the random
    split bounds train/test leakage from acquisition adjacency. Deterministic (no seed).
    """
    targets = np.asarray([lbl for _, lbl in samples])
    ids = np.asarray([_image_id(p) for p, _ in samples])
    train_idx, val_idx, test_idx = [], [], []
    for c in np.unique(targets):
        idx = np.where(targets == c)[0]
        idx = idx[np.argsort(ids[idx], kind="stable")]  # order by global id; never shuffled
        n = len(idx)
        n_train = min(int(round(fracs[0] * n)), n)
        n_val = min(int(round(fracs[1] * n)), n - n_train)
        train_idx.extend(idx[:n_train].tolist())
        val_idx.extend(idx[n_train:n_train + n_val].tolist())
        test_idx.extend(idx[n_train + n_val:].tolist())
    return sorted(train_idx), sorted(val_idx), sorted(test_idx)


@dataclass
class PlanktonData:
    classes: list
    class_to_idx: dict
    num_classes: int
    train_samples: list
    val_samples: list
    test_samples: list
    train_class_counts: np.ndarray


def _write_manifest(path, classes, splits):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "class_name", "class_idx", "split"])
        for split_name, samples in splits:
            for p, lbl in samples:
                w.writerow([p, classes[lbl], lbl, split_name])


def load_split(data_dir: str = DEFAULT_DATA_DIR, seed: int = SEED,
               manifest_path: Optional[str] = None, split_mode: str = "random") -> PlanktonData:
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Data directory '{data_dir}' not found. Expected '{data_dir}/<class>/*.jpg'. "
            "Get it with:  kaggle competitions download -c datasciencebowl  (then unzip into data/)."
        )
    base = ImageFolder(data_dir)  # enumerates the file list only; no images loaded, no transform
    samples = base.samples         # [(path, class_idx), ...]
    classes = base.classes
    targets = [lbl for _, lbl in samples]

    if split_mode == "id_block":
        tr, va, te = id_block_split_indices(samples)
    else:
        tr, va, te = stratified_split_indices(targets, seed=seed)
    train_samples = [samples[i] for i in tr]
    val_samples = [samples[i] for i in va]
    test_samples = [samples[i] for i in te]

    counts = np.zeros(len(classes), dtype=np.int64)
    for _, lbl in train_samples:
        counts[lbl] += 1

    if manifest_path:
        _write_manifest(manifest_path, classes,
                        [("train", train_samples), ("val", val_samples), ("test", test_samples)])

    return PlanktonData(classes, base.class_to_idx, len(classes),
                        train_samples, val_samples, test_samples, counts)


def _subsample(samples, n, seed):
    if n is None or n >= len(samples):
        return samples
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(samples), size=n, replace=False)
    return [samples[i] for i in pick]


def build_dataloaders(data_dir: str = DEFAULT_DATA_DIR, batch_size: int = 64,
                      img_size: int = DEFAULT_IMG_SIZE, seed: int = SEED, num_workers: int = 4,
                      smoke: bool = False, smoke_train_n: int = 512, smoke_eval_n: int = 256,
                      manifest_path: Optional[str] = None, balanced_sampler: bool = False,
                      split_mode: str = "random") -> dict:
    data = load_split(data_dir, seed=seed, manifest_path=manifest_path, split_mode=split_mode)
    train_samples, val_samples, test_samples = data.train_samples, data.val_samples, data.test_samples
    if smoke:
        train_samples = _subsample(train_samples, smoke_train_n, seed)
        val_samples = _subsample(val_samples, smoke_eval_n, seed)
        test_samples = _subsample(test_samples, smoke_eval_n, seed)

    train_ds = ListDataset(train_samples, build_transforms(img_size, train=True))
    val_ds = ListDataset(val_samples, build_transforms(img_size, train=False))
    test_ds = ListDataset(test_samples, build_transforms(img_size, train=False))

    g = torch.Generator()
    g.manual_seed(seed)
    common = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available())
    if balanced_sampler:  # class-balanced sampling (cRT): each class ~equally likely per batch
        labels = np.asarray([lbl for _, lbl in train_samples])
        class_count = np.bincount(labels, minlength=data.num_classes)
        weights = 1.0 / np.clip(class_count[labels], 1, None)
        sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                        num_samples=len(labels), replacement=True, generator=g)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                                  drop_last=False, **common)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  drop_last=False, generator=g, **common)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **common)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, **common)

    return {
        "train_loader": train_loader, "val_loader": val_loader, "test_loader": test_loader,
        "classes": data.classes, "class_to_idx": data.class_to_idx,
        "num_classes": data.num_classes, "train_class_counts": data.train_class_counts,
    }


def effective_number_weights(class_counts, beta: float = 0.9999) -> np.ndarray:
    """Class-balanced weights (Cui et al. 2019): w_c = (1-beta)/(1-beta^n_c), mean-1 normalized.

    Classes with n_c == 0 get weight 0 (cannot occur in the real splits; guards smoke subsets).
    """
    counts = np.asarray(class_counts, dtype=np.float64)
    present = counts > 0
    eff_num = np.where(present, 1.0 - np.power(beta, counts), 1.0)
    weights = np.where(present, (1.0 - beta) / eff_num, 0.0)
    if present.any():
        weights[present] *= present.sum() / weights[present].sum()  # normalize: mean over present == 1
    return weights.astype(np.float32)


def support_buckets(train_class_counts) -> dict:
    """Class-index arrays for the many/medium/few buckets (by train count)."""
    counts = np.asarray(train_class_counts)
    return {
        "many": np.where(counts >= MANY_MIN)[0],
        "medium": np.where((counts >= FEW_MAX) & (counts < MANY_MIN))[0],
        "few": np.where(counts < FEW_MAX)[0],
    }


def _sanity_check(args):
    logging.info(f"loading split from '{args.data_dir}' (seed {args.seed}, smoke={args.smoke}) ...")
    dl = build_dataloaders(args.data_dir, batch_size=args.batch_size, img_size=args.img_size,
                           seed=args.seed, num_workers=args.num_workers, smoke=args.smoke,
                           manifest_path=args.manifest)
    counts = dl["train_class_counts"]
    classes = dl["classes"]
    logging.info(f"classes: {dl['num_classes']}")
    logging.info(f"split sizes -> train {len(dl['train_loader'].dataset)}, "
          f"val {len(dl['val_loader'].dataset)}, test {len(dl['test_loader'].dataset)}")
    order = np.argsort(counts)[::-1]
    logging.info(f"train per-class count: min {int(counts.min())}, "
          f"median {int(np.median(counts))}, max {int(counts.max())}")
    logging.info("most common: %s", [(classes[i], int(counts[i])) for i in order[:3]])
    logging.info("rarest: %s", [(classes[i], int(counts[i])) for i in order[-3:]])
    b = support_buckets(counts)
    logging.info(f"support buckets: many(>={MANY_MIN}) {len(b['many'])}, "
          f"medium {len(b['medium'])}, few(<{FEW_MAX}) {len(b['few'])}")
    w = effective_number_weights(counts)
    pres = counts > 0
    logging.info(f"class-balanced weights: min {w[pres].min():.3f}, max {w.max():.3f}, "
          f"mean {w[pres].mean():.3f}")
    xb, yb = next(iter(dl["train_loader"]))
    logging.info(f"one train batch: x {tuple(xb.shape)} {xb.dtype} "
          f"range [{xb.min():.2f},{xb.max():.2f}] | y {tuple(yb.shape)} "
          f"labels [{int(yb.min())},{int(yb.max())}]")
    logging.info("OK")


if __name__ == "__main__":
    setup_logging()
    ap = argparse.ArgumentParser(description="Plankton data sanity check")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--manifest", default="outputs/split_manifest.csv")
    _sanity_check(ap.parse_args())
