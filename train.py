"""Training loop for the Plankton fine-tuning ablation.

Six regimes (only the training regime varies; everything else is identical):
  frozen                   -> freeze backbone (incl. BN running stats); train linear head only
  finetune                 -> unfreeze all; plain cross-entropy (fixed LR)
  finetune_balanced        -> unfreeze all; class-balanced CE (effective number, Cui et al. 2019)
  finetune_logit_adjusted  -> unfreeze all; logit-adjusted CE (Menon et al. 2021)
  finetune_tuned           -> unfreeze all; plain CE, LR+weight-decay selected on val
  crt                      -> decoupling (Kang et al. 2020): freeze tuned backbone, retrain head

Selects the best checkpoint by val macro-F1; logs per-epoch CSV. AMP is on for memory
headroom (GTX 1080 / Pascal: AMP mainly helps memory, not much speed). The installed
torch is 2.7.1, so we use the modern `torch.amp` API (not the deprecated `torch.cuda.amp`).
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import random
import time

import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.amp import GradScaler, autocast
from tqdm import tqdm

import data as datamod
from logconf import setup_logging

REGIMES = ("frozen", "finetune", "finetune_balanced", "finetune_logit_adjusted",
           "finetune_tuned", "crt", "finetune_balanced_tuned", "finetune_logit_adjusted_tuned")
DEFAULT_LR = {"frozen": 1e-3, "finetune": 1e-4, "finetune_balanced": 1e-4,
              "finetune_logit_adjusted": 1e-4, "finetune_tuned": 3e-4, "crt": 1e-3,
              "finetune_balanced_tuned": 1e-4, "finetune_logit_adjusted_tuned": 1e-4}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(backbone: str, num_classes: int, regime: str, device, init_from=None):
    model = timm.create_model(backbone, pretrained=True, num_classes=num_classes)
    if init_from:  # cRT / LP-FT style: start from a fine-tuned checkpoint's weights
        ckpt = torch.load(init_from, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        logging.info(f"initialized weights from {init_from}")
    if regime == "crt":  # decoupling: fresh classifier head on the (to-be-frozen) features
        model.reset_classifier(num_classes)
    if regime in ("frozen", "crt"):  # train the linear head only; backbone frozen
        for p in model.parameters():
            p.requires_grad = False
        for p in model.get_classifier().parameters():
            p.requires_grad = True
    return model.to(device)


def set_train_mode(model, regime: str):
    """frozen/crt: keep backbone in eval() so BN running stats stay frozen; only the head trains."""
    if regime in ("frozen", "crt"):
        model.eval()
        model.get_classifier().train()
    else:
        model.train()


class LogitAdjustedLoss(nn.Module):
    """Logit-adjusted cross-entropy (Menon et al. 2021): CE on logits + tau * log(prior).

    A DIFFERENT long-tail mechanism than class-balanced re-weighting; it shifts the
    decision boundaries toward rare classes by a fixed per-class margin. At eval time the
    logits are used unadjusted. tau=0 reduces exactly to plain cross-entropy.
    """

    def __init__(self, train_class_counts, tau: float = 1.0):
        super().__init__()
        counts = np.asarray(train_class_counts, dtype=np.float64)
        prior = counts / counts.sum()
        adj = tau * np.log(np.clip(prior, 1e-12, None))
        self.register_buffer("adjustment", torch.tensor(adj, dtype=torch.float32))

    def forward(self, logits, target):
        return nn.functional.cross_entropy(logits + self.adjustment, target)


def make_criterion(regime: str, train_class_counts, beta: float, device, tau: float = 1.0):
    if regime in ("finetune_balanced", "finetune_balanced_tuned"):
        w = datamod.effective_number_weights(train_class_counts, beta=beta)
        return nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))
    if regime in ("finetune_logit_adjusted", "finetune_logit_adjusted_tuned"):
        return LogitAdjustedLoss(train_class_counts, tau=tau).to(device)
    return nn.CrossEntropyLoss()


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, regime, use_amp,
                    epoch=None, epochs=None):
    set_train_mode(model, regime)
    loss_sum, n = 0.0, 0
    desc = "train" if epoch is None else f"epoch {epoch}/{epochs} train"
    pbar = tqdm(loader, desc=desc, leave=False)
    for x, y in pbar:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss.item() * x.size(0)
        n += x.size(0)
        pbar.set_postfix(loss=f"{loss_sum / n:.4f}")
    return loss_sum / max(n, 1)


@torch.no_grad()
def evaluate_split(model, loader, criterion, device, num_classes, use_amp, desc="val"):
    model.eval()
    preds, trues = [], []
    loss_sum, n = 0.0, 0
    for x, y in tqdm(loader, desc=desc, leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        loss_sum += loss.item() * x.size(0)
        n += x.size(0)
        preds.append(logits.argmax(1).cpu().numpy())
        trues.append(y.cpu().numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(trues)
    labels = list(range(num_classes))
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return loss_sum / max(n, 1), acc, macro_f1


def main():
    setup_logging()
    ap = argparse.ArgumentParser(description="Train one regime of the plankton ablation")
    ap.add_argument("--regime", required=True, choices=REGIMES)
    ap.add_argument("--data-dir", default=datamod.DEFAULT_DATA_DIR)
    ap.add_argument("--output-dir", default="outputs")
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None, help="default: frozen 1e-3, else 1e-4")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--img-size", type=int, default=datamod.DEFAULT_IMG_SIZE)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=datamod.SEED)
    ap.add_argument("--beta", type=float, default=0.9999, help="class-balanced loss beta")
    ap.add_argument("--tau", type=float, default=1.0, help="logit-adjusted loss strength")
    ap.add_argument("--seed-subdir", action="store_true",
                    help="write to outputs/<regime>/seed<seed>/ (multi-seed; keeps the seed-42 run)")
    ap.add_argument("--init-from", default=None,
                    help="load a checkpoint's weights before training (cRT: a fine-tuned backbone)")
    ap.add_argument("--smoke", action="store_true", help="1 epoch on a small subset to prove wiring")
    ap.add_argument("--smoke-train-n", type=int, default=512)
    ap.add_argument("--smoke-eval-n", type=int, default=256)
    ap.add_argument("--split-mode", default="random", choices=["random", "id_block"],
                    help="random stratified split, or within-class contiguous-ID blocks (leakage check)")
    args = ap.parse_args()

    if args.smoke:
        args.epochs = 1
        args.num_workers = min(args.num_workers, 2)

    lr = args.lr if args.lr is not None else DEFAULT_LR[args.regime]
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        cap = torch.cuda.get_device_capability(0)
        logging.info(f"device: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}) | "
              f"torch {torch.__version__} cuda {torch.version.cuda}")
    else:
        logging.warning("CUDA not available; running on CPU.")
    use_amp = device.type == "cuda"

    run_dir = os.path.join(args.output_dir, args.regime)
    if args.seed_subdir:
        run_dir = os.path.join(run_dir, f"seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    manifest_path = os.path.join(args.output_dir, "split_manifest.csv")

    bundle = datamod.build_dataloaders(
        data_dir=args.data_dir, batch_size=args.batch_size, img_size=args.img_size,
        seed=args.seed, num_workers=args.num_workers, smoke=args.smoke,
        smoke_train_n=args.smoke_train_n, smoke_eval_n=args.smoke_eval_n,
        manifest_path=manifest_path, balanced_sampler=(args.regime == "crt"),
        split_mode=args.split_mode,
    )
    num_classes = bundle["num_classes"]
    logging.info(f"regime={args.regime} | classes={num_classes} | "
          f"train={len(bundle['train_loader'].dataset)} val={len(bundle['val_loader'].dataset)} | "
          f"lr={lr} bs={args.batch_size} epochs={args.epochs} smoke={args.smoke}")

    model = build_model(args.backbone, num_classes, args.regime, device, init_from=args.init_from)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    logging.info(f"trainable params: {n_trainable:,} / {n_total:,}")

    criterion = make_criterion(args.regime, bundle["train_class_counts"], args.beta, device, args.tau)
    eval_criterion = nn.CrossEntropyLoss()  # unweighted, so val_loss is comparable across regimes
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler(device=device.type, enabled=use_amp)

    log_path = os.path.join(run_dir, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "val_acc", "val_macro_f1"])

    ckpt_path = os.path.join(run_dir, "best.pth")
    best_f1, best_epoch, no_improve = -1.0, -1, 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, bundle["train_loader"], criterion,
                                      optimizer, scaler, device, args.regime, use_amp,
                                      epoch=epoch, epochs=args.epochs)
        val_loss, val_acc, val_f1 = evaluate_split(model, bundle["val_loader"], eval_criterion,
                                                   device, num_classes, use_amp,
                                                   desc=f"epoch {epoch}/{args.epochs} val")
        scheduler.step()
        logging.info(f"epoch {epoch:2d}/{args.epochs} | train_loss {train_loss:.4f} | "
              f"val_loss {val_loss:.4f} | val_acc {val_acc:.4f} | val_macroF1 {val_f1:.4f} | "
              f"{time.time() - t0:.1f}s")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{train_loss:.6f}", f"{val_loss:.6f}",
                                    f"{val_acc:.6f}", f"{val_f1:.6f}"])

        if val_f1 > best_f1:
            best_f1, best_epoch, no_improve = val_f1, epoch, 0
            torch.save({
                "state_dict": model.state_dict(),
                "regime": args.regime,
                "backbone": args.backbone,
                "num_classes": num_classes,
                "classes": bundle["classes"],
                "class_to_idx": bundle["class_to_idx"],
                "train_class_counts": np.asarray(bundle["train_class_counts"]).tolist(),
                "img_size": args.img_size,
                "best_val_macro_f1": best_f1,
                "epoch": best_epoch,
                "seed": args.seed,
            }, ckpt_path)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                logging.info(f"early stop at epoch {epoch} "
                      f"(no val macro-F1 improvement for {args.patience} epochs)")
                break

    logging.info(f"best val macro-F1 {best_f1:.4f} @ epoch {best_epoch} -> {ckpt_path}")
    if args.smoke:
        logging.info("SMOKE OK")


if __name__ == "__main__":
    main()
