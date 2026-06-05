"""
train.py  —  Bilevel Optimization Training Loop

DARTS uses a bilevel optimization:
    - Inner loop: update model weights w on TRAIN data
    - Outer loop: update architecture params α on VAL data

Why bilevel?
  If we updated α on the same data as w, the supernet would just
  memorise training data rather than learning transferable architecture.
  Using validation data for α ensures the found architecture generalises.

HW-NAS modification:
  The α update step adds a hardware penalty to the val loss:
      L_arch = CE(val) + λ · HW_penalty(model, tier)

  This biases α toward ops that fit the hardware budget.

Optimizers:
  - Adam for model weights w  (standard)
  - Adam for architecture α   (lower lr — architecture should change slowly)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from src.hw_cost import hw_penalty, HW_BUDGETS


def train_supernet(
    model       : nn.Module,
    train_loader: DataLoader,
    val_loader  : DataLoader,
    tier        : str,
    n_epochs    : int = 30,
    lr_w        : float = 1e-3,
    lr_alpha    : float = 3e-4,
    in_features : int = 115,
    device      : str = "cpu",
    verbose     : bool = True,
) -> dict:
    """
    Bilevel training of the supernet.

    Returns history dict with per-epoch losses and α evolution.
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    # Separate optimizers for weights and architecture params
    arch_params  = model.architecture_params()
    model_params = model.model_params()

    opt_w     = torch.optim.Adam(model_params, lr=lr_w,    weight_decay=1e-4)
    opt_alpha = torch.optim.Adam(arch_params,  lr=lr_alpha, weight_decay=1e-3)

    budget    = HW_BUDGETS[tier]
    lambda_hw = budget["lambda_hw"]

    history = {
        "train_loss" : [],
        "val_loss"   : [],
        "val_acc"    : [],
        "hw_penalty" : [],
        "arch_per_epoch": [],   # dominant op per cell at each epoch
    }

    val_iter = iter(val_loader)

    for epoch in range(1, n_epochs + 1):
        model.train()
        train_losses = []

        for X_train, y_train in train_loader:
            X_train, y_train = X_train.to(device), y_train.to(device)

            # ── Step 1: Update model weights w (on train batch) ──────────
            opt_w.zero_grad()
            logits = model(X_train)
            loss_w = criterion(logits, y_train)
            loss_w.backward()
            opt_w.step()
            train_losses.append(loss_w.item())

            # ── Step 2: Update architecture α (on val batch) ─────────────
            try:
                X_val, y_val = next(val_iter)
            except StopIteration:
                val_iter = iter(val_loader)
                X_val, y_val = next(val_iter)

            X_val, y_val = X_val.to(device), y_val.to(device)

            opt_alpha.zero_grad()
            logits_val = model(X_val)
            loss_ce    = criterion(logits_val, y_val)

            # HW penalty — makes this hardware-aware
            hw_pen  = hw_penalty(model, in_features, tier).to(device)
            loss_arch = loss_ce + hw_pen

            loss_arch.backward()
            opt_alpha.step()

        # ── Epoch validation ─────────────────────────────────────────────
        model.eval()
        val_losses, correct, total = [], 0, 0
        with torch.no_grad():
            for X_v, y_v in val_loader:
                X_v, y_v = X_v.to(device), y_v.to(device)
                out = model(X_v)
                val_losses.append(criterion(out, y_v).item())
                preds    = out.argmax(dim=1)
                correct += (preds == y_v).sum().item()
                total   += len(y_v)

        train_loss = sum(train_losses) / len(train_losses)
        val_loss   = sum(val_losses)   / len(val_losses)
        val_acc    = correct / total
        hw_pen_val = hw_penalty(model, in_features, tier).item()

        # Capture dominant ops this epoch
        arch_summary = model.get_arch_summary()
        dominant_ops = [s["dominant"] for s in arch_summary]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["hw_penalty"].append(hw_pen_val)
        history["arch_per_epoch"].append(dominant_ops)

        if verbose and (epoch % 5 == 0 or epoch == 1):
            ops_str = " | ".join(dominant_ops)
            print(
                f"  Epoch {epoch:3d}/{n_epochs}  "
                f"train={train_loss:.4f}  val={val_loss:.4f}  "
                f"acc={val_acc:.3f}  hw_pen={hw_pen_val:.5f}  "
                f"arch=[{ops_str}]"
            )

    return history


def evaluate(model: nn.Module, loader: DataLoader, device: str = "cpu") -> dict:
    """Full evaluation: accuracy, precision, recall, F1."""
    model.eval().to(device)
    criterion = nn.CrossEntropyLoss()

    all_preds, all_labels, losses = [], [], []

    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            out   = model(X)
            losses.append(nn.CrossEntropyLoss()(out, y).item())
            preds = out.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(y.cpu().tolist())

    preds  = torch.tensor(all_preds)
    labels = torch.tensor(all_labels)

    tp = ((preds == 1) & (labels == 1)).sum().item()
    fp = ((preds == 1) & (labels == 0)).sum().item()
    fn = ((preds == 0) & (labels == 1)).sum().item()
    tn = ((preds == 0) & (labels == 0)).sum().item()

    acc  = (tp + tn) / len(labels)
    prec = tp / (tp + fp + 1e-8)
    rec  = tp / (tp + fn + 1e-8)
    f1   = 2 * prec * rec / (prec + rec + 1e-8)

    return {
        "loss"     : sum(losses) / len(losses),
        "accuracy" : round(acc,  4),
        "precision": round(prec, 4),
        "recall"   : round(rec,  4),
        "f1"       : round(f1,   4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }
