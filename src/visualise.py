"""
visualise.py  —  Training & Architecture Visualisations

Generates 4 plots saved to results/:
  1. training_curves.png  — train/val loss + val accuracy over epochs
  2. hw_penalty.png       — hardware penalty evolution (drops as α adapts)
  3. arch_evolution.png   — heatmap of α weights per cell over time
  4. budget_comparison.png — bar chart: derived model vs tier budget
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import torch.nn.functional as F

from src.supernet import HWNASSuperNet, OP_NAMES

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor" : "#0d1117",
    "axes.facecolor"   : "#161b22",
    "axes.edgecolor"   : "#30363d",
    "axes.labelcolor"  : "#c9d1d9",
    "xtick.color"      : "#8b949e",
    "ytick.color"      : "#8b949e",
    "text.color"       : "#c9d1d9",
    "grid.color"       : "#21262d",
    "grid.linewidth"   : 0.8,
    "font.family"      : "monospace",
    "axes.titlesize"   : 11,
    "axes.labelsize"   : 9,
})

ACCENT   = "#58a6ff"
GREEN    = "#3fb950"
ORANGE   = "#d29922"
RED      = "#f85149"
PURPLE   = "#bc8cff"


def plot_training_curves(history: dict, tier: str):
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Supernet Training — {tier.upper()}", color="#e6edf3", fontsize=13)

    # Loss
    ax1.plot(epochs, history["train_loss"], color=ACCENT,  label="Train Loss", linewidth=1.8)
    ax1.plot(epochs, history["val_loss"],   color=ORANGE,  label="Val Loss",   linewidth=1.8, linestyle="--")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title("Loss Curves")
    ax1.legend(framealpha=0.3)
    ax1.grid(True)

    # Accuracy
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], color=GREEN, linewidth=1.8)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Val Accuracy (%)")
    ax2.set_title("Validation Accuracy")
    ax2.axhline(y=90, color=RED, linestyle=":", linewidth=1, label="90% line")
    ax2.legend(framealpha=0.3)
    ax2.grid(True)

    plt.tight_layout()
    path = f"{RESULTS_DIR}/training_curves_{tier}.png"
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_hw_penalty(history: dict, tier: str):
    epochs = range(1, len(history["hw_penalty"]) + 1)
    penalties = history["hw_penalty"]

    fig, ax = plt.subplots(figsize=(8, 4))
    fig.suptitle(f"Hardware Penalty Evolution — {tier.upper()}", color="#e6edf3", fontsize=13)

    ax.fill_between(epochs, penalties, alpha=0.25, color=RED)
    ax.plot(epochs, penalties, color=RED, linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("λ · HW_penalty (dimensionless)")
    ax.set_title("Penalty decreases as α learns hardware-efficient ops")
    ax.grid(True)

    plt.tight_layout()
    path = f"{RESULTS_DIR}/hw_penalty_{tier}.png"
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_arch_evolution(supernet: HWNASSuperNet, history: dict, tier: str):
    """
    Heatmap: rows = cells, cols = epochs sampled, colour = softmax(α) of dominant op.
    Shows how α converges to a stable architecture choice over training.
    """
    n_cells  = supernet.n_cells
    n_epochs = len(history["arch_per_epoch"])

    # Build matrix: for each epoch, for each cell, what was the max softmax weight?
    # We reuse the logged dominant ops — approximate but sufficient for viz
    op_to_idx = {name: i for i, name in enumerate(OP_NAMES)}

    # Sample every 5 epochs to avoid clutter
    sampled_epochs = list(range(0, n_epochs, max(1, n_epochs // 10)))
    matrix = np.zeros((n_cells, len(sampled_epochs)), dtype=int)

    for col, ep_idx in enumerate(sampled_epochs):
        ops = history["arch_per_epoch"][ep_idx]
        for row, op_name in enumerate(ops):
            matrix[row, col] = op_to_idx.get(op_name, 0)

    fig, ax = plt.subplots(figsize=(10, 4))
    fig.suptitle(f"Architecture Evolution — {tier.upper()}", color="#e6edf3", fontsize=13)

    cmap = sns.color_palette("husl", len(OP_NAMES))
    img  = ax.imshow(matrix, aspect="auto", cmap="plasma", vmin=0, vmax=len(OP_NAMES)-1)

    ax.set_yticks(range(n_cells))
    ax.set_yticklabels([f"Cell {i}" for i in range(n_cells)])
    ax.set_xticks(range(len(sampled_epochs)))
    ax.set_xticklabels([f"E{sampled_epochs[i]+1}" for i in range(len(sampled_epochs))], fontsize=7)
    ax.set_xlabel("Training Epoch (sampled)")
    ax.set_ylabel("Cell")
    ax.set_title("Dominant operation per cell (0=skip … 4=lin-256)")

    # Legend
    patches = [mpatches.Patch(color=plt.cm.plasma(i / (len(OP_NAMES)-1)), label=name)
               for i, name in enumerate(OP_NAMES)]
    ax.legend(handles=patches, loc="upper left", bbox_to_anchor=(1, 1),
              framealpha=0.3, fontsize=8)

    plt.tight_layout()
    path = f"{RESULTS_DIR}/arch_evolution_{tier}.png"
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_budget_comparison(reports: list):
    """
    Bar chart comparing derived model size vs tier budget for all tiers run.
    reports: list of dicts from hw_cost.budget_report()
    """
    n = len(reports)
    tiers     = [r["tier"] for r in reports]
    param_pct = [min(r["params"] / r["budget_params"] * 100, 150) for r in reports]
    flop_pct  = [min(r["flops"]  / r["budget_flops"]  * 100, 150) for r in reports]

    x = np.arange(n)
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle("Derived Model vs Hardware Budget", color="#e6edf3", fontsize=13)

    bars1 = ax.bar(x - width/2, param_pct, width, label="Params used (%)",  color=ACCENT,  alpha=0.85)
    bars2 = ax.bar(x + width/2, flop_pct,  width, label="FLOPs used (%)",   color=PURPLE, alpha=0.85)

    ax.axhline(y=100, color=RED, linestyle="--", linewidth=1.5, label="Budget limit (100%)")

    # Annotate bars
    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 1, f"{h:.0f}%",
                ha="center", va="bottom", fontsize=8, color=ACCENT)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 1, f"{h:.0f}%",
                ha="center", va="bottom", fontsize=8, color=PURPLE)

    ax.set_xticks(x)
    ax.set_xticklabels([t.upper() for t in tiers])
    ax.set_ylabel("% of tier budget used")
    ax.set_ylim(0, 160)
    ax.set_title("Green = fits budget  |  Red = over budget")
    ax.legend(framealpha=0.3)
    ax.grid(True, axis="y")

    plt.tight_layout()
    path = f"{RESULTS_DIR}/budget_comparison.png"
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")
