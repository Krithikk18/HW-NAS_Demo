"""
supernet.py  —  DARTS-style Differentiable NAS Supernet

Implements Strategy C from your HW-NAS notes:
  "Differentiable / Gradient-Based NAS (DARTS, FBNet)"

Core idea:
  Instead of training thousands of candidate architectures separately
  (RL or EA), we build ONE supernet where every layer is a weighted
  mixture of candidate operations. The mixing weights (α, architecture
  parameters) are learned via gradient descent alongside model weights (w).

  Forward pass through a MixedOp:
      output = Σ softmax(α_i) * op_i(input)

  This makes architecture search continuous and differentiable.

Search Space (micro, cell-based):
  Each "cell" in the network picks from these operations:
    - Linear-32     (32 hidden units)
    - Linear-64     (64 hidden units)  
    - Linear-128    (128 hidden units)
    - Linear-256    (256 hidden units)
    - Skip (identity / bypass this cell entirely)

  The supernet has N_CELLS cells stacked. After search, we
  "derive" the final architecture by taking argmax(α) per cell.

HW-NAS Objective (from your notes):
    min  CE_loss(w, α)  +  λ · HW_penalty(α)
    s.t. params ≤ budget_tier
         flops  ≤ budget_tier

The λ · HW_penalty term is what makes this HARDWARE-AWARE.
A plain DARTS would just minimise CE_loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


# ── Candidate operations per cell ─────────────────────────────────────────
# Each op is a function: (in_features) -> nn.Module
# Ordered from lightest (Tier 1 friendly) to heaviest (Tier 3 only)

def make_linear_op(out_features: int, dropout: float = 0.1):
    return lambda in_f: nn.Sequential(
        nn.Linear(in_f, out_features),
        nn.BatchNorm1d(out_features),
        nn.ReLU(),
        nn.Dropout(dropout),
    )

def make_skip_op():
    """Identity: skip this cell. Produces a 0-param contribution."""
    return lambda in_f: nn.Identity()


CANDIDATE_OPS = [
    ("skip",   make_skip_op()),
    ("lin-32",  make_linear_op(32)),
    ("lin-64",  make_linear_op(64)),
    ("lin-128", make_linear_op(128)),
    ("lin-256", make_linear_op(256)),
]

OP_NAMES = [name for name, _ in CANDIDATE_OPS]


class MixedOp(nn.Module):
    """
    One searchable cell.

    Holds K candidate ops. Forward pass:
        out = Σ softmax(α)[i] * op_i(x)

    The problem: all ops must have the same output dimension for the
    weighted sum to work. We project each op's output to a common
    `cell_out_dim` with a 1x1 linear projection.
    """

    def __init__(self, in_features: int, cell_out_dim: int):
        super().__init__()
        self.in_features   = in_features
        self.cell_out_dim  = cell_out_dim

        self.ops = nn.ModuleList()
        self.proj = nn.ModuleList()   # project each op output → cell_out_dim

        for name, op_factory in CANDIDATE_OPS:
            op = op_factory(in_features)
            self.ops.append(op)

            # Determine op output size to build projection
            if name == "skip":
                op_out = in_features
            else:
                # extract out_features from the Linear inside Sequential
                op_out = op[0].out_features

            self.proj.append(nn.Linear(op_out, cell_out_dim, bias=False))

        # Architecture parameters α (one per op) — NOT model weights
        # Initialised to uniform so every op is equally likely at start
        self.alpha = nn.Parameter(torch.zeros(len(CANDIDATE_OPS)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.alpha, dim=0)
        out = sum(
            weights[i] * self.proj[i](op(x))
            for i, op in enumerate(self.ops)
        )
        return out

    def dominant_op(self) -> str:
        """Return the name of the op with highest α (for architecture derivation)."""
        return OP_NAMES[self.alpha.argmax().item()]

    def dominant_op_idx(self) -> int:
        return self.alpha.argmax().item()


class HWNASSuperNet(nn.Module):
    """
    Full supernet: stem → N MixedOp cells → classifier head.

    Stem: a fixed linear projection from raw features → stem_dim.
          This is NOT searched — it's a fixed pre-processing stage.

    Cells: N_CELLS MixedOp cells, each with cell_out_dim outputs.
           The input to cell i = output of cell i-1 (or stem for cell 0).

    Head: fixed Linear(cell_out_dim → 2) for binary classification.
    """

    def __init__(
        self,
        in_features : int,
        n_cells     : int  = 4,
        stem_dim    : int  = 64,
        cell_out_dim: int  = 64,
    ):
        super().__init__()
        self.in_features  = in_features
        self.n_cells      = n_cells
        self.cell_out_dim = cell_out_dim

        # Fixed stem (not searched)
        self.stem = nn.Sequential(
            nn.Linear(in_features, stem_dim),
            nn.BatchNorm1d(stem_dim),
            nn.ReLU(),
        )

        # Searchable cells
        self.cells = nn.ModuleList()
        prev_dim = stem_dim
        for _ in range(n_cells):
            self.cells.append(MixedOp(prev_dim, cell_out_dim))
            prev_dim = cell_out_dim

        # Fixed classification head (not searched)
        self.head = nn.Linear(cell_out_dim, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for cell in self.cells:
            x = cell(x)
        return self.head(x)

    def architecture_params(self) -> List[nn.Parameter]:
        """Return α parameters only — used for architecture optimizer."""
        return [cell.alpha for cell in self.cells]

    def model_params(self) -> List[nn.Parameter]:
        """Return all params except α — used for weight optimizer."""
        arch_ids = {id(cell.alpha) for cell in self.cells}
        return [p for p in self.parameters() if id(p) not in arch_ids]

    def get_arch_summary(self) -> List[dict]:
        """Show which op dominates each cell and its α weights."""
        summary = []
        for i, cell in enumerate(self.cells):
            weights = F.softmax(cell.alpha, dim=0).detach().tolist()
            summary.append({
                "cell"     : i,
                "dominant" : cell.dominant_op(),
                "weights"  : {name: round(w, 3) for name, w in zip(OP_NAMES, weights)},
            })
        return summary
