"""
derive.py  —  Architecture Derivation from trained Supernet

After the search phase, we "freeze" the architecture by taking
argmax(α) per cell. This produces a concrete, deployable model
with no MixedOp overhead — just plain Sequential Linear layers.

This is the "slicing away muted paths" step from your DARTS notes:
  "At the end, you slice away the muted paths, leaving a single, lean network."

The derived model is what you'd actually flash onto a device.
Its size and FLOPs are what must fit within the tier budget.
"""

import torch
import torch.nn as nn
from src.supernet import HWNASSuperNet, OP_NAMES, CANDIDATE_OPS


def derive_model(supernet: HWNASSuperNet, in_features: int) -> nn.Module:
    """
    Extract the dominant op per cell from a trained supernet and
    build a concrete nn.Sequential model.

    Returns a plain torch model with no architecture parameters —
    only real weights. This is what you profile with hw_cost.py.
    """
    layers = []

    # Fixed stem (copied from supernet)
    stem_out = supernet.stem[0].out_features
    layers.append(nn.Linear(in_features, stem_out))
    layers.append(nn.BatchNorm1d(stem_out))
    layers.append(nn.ReLU())

    prev_dim = stem_out

    for cell in supernet.cells:
        op_idx  = cell.dominant_op_idx()
        op_name = OP_NAMES[op_idx]

        if op_name == "skip":
            # Identity: no new layer, dimension unchanged
            pass
        else:
            # Extract hidden size from op name (e.g. "lin-64" → 64)
            hidden = int(op_name.split("-")[1])
            layers.append(nn.Linear(prev_dim, hidden))
            layers.append(nn.BatchNorm1d(hidden))
            layers.append(nn.ReLU())
            prev_dim = hidden

    # Classification head
    layers.append(nn.Linear(prev_dim, 2))

    model = nn.Sequential(*layers)
    return model


def copy_stem_weights(derived: nn.Module, supernet: HWNASSuperNet):
    """
    Copy stem weights from supernet into derived model.
    The first Linear + BN + ReLU in derived == supernet.stem.
    Remaining layers need fresh training (fine-tune phase).
    """
    with torch.no_grad():
        # Find first Linear and BN in derived model
        linears = [m for m in derived.modules() if isinstance(m, nn.Linear)]
        bns     = [m for m in derived.modules() if isinstance(m, nn.BatchNorm1d)]

        if linears:
            linears[0].weight.copy_(supernet.stem[0].weight)
            linears[0].bias.copy_(supernet.stem[0].bias)
        if bns:
            bns[0].weight.copy_(supernet.stem[1].weight)
            bns[0].bias.copy_(supernet.stem[1].bias)
