"""
hw_cost.py  —  Hardware Cost Evaluation (Pillar 3 from your HW-NAS notes)

Your notebook covers three paradigms:
  1. Proxy Metrics (FLOPs, param count)   ← we implement this
  2. Look-Up Tables (LUT)                  ← we simulate this with a dict
  3. Hardware-in-the-Loop                  ← requires real HW, out of scope

HW-NAS core objective (from your notes):
    min  Loss(w, α)  +  λ · HardwareCost(α)
    s.t. HardwareCost(α) ≤ Budget_tier

This file defines:
  - count_params(model)   → bytes of flash needed
  - count_flops(model)    → multiply-accumulate ops for one inference
  - HW_BUDGETS            → Tier 1 / 2 / 3 constraints
  - hw_penalty(model)     → differentiable penalty term for the loss
"""

import torch
import torch.nn as nn

# ── Tier Budgets (from your device taxonomy notes) ─────────────────────────
# Tier 1: microcontrollers (smart plugs, sensors) — 32-256 KB RAM
# Tier 2: application processors (cameras, voice) — 256 MB-1 GB RAM
# Tier 3: gateway (RPi, Jetson Nano)              — 1-4 GB RAM

HW_BUDGETS = {
    "tier1": {
        "label"      : "Tier 1 — Microcontroller (smart plug/sensor)",
        "max_params" : 12_000,        # ~48 KB at float32 (4 bytes/param)
        "max_flops"  : 50_000,        # ultra-lean, 50K MACs per inference
        "lambda_hw"  : 0.5,           # strong penalty — must be tiny
    },
    "tier2": {
        "label"      : "Tier 2 — Application Processor (camera/voice)",
        "max_params" : 125_000,       # ~500 KB
        "max_flops"  : 2_000_000,     # 2M MACs
        "lambda_hw"  : 0.05,          # moderate penalty
    },
    "tier3": {
        "label"      : "Tier 3 — Gateway (RPi / Jetson Nano)",
        "max_params" : 12_500_000,    # ~50 MB
        "max_flops"  : 200_000_000,   # 200M MACs
        "lambda_hw"  : 0.001,         # light penalty — can afford large models
    },
}


def count_params(model: nn.Module) -> int:
    """Total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_flops_linear(in_features: int, out_features: int) -> int:
    """
    FLOPs for one Linear layer forward pass.
    Each output neuron = in_features multiplications + (in_features-1) additions
    ≈ 2 * in_features * out_features MACs.
    We count MACs (multiply-accumulate), standard in embedded ML literature.
    """
    return 2 * in_features * out_features


def estimate_model_flops(model: nn.Module, input_features: int) -> int:
    """
    Walk through Sequential Linear layers and sum FLOPs analytically.
    Works for the MixedOp / derived architectures in this project.
    """
    total = 0
    prev_size = input_features
    for module in model.modules():
        if isinstance(module, nn.Linear):
            total += count_flops_linear(prev_size, module.out_features)
            prev_size = module.out_features
    return total


def hw_penalty(model: nn.Module, input_features: int, tier: str) -> torch.Tensor:
    """
    Differentiable hardware penalty term — connected to α via softmax weights.

    For each MixedOp cell, the expected parameter count is:
        E[params_cell] = Σ softmax(α)[i] * params(op_i)

    This creates a gradient path: reducing α[large_op] reduces E[params],
    which reduces the penalty, which reduces the total loss. So gradient
    descent naturally pushes α toward smaller ops when λ is large enough.

    penalty = lambda_hw * (E[params] / max_params + E[flops] / max_flops)
    """
    import torch.nn.functional as F
    from src.supernet import MixedOp, OP_NAMES

    budget = HW_BUDGETS[tier]
    lam    = budget["lambda_hw"]

    # Op sizes (params contributed by each candidate op, for cell_out_dim output)
    # We compute these once analytically.
    # For a Linear(in→out): params = in*out + out (weight + bias)
    OP_OUT_SIZES = {
        "skip"   : None,   # identity — same as input
        "lin-32" : 32,
        "lin-64" : 64,
        "lin-128": 128,
        "lin-256": 256,
    }

    expected_params = torch.tensor(0.0)
    expected_flops  = torch.tensor(0.0)

    for module in model.modules():
        if isinstance(module, MixedOp):
            weights = F.softmax(module.alpha, dim=0)   # differentiable through α
            in_f    = module.in_features
            out_f   = module.cell_out_dim

            for i, op_name in enumerate(OP_NAMES):
                op_out = OP_OUT_SIZES.get(op_name)

                if op_out is None:  # skip
                    op_params = torch.tensor(0.0)
                    op_flops  = torch.tensor(0.0)
                else:
                    # Linear(in_f → op_out) + projection Linear(op_out → out_f)
                    p1 = in_f * op_out + op_out         # main linear
                    p2 = op_out * out_f                 # projection (no bias)
                    op_params = torch.tensor(float(p1 + p2))
                    op_flops  = torch.tensor(float(2 * in_f * op_out + 2 * op_out * out_f))

                expected_params = expected_params + weights[i] * op_params
                expected_flops  = expected_flops  + weights[i] * op_flops

    param_ratio = expected_params / budget["max_params"]
    flop_ratio  = expected_flops  / budget["max_flops"]
    penalty     = lam * (param_ratio + flop_ratio)
    return penalty


def budget_report(model: nn.Module, input_features: int, tier: str) -> dict:
    """Human-readable budget compliance report."""
    budget = HW_BUDGETS[tier]
    params = count_params(model)
    flops  = estimate_model_flops(model, input_features)

    param_kb = params * 4 / 1024          # float32 = 4 bytes
    budget_kb = budget["max_params"] * 4 / 1024

    return {
        "tier"          : tier,
        "label"         : budget["label"],
        "params"        : params,
        "params_kb"     : round(param_kb, 2),
        "budget_params" : budget["max_params"],
        "budget_kb"     : round(budget_kb, 2),
        "flops"         : flops,
        "budget_flops"  : budget["max_flops"],
        "param_ok"      : params <= budget["max_params"],
        "flops_ok"      : flops  <= budget["max_flops"],
        "fits_budget"   : params <= budget["max_params"] and flops <= budget["max_flops"],
    }
