"""
main.py  —  HW-NAS Mini Implementation: Full Experiment Runner

Runs the complete pipeline for TWO tiers (Tier 1 and Tier 2):

  For each tier:
    1. Load IoT dataset (N-BaIoT style)
    2. Build DARTS supernet
    3. Search (bilevel optimization with HW penalty)
    4. Derive final architecture (argmax α)
    5. Fine-tune derived model
    6. Evaluate on test set
    7. Budget compliance check
    8. Visualise

Usage:
    python main.py             # runs tier1 + tier2
    python main.py --tier tier1
    python main.py --tier tier3
    python main.py --epochs 50
    python main.py --no-finetune
"""

import argparse
import time
import torch
import torch.nn as nn
from tabulate import tabulate

from src.dataset    import get_loaders
from src.supernet   import HWNASSuperNet
from src.hw_cost    import hw_penalty, budget_report, HW_BUDGETS, count_params, estimate_model_flops
from src.derive     import derive_model, copy_stem_weights
from src.train      import train_supernet, evaluate
from src.visualise  import (
    plot_training_curves,
    plot_hw_penalty,
    plot_arch_evolution,
    plot_budget_comparison,
)


def run_tier(
    tier        : str,
    train_loader,
    val_loader,
    test_loader,
    in_features : int,
    n_epochs    : int,
    finetune    : bool,
    device      : str,
) -> dict:

    budget = HW_BUDGETS[tier]
    print(f"\n{'='*65}")
    print(f"  HW-NAS Search  ——  {budget['label']}")
    print(f"  Budget: ≤{budget['max_params']:,} params | ≤{budget['max_flops']:,} FLOPs")
    print(f"{'='*65}")

    # ── 1. Build supernet ──────────────────────────────────────────────────
    # Tier 1 is tight → fewer cells, smaller stem
    # Tier 2 can afford bigger stem, more cells
    tier_cfg = {
        "tier1": dict(n_cells=3, stem_dim=32,  cell_out_dim=32),
        "tier2": dict(n_cells=4, stem_dim=64,  cell_out_dim=64),
        "tier3": dict(n_cells=5, stem_dim=128, cell_out_dim=128),
    }
    cfg = tier_cfg.get(tier, tier_cfg["tier2"])

    supernet = HWNASSuperNet(in_features=in_features, **cfg)
    total_super_params = count_params(supernet)
    print(f"\n[Supernet]  Cells={cfg['n_cells']}  Stem={cfg['stem_dim']}  "
          f"CellOut={cfg['cell_out_dim']}  Total params={total_super_params:,}")

    # ── 2. Search phase ────────────────────────────────────────────────────
    print(f"\n[Search]  Bilevel DARTS + HW penalty (λ={budget['lambda_hw']:.2e})")
    t0 = time.time()
    history = train_supernet(
        model        = supernet,
        train_loader = train_loader,
        val_loader   = val_loader,
        tier         = tier,
        n_epochs     = n_epochs,
        in_features  = in_features,
        device       = device,
        verbose      = True,
    )
    search_time = time.time() - t0
    print(f"[Search]  Done in {search_time:.1f}s")

    # ── 3. Show discovered architecture ───────────────────────────────────
    print(f"\n[Architecture]  Discovered ops per cell:")
    arch_table = []
    for s in supernet.get_arch_summary():
        weights_str = "  ".join(f"{k}:{v:.3f}" for k, v in s["weights"].items())
        arch_table.append([f"Cell {s['cell']}", s["dominant"], weights_str])
    print(tabulate(arch_table, headers=["Cell", "Dominant Op", "α weights"], tablefmt="rounded_outline"))

    # ── 4. Derive final model ──────────────────────────────────────────────
    print(f"\n[Derive]  Extracting dominant ops → concrete model ...")
    derived = derive_model(supernet, in_features)
    copy_stem_weights(derived, supernet)

    d_params = count_params(derived)
    d_flops  = estimate_model_flops(derived, in_features)
    d_kb     = d_params * 4 / 1024

    print(f"[Derive]  Derived model params={d_params:,} ({d_kb:.1f} KB)  FLOPs={d_flops:,}")

    # Architecture string
    layer_types = []
    for m in derived.modules():
        if isinstance(m, nn.Linear):
            layer_types.append(f"Linear({m.in_features}→{m.out_features})")
    print(f"[Derive]  Architecture: {' → '.join(layer_types)}")

    # ── 5. Fine-tune derived model ─────────────────────────────────────────
    ft_epochs = 15 if finetune else 0
    if finetune:
        print(f"\n[Finetune]  Training derived model for {ft_epochs} epochs ...")
        derived = derived.to(device)
        opt_ft  = torch.optim.Adam(derived.parameters(), lr=5e-4, weight_decay=1e-4)
        sched   = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=ft_epochs)
        crit    = nn.CrossEntropyLoss()

        for ep in range(1, ft_epochs + 1):
            derived.train()
            for X, y in train_loader:
                X, y = X.to(device), y.to(device)
                opt_ft.zero_grad()
                crit(derived(X), y).backward()
                opt_ft.step()
            sched.step()

            if ep % 5 == 0:
                res = evaluate(derived, val_loader, device)
                print(f"  FT Epoch {ep:3d}  val_acc={res['accuracy']:.4f}  f1={res['f1']:.4f}")

    # ── 6. Final evaluation ────────────────────────────────────────────────
    print(f"\n[Eval]  Test set results:")
    test_metrics = evaluate(derived, test_loader, device)
    eval_table = [
        ["Accuracy",  f"{test_metrics['accuracy']*100:.2f}%"],
        ["Precision", f"{test_metrics['precision']*100:.2f}%"],
        ["Recall",    f"{test_metrics['recall']*100:.2f}%"],
        ["F1 Score",  f"{test_metrics['f1']*100:.2f}%"],
    ]
    print(tabulate(eval_table, tablefmt="rounded_outline"))

    # ── 7. Budget compliance ───────────────────────────────────────────────
    report = budget_report(derived, in_features, tier)
    print(f"\n[Budget]  Compliance check for {tier.upper()}:")
    b_table = [
        ["Params",  f"{report['params']:,}",        f"≤ {report['budget_params']:,}", "✅" if report['param_ok'] else "❌"],
        ["Flash",   f"{report['params_kb']:.1f} KB", f"≤ {report['budget_kb']:.1f} KB", "✅" if report['param_ok'] else "❌"],
        ["FLOPs",   f"{report['flops']:,}",          f"≤ {report['budget_flops']:,}",   "✅" if report['flops_ok'] else "❌"],
    ]
    print(tabulate(b_table, headers=["Metric", "Model", "Budget", "Status"], tablefmt="rounded_outline"))

    overall = "✅  FITS BUDGET" if report["fits_budget"] else "❌  EXCEEDS BUDGET"
    print(f"  Overall: {overall}\n")

    # ── 8. Plots ──────────────────────────────────────────────────────────
    print(f"[Plots]  Generating visualisations ...")
    plot_training_curves(history, tier)
    plot_hw_penalty(history, tier)
    plot_arch_evolution(supernet, history, tier)

    return {
        "tier"      : tier,
        "history"   : history,
        "derived"   : derived,
        "supernet"  : supernet,
        "metrics"   : test_metrics,
        "report"    : report,
    }


def main():
    parser = argparse.ArgumentParser(description="HW-NAS Mini Demo")
    parser.add_argument("--tier",       type=str, default="all",
                        choices=["all", "tier1", "tier2", "tier3"],
                        help="Which tier to run (default: all = tier1 + tier2)")
    parser.add_argument("--epochs",     type=int, default=30,
                        help="Search epochs per tier (default: 30)")
    parser.add_argument("--no-finetune", action="store_true",
                        help="Skip fine-tuning of derived model")
    parser.add_argument("--device",    type=str, default="auto",
                        help="cuda | cpu | auto")
    args = parser.parse_args()

    # Device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"\n[Config]  Device={device}  Epochs={args.epochs}  Finetune={not args.no_finetune}")

    # Data
    train_loader, val_loader, test_loader, in_features = get_loaders()

    # Tiers to run
    if args.tier == "all":
        tiers = ["tier1", "tier2"]
    else:
        tiers = [args.tier]

    # Run
    all_reports = []
    for tier in tiers:
        result = run_tier(
            tier         = tier,
            train_loader = train_loader,
            val_loader   = val_loader,
            test_loader  = test_loader,
            in_features  = in_features,
            n_epochs     = args.epochs,
            finetune     = not args.no_finetune,
            device       = device,
        )
        all_reports.append(result["report"])

    # Cross-tier budget comparison plot
    if len(all_reports) > 1:
        plot_budget_comparison(all_reports)

    # Final summary table
    print(f"\n{'='*65}")
    print(f"  FINAL SUMMARY")
    print(f"{'='*65}")
    summary = []
    for result in [r for r in [locals().get("result")] if r]:
        pass  # handled below via all_reports

    # Re-run collect (simpler)
    print("\nAll results saved to results/")
    print("Open results/*.png to view plots.")
    print("\nDone. ✅")


if __name__ == "__main__":
    main()
