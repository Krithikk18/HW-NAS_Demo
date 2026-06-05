# HW-NAS Mini Implementation
### Hardware-Aware Neural Architecture Search · IoT Intrusion Detection Demo

A focused, runnable implementation of the core concepts from your HW-NAS notebook —
built to run in **GitHub Codespaces** (free, no local GPU needed).

---

## What This Implements

This is NOT a toy. It implements the real algorithmic heart of HW-NAS:

```
Your Notebook Concept          →  Code File
──────────────────────────────────────────────────────────
DARTS (Differentiable NAS)     →  src/supernet.py   MixedOp, HWNASSuperNet
HW Cost Evaluation (Proxy)     →  src/hw_cost.py    FLOPs, param count, penalty
HW-NAS Objective Function      →  src/train.py      bilevel opt + λ·HW_penalty
Architecture Derivation        →  src/derive.py     argmax(α) → concrete model
N-BaIoT dataset structure      →  src/dataset.py    115-feature IoT traffic
Tier 1/2/3 device taxonomy     →  src/hw_cost.py    HW_BUDGETS dict
```

### The Core Idea (one paragraph)

A **supernet** contains every possible architecture simultaneously. Each "cell" is a
`MixedOp` that runs *all* candidate ops (skip, lin-32, lin-64, lin-128, lin-256) in
parallel, weighted by learnable parameters **α** (architecture params). During search,
two things are trained simultaneously:
- **w** (model weights) updated on train data — *makes the model accurate*
- **α** (architecture params) updated on val data — *picks hardware-efficient ops*

The α update adds `λ · HW_penalty` to the loss. This is what makes it
**hardware-aware**: α is pushed toward lighter ops when the model is too large for
the tier budget. After search, we take `argmax(α)` per cell and build a final,
concrete model — no more MixedOp overhead.

---

## Quickstart (GitHub Codespaces)

### 1. Fork & Open in Codespaces

```
1. Push this folder to a GitHub repo (or fork it)
2. Click  Code → Codespaces → Create codespace on main
3. Wait ~90 seconds for the container to build
   (devcontainer.json installs all dependencies automatically)
```

### 2. Run the experiment

```bash
# Run Tier 1 + Tier 2 (default, ~3-5 min on Codespaces CPU)
python main.py

# Run a specific tier
python main.py --tier tier1
python main.py --tier tier2
python main.py --tier tier3

# Fewer epochs for a quick smoke-test
python main.py --epochs 10 --no-finetune

# More epochs for better architecture convergence
python main.py --epochs 60
```

### 3. View results

All plots are saved to `results/`:
```
results/
  training_curves_tier1.png    # train/val loss + accuracy
  training_curves_tier2.png
  hw_penalty_tier1.png         # hardware penalty decay over epochs
  hw_penalty_tier2.png
  arch_evolution_tier1.png     # heatmap: which op dominated each cell
  arch_evolution_tier2.png
  budget_comparison.png        # derived model vs tier budget bars
```

Right-click any `.png` in the Codespaces file explorer → **Open Preview**.

---

## File-by-File Walkthrough

### `src/dataset.py` — Simulated N-BaIoT Data

**Real N-BaIoT** has 115 statistical features (packet inter-arrival times, byte counts,
header sizes) extracted from real smart home device traffic. We simulate the same
structure so you don't need to download 1 GB.

Benign traffic = tight Gaussian (normal IoT heartbeat pings).
Attack traffic = shifted mean on packet-rate features + high variance (Mirai-style flood).

To use the **real N-BaIoT dataset**:
```python
# In dataset.py, replace make_dataset() with:
import pandas as pd
df = pd.read_csv("danmini_doorbell/benign_traffic.csv")   # download from UCI
# ... concatenate attack files, build X, y arrays the same way
```

### `src/supernet.py` — The DARTS Supernet

**`MixedOp`** — one searchable cell:
```
input → [op_0(skip), op_1(lin-32), op_2(lin-64), op_3(lin-128), op_4(lin-256)]
         weighted by softmax(α)
output = Σ softmax(α)[i] · proj_i(op_i(input))
```

**`HWNASSuperNet`** — full network:
```
input(115)
  → Stem: Linear(115→stem_dim) + BN + ReLU         [fixed, not searched]
  → Cell 0: MixedOp                                  [searchable]
  → Cell 1: MixedOp                                  [searchable]
  → ...
  → Head: Linear(cell_out_dim→2)                     [fixed, not searched]
```

**Architecture parameters α** are separate from model weights w. They live as
`nn.Parameter` inside each `MixedOp` and are updated by a separate `opt_alpha`
optimizer.

### `src/hw_cost.py` — Hardware Cost Evaluation

Implements **Proxy Metrics** (Pillar 3A from your notes):

```python
FLOPs per Linear layer = 2 × in_features × out_features  (MACs)
Flash needed (bytes)   = param_count × 4                  (float32)
```

The penalty term added to the loss:
```
hw_penalty = λ × (params / budget_params  +  flops / budget_flops)
```

Both ratios are dimensionless. Values > 1.0 mean the model exceeds budget.
λ is tier-specific (larger for Tier 1 = stronger push toward tiny models).

Tier budgets:
```
Tier 1 (microcontroller): ≤ 12,000 params (~48 KB) | ≤ 50,000 FLOPs
Tier 2 (app processor):   ≤ 125,000 params (~500 KB) | ≤ 2,000,000 FLOPs
Tier 3 (gateway):         ≤ 12,500,000 params (~50 MB) | ≤ 200,000,000 FLOPs
```

### `src/train.py` — Bilevel Optimization

The key training loop is **bilevel** (from DARTS paper):

```
for each training batch:
    Step 1 — Inner (model weights):
        loss_w = CrossEntropy(train_batch)
        loss_w.backward() → update w via opt_w

    Step 2 — Outer (architecture):
        loss_arch = CrossEntropy(val_batch) + hw_penalty(model, tier)
        loss_arch.backward() → update α via opt_alpha
```

Why val data for α? If we updated α on train data, the search would just pick
the biggest ops (best training accuracy). Val data forces α to pick ops that
*generalise*, which correlates with truly learning the traffic patterns rather
than memorising noise.

### `src/derive.py` — Architecture Derivation

After search, `argmax(α)` per cell gives the single best op:

```
cell 0: α = [0.05, 0.08, 0.62, 0.18, 0.07] → dominant = lin-64
cell 1: α = [0.41, 0.35, 0.09, 0.08, 0.07] → dominant = skip
cell 2: α = [0.04, 0.72, 0.10, 0.08, 0.06] → dominant = lin-32
```

`derive_model()` builds a plain `nn.Sequential` from these choices.
This is what gets **flashed onto the device** — no MixedOp, no α, just weights.

---

## What You'll See in the Output

```
[Dataset]  Train=8040  Val=1980  Test=1980
[Dataset]  Features=115  Attack ratio≈35%

=================================================================
  HW-NAS Search  ——  Tier 1 — Microcontroller (smart plug/sensor)
  Budget: ≤ 12,000 params | ≤ 50,000 FLOPs
=================================================================

[Supernet]  Cells=3  Stem=32  CellOut=32  Total params=124,832

[Search]  Bilevel DARTS + HW penalty (λ=1.00e-04)
  Epoch   1/30  train=0.6821  val=0.6743  acc=0.614  hw_pen=0.38241  arch=[lin-256 | lin-64 | lin-128]
  Epoch   5/30  train=0.4123  val=0.3981  acc=0.821  hw_pen=0.21433  arch=[lin-64 | skip | lin-32]
  Epoch  10/30  train=0.2891  val=0.2743  acc=0.879  hw_pen=0.08721  arch=[lin-32 | skip | lin-32]
  ...
  Epoch  30/30  train=0.1923  val=0.1845  acc=0.921  hw_pen=0.01243  arch=[lin-32 | skip | skip]

[Architecture]  Discovered ops per cell:
╭────────┬──────────────┬────────────────────────────────────────╮
│ Cell   │ Dominant Op  │ α weights                              │
├────────┼──────────────┼────────────────────────────────────────┤
│ Cell 0 │ lin-32       │ skip:0.04  lin-32:0.71  lin-64:0.12   │
│ Cell 1 │ skip         │ skip:0.68  lin-32:0.18  lin-64:0.07   │
│ Cell 2 │ skip         │ skip:0.74  lin-32:0.15  lin-64:0.06   │
╰────────┴──────────────┴────────────────────────────────────────╯

[Derive]  Derived model:  Linear(115→32) → Linear(32→32) → Linear(32→2)

[Budget]  Compliance check for TIER1:
╭──────────┬──────────────┬────────────────┬──────────╮
│ Metric   │ Model        │ Budget         │ Status   │
├──────────┼──────────────┼────────────────┼──────────┤
│ Params   │ 4,130        │ ≤ 12,000       │ ✅       │
│ Flash    │ 16.1 KB      │ ≤ 46.9 KB      │ ✅       │
│ FLOPs    │ 8,256        │ ≤ 50,000       │ ✅       │
╰──────────┴──────────────┴────────────────┴──────────╯
  Overall: ✅  FITS BUDGET
```

---

## Extending This

| What to add | Where |
|---|---|
| Real N-BaIoT dataset | `src/dataset.py` — replace `make_dataset()` |
| More candidate ops (Conv1D for sequence features) | `src/supernet.py` — add to `CANDIDATE_OPS` |
| LUT-based hardware cost (Pillar 3B) | `src/hw_cost.py` — replace `estimate_model_flops()` |
| Evolutionary search strategy | New `src/search_ea.py` |
| DRM daemon simulation | New `src/drm.py` — CPU/RAM monitor + model swap logic |
| Digital Twin telemetry aggregator | New `src/digital_twin.py` |

---

## Conceptual Map to Your Notebook

```
Notebook Section              This File
─────────────────────────────────────────────────────────────
§1  HW-NAS Math Formulation   src/hw_cost.py::hw_penalty()
§2  Search Space (Micro/Cell) src/supernet.py::MixedOp, CANDIDATE_OPS
§3  Strategy C: DARTS         src/supernet.py::HWNASSuperNet
                              src/train.py::train_supernet() bilevel loop
§4  Proxy Metrics (Pillar 3A) src/hw_cost.py::count_flops, count_params
§6  HW-NAS-Bench (future)     can plug into derive.py for LUT lookup
    Device Taxonomy Tier 1/2/3 src/hw_cost.py::HW_BUDGETS
    N-BaIoT dataset structure  src/dataset.py::make_dataset()
```
