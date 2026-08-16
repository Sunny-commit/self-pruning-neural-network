# The Self-Pruning Neural Network — Report

**Case study submission — Tredence AI Engineer Intern**

> ⚠️ **Action needed:** run the notebook (`Self_Pruning_Neural_Network.ipynb`) top-to-bottom once.
> It **regenerates this file** at `outputs/REPORT.md` with the real measured numbers,
> the results table and all figures. Replace this file with that one before submitting.

## Approach

A feed-forward CIFAR-10 classifier (`3072 → 1024 → 512 → 10`, ReLU) built entirely from a
custom `PrunableLinear` layer. Each weight `w` is multiplied by a learnable gate
`g = sigmoid(s)`; training minimizes

```
Total Loss = CrossEntropy + λ · Σ gates
```

so the network learns **during training** which connections to switch off — no post-hoc
pruning step. Gates initialize at `sigmoid(2) ≈ 0.88` (near-dense), so all pruning is
*learned*, not baked into the init.

## Why an L1 penalty on sigmoid gates encourages sparsity

The penalty's gradient w.r.t. a gate score `s` is `λ·σ(s)·(1−σ(s))` — a pull toward zero
whose magnitude does **not** shrink as the gate shrinks. Contrast with L2 (`λ·g²`), whose
gradient `2λg` fades to zero as gates get small: L2 makes gates small, L1 makes them *zero*.
Geometrically this is the classic Lasso effect — the L1 ball has corners on the coordinate
axes, so constrained optima land exactly on axes (coordinates = 0).

The sigmoid then **pins** collapsed gates: once `s` is very negative, `σ(s) ≈ 0` and the
local gradient `σ(1−σ) ≈ 0`, so pruned connections stay pruned (self-stabilizing).
Connections that matter keep a stronger classification gradient and stay gated on.
The result is a **bimodal gate distribution**: a large spike at ≈ 0 (pruned) and a cluster
away from 0 (kept) — see `gate_distribution.png`.

## Results

*(Auto-filled by the notebook — Lambda / Test Accuracy / Sparsity Level table, best-model
summary, hard-prune + fine-tune accuracy, compression and MAC-reduction numbers.)*

## Figures

| File | Shows |
|---|---|
| `gate_distribution.png` | Required plot — bimodal gate histogram of the best model |
| `pareto.png` | Accuracy-vs-sparsity trade-off across λ |
| `training_curves.png` | CE / penalty / accuracy / live sparsity per epoch |
| `per_layer_sparsity.png` | Where the network prunes |
| `confusion_matrix.png` | Per-class behavior of the best model |

## Discussion guide (λ trade-off)

- **λ = 0** — dense baseline: best accuracy, 0% sparsity.
- **Small λ** — redundant connections collapse first; accuracy nearly intact.
- **Large λ** — penalty dominates; sparsity ↑, accuracy ↓.
- The **knee** of the Pareto curve is the operating point to defend in the interview.

## Reproduce

```bash
pip install -r requirements.txt
python self_pruning_network.py      # or run the notebook top-to-bottom
```
