# The Self-Pruning Neural Network

**Case study submission — Tredence AI Engineer Intern (2025 Cohort)**

A feed-forward CIFAR-10 classifier that **learns to prune itself during training**.
Every weight is paired with a learnable scalar gate (`sigmoid(gate_score)`); an L1
penalty on the gates (`Total Loss = CE + λ · Σ gates`) drives unimportant
connections to ~0, so the network discovers its own sparse architecture on the fly.

## Repository contents

| File | What it is |
|---|---|
| `Self_Pruning_Neural_Network.ipynb` | Main deliverable — full notebook with all experiments, metrics and plots |
| `self_pruning_network.py` | Standalone, well-commented script version (required by the spec) |
| `REPORT.md` | Short report: why L1→sparsity, λ-sweep results table, figures |
| `requirements.txt` | Python dependencies |
| `outputs/` *(created on run)* | Checkpoints, `results.csv`, all figures, auto-filled `REPORT.md` |

## Quickstart (recommended: Google Colab, free GPU)

1. Open [colab.research.google.com](https://colab.research.google.com) → **File ▸ Upload notebook** → choose `Self_Pruning_Neural_Network.ipynb`.
2. **Runtime ▸ Change runtime type ▸ GPU (T4)**.
3. **Runtime ▸ Run all**. Full λ-sweep ≈ 30–50 min. For a 3-minute smoke test, set `CFG.fast_dev = True` in Section 0.
4. The notebook auto-writes `outputs/REPORT.md` (with the real results table filled in), `outputs/results.csv`, all figures, and a fresh copy of `self_pruning_network.py`. Commit those to this repo before sharing the link.

## Local run

```bash
pip install -r requirements.txt
python self_pruning_network.py                 # full sweep
python self_pruning_network.py --fast-dev      # 2-epoch smoke test
python self_pruning_network.py --lambdas 0 1e-4 1e-3 1e-2 --epochs 20
```

## How this maps to the evaluation criteria

| Criterion | Evidence in this repo |
|---|---|
| **1. Correct `PrunableLinear`** | Built from scratch (no `nn.Linear`); `gate_scores` registered as `nn.Parameter`; **3 automated tests** in the notebook §1.1: gradient-flow assertion, finite-difference gradcheck (rel err < 1e-5), shape/registration check |
| **2. Training loop with custom sparsity loss** | `Total = CE + λ·Σσ(gate_scores)` every step; Adam updates *all* params; single-batch overfit test (§2.1) proves loop correctness |
| **3. Results & analysis** | λ-sweep table (§6), bimodal gate histogram (§7), Pareto frontier, per-layer sparsity, gate–magnitude correlation, confusion matrix, hard-prune + fine-tune deployment study (§8) |
| **4. Code quality** | Typed, commented, single config object, seeded/deterministic, AMP-aware, checkpoints best model, runs end-to-end with one click |

## Metrics reported

Required: **Test Accuracy**, **Sparsity Level (%)** (gates < 1e-2), per λ · gate-value distribution.

Beyond spec: active params · compression × · theoretical MAC reduction · per-layer sparsity ·
sparsity at stricter thresholds (1e-1→1e-4) · Pearson corr(|W|, gate) · per-class accuracy ·
confusion matrix · hard-pruned accuracy before/after fine-tune · inference latency (ms/batch) ·
model size (MB) · training curves (CE / penalty / accuracy / live sparsity per epoch).
