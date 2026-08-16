# ============================================================================
# The Self-Pruning Neural Network
# Tredence AI Engineer Intern - Case Study Submission
#
# A feed-forward neural network for CIFAR-10 that learns to prune ITSELF
# during training, via a learnable scalar gate per weight and an L1 penalty
# on the gates.
#
# Total Loss = CrossEntropy + lambda * (sum of all gate values)
#
# Usage:
#   python self_pruning_network.py                      # full lambda sweep
#   python self_pruning_network.py --fast-dev           # quick smoke run
#   python self_pruning_network.py --lambdas 0 1e-4 1e-3 1e-2 --epochs 20
# ============================================================================

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
def get_args():
    p = argparse.ArgumentParser(description="Self-Pruning Neural Network (CIFAR-10)")
    p.add_argument("--data-dir", type=str, default="./data")
    p.add_argument("--out-dir", type=str, default="./outputs")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--gate-lr-mult", type=float, default=10.0,
                   help="learning-rate multiplier for gate_scores parameters "
                        "(gates learn faster so pruning crosses the threshold)")
    p.add_argument("--lambdas", type=float, nargs="+",
                   default=[0.0, 1e-4, 1e-3, 3e-3, 1e-2],
                   help="sparsity penalty strengths to sweep (0 = dense baseline)")
    p.add_argument("--gate-init", type=float, default=2.0,
                   help="initial gate_score value; sigmoid(2)~0.88 so training starts ~dense")
    p.add_argument("--threshold", type=float, default=1e-2,
                   help="gate value below which a weight counts as pruned (per spec)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--no-amp", action="store_true", help="disable mixed precision on CUDA")
    p.add_argument("--fast-dev", action="store_true",
                   help="tiny run (2 epochs, 2 lambdas, 8k samples) to smoke-test the pipeline")
    return p.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------
# Part 1 - The "Prunable" Linear Layer
# ----------------------------------------------------------------------------
class PrunableLinear(nn.Module):
    """Linear layer where every weight is multiplied by a learnable gate.

    gates = sigmoid(gate_scores) in (0, 1)
    pruned_weights = weight * gates
    y = x @ pruned_weights.T + bias

    Because the forward pass is built from differentiable ops, gradients flow
    into BOTH self.weight and self.gate_scores, so the optimizer can learn
    which connections to keep (gate -> 1) and which to prune (gate -> 0).
    """

    def __init__(self, in_features, out_features, bias=True, gate_init=2.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)
        # One learnable gate score per weight, registered as a parameter so
        # the optimizer updates it. sigmoid(gate_init)~0.88 -> starts ~dense.
        self.gate_scores = nn.Parameter(
            torch.full((out_features, in_features), float(gate_init))
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.in_features) if self.in_features > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    def gates(self):
        """Gate values in (0, 1), one per weight."""
        return torch.sigmoid(self.gate_scores)

    def forward(self, x):
        pruned_weights = self.weight * self.gates()
        return F.linear(x, pruned_weights, self.bias)


# ----------------------------------------------------------------------------
# The network: a standard feed-forward MLP built ONLY from PrunableLinear
# ----------------------------------------------------------------------------
class SelfPruningMLP(nn.Module):
    def __init__(self, hidden=(1024, 512), num_classes=10, gate_init=2.0):
        super().__init__()
        dims = [3 * 32 * 32, *hidden]
        self.hidden_layers = nn.ModuleList(
            PrunableLinear(din, dout, gate_init=gate_init)
            for din, dout in zip(dims[:-1], dims[1:])
        )
        self.classifier = PrunableLinear(dims[-1], num_classes, gate_init=gate_init)

    def prunable_layers(self):
        return list(self.hidden_layers) + [self.classifier]

    def forward(self, x):
        x = x.view(x.size(0), -1)              # CIFAR-10 image -> 3072 vector
        for layer in self.hidden_layers:
            x = F.relu(layer(x))
        return self.classifier(x)


# ----------------------------------------------------------------------------
# Part 2 - Sparsity regularization
# ----------------------------------------------------------------------------
def sparsity_loss(model):
    """L1 norm of all gate values. Gates are >= 0 (sigmoid), so the L1 norm
    is simply the SUM of all gate values across all PrunableLinear layers."""
    total = None
    for layer in model.prunable_layers():
        s = layer.gates().sum()
        total = s if total is None else total + s
    return total


def build_optimizer(model, lr, weight_decay, gate_lr_mult):
    """Adam over ALL parameters (per spec). Gate scores get their own group
    (no weight decay - the L1 gate penalty is already the regularizer)."""
    gate_params = [p for n, p in model.named_parameters() if "gate_scores" in n]
    other_params = [p for n, p in model.named_parameters() if "gate_scores" not in n]
    return torch.optim.AdamW(
        [
            {"params": other_params, "lr": lr, "weight_decay": weight_decay},
            {"params": gate_params, "lr": lr * gate_lr_mult, "weight_decay": 0.0},
        ]
    )


# ----------------------------------------------------------------------------
# Metrics helpers
# ----------------------------------------------------------------------------
@torch.no_grad()
def gate_sparsity(model, threshold=1e-2):
    """Overall + per-layer sparsity: fraction of gates below `threshold`."""
    total, sparse = 0, 0
    per_layer = {}
    for i, layer in enumerate(model.prunable_layers()):
        g = layer.gates()
        s = (g < threshold).sum().item()
        per_layer[f"layer_{i}"] = s / g.numel()
        sparse += s
        total += g.numel()
    return sparse / total, per_layer


@torch.no_grad()
def parameter_stats(model, threshold=1e-2):
    """Total vs active parameters and MACs (1 MAC ~ 1 multiply-accumulate per
    weight per forward pass for a linear layer)."""
    total_w = active_w = 0
    for layer in model.prunable_layers():
        active_w += (layer.gates() >= threshold).sum().item()
        total_w += layer.weight.numel()
    total_w += sum(l.bias.numel() for l in model.prunable_layers() if l.bias is not None)
    active_w += sum(l.bias.numel() for l in model.prunable_layers() if l.bias is not None)
    return {
        "total_params": total_w,
        "active_params": active_w,
        "compression_x": total_w / max(active_w, 1),
        "mac_reduction_pct": 100.0 * (1.0 - active_w / max(total_w, 1)),
    }


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def get_loaders(args):
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    train_set = torchvision.datasets.CIFAR10(args.data_dir, train=True, download=True, transform=train_tf)
    test_set = torchvision.datasets.CIFAR10(args.data_dir, train=False, download=True, transform=test_tf)
    if args.fast_dev:
        train_set = torch.utils.data.Subset(train_set, range(8000))
        test_set = torch.utils.data.Subset(test_set, range(2000))
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True)
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=512, shuffle=False,
        num_workers=args.num_workers, pin_memory=True)
    return train_loader, test_loader


# ----------------------------------------------------------------------------
# Part 3 - Training & evaluation
# ----------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, lam, device, scaler):
    model.train()
    ce_sum = pen_sum = tot_sum = correct = n = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler is not None):
            logits = model(images)
            ce = F.cross_entropy(logits, targets)
            penalty = sparsity_loss(model)
            total = ce + lam * penalty          # <-- the custom Total Loss
        if scaler is not None:
            scaler.scale(total).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            total.backward()
            optimizer.step()
        bs = targets.size(0)
        n += bs
        ce_sum += ce.item() * bs
        pen_sum += penalty.item() * bs
        tot_sum += total.item() * bs
        correct += (logits.argmax(1) == targets).sum().item()
    return {"ce": ce_sum / n, "penalty": pen_sum / n, "total": tot_sum / n,
            "train_acc": correct / n}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_sum = correct = n = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss_sum += F.cross_entropy(logits, targets).item() * targets.size(0)
        correct += (logits.argmax(1) == targets).sum().item()
        n += targets.size(0)
    return correct / n, loss_sum / n


def train_model(args, lam, train_loader, test_loader, device):
    """Train one model with a given lambda. Returns history + final metrics."""
    set_seed(args.seed)
    model = SelfPruningMLP(gate_init=args.gate_init).to(device)
    optimizer = build_optimizer(model, args.lr, args.weight_decay, args.gate_lr_mult)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    use_amp = (device.type == "cuda") and (not args.no_amp)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    history = {"epoch": [], "ce": [], "penalty": [], "total": [],
               "train_acc": [], "test_acc": [], "sparsity": [], "lr": []}
    best_acc, best_state = 0.0, None
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        stats = train_one_epoch(model, train_loader, optimizer, lam, device, scaler)
        test_acc, _ = evaluate(model, test_loader, device)
        sparsity, _ = gate_sparsity(model, args.threshold)
        scheduler.step()
        history["epoch"].append(epoch)
        history["ce"].append(stats["ce"])
        history["penalty"].append(stats["penalty"])
        history["total"].append(stats["total"])
        history["train_acc"].append(stats["train_acc"])
        history["test_acc"].append(test_acc)
        history["sparsity"].append(sparsity)
        history["lr"].append(scheduler.get_last_lr()[0])
        if test_acc > best_acc:
            best_acc = test_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  epoch {epoch:02d}/{args.epochs} | ce {stats['ce']:.4f} | "
              f"test acc {test_acc:.4f} | sparsity {sparsity*100:.1f}%")
    minutes = (time.time() - t0) / 60.0
    if best_state is not None:
        model.load_state_dict(best_state)      # report metrics for the BEST checkpoint
    final_acc, _ = evaluate(model, test_loader, device)
    final_sparsity, per_layer = gate_sparsity(model, args.threshold)
    return model, history, {
        "lambda": lam,
        "test_acc": final_acc,
        "sparsity": final_sparsity,
        "per_layer_sparsity": per_layer,
        "train_minutes": minutes,
        **parameter_stats(model, args.threshold),
    }


# ----------------------------------------------------------------------------
# Main: lambda sweep + required outputs
# ----------------------------------------------------------------------------
def main():
    args = get_args()
    if args.fast_dev:
        args.epochs, args.lambdas = 2, [0.0, 1e-3]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device} | lambdas: {args.lambdas} | epochs: {args.epochs}")

    train_loader, test_loader = get_loaders(args)

    results, histories, models = [], {}, {}
    for lam in args.lambdas:
        print(f"\n=== training with lambda = {lam} ===")
        model, history, metrics = train_model(args, lam, train_loader, test_loader, device)
        results.append(metrics)
        histories[lam] = history
        models[lam] = model
        torch.save(model.state_dict(), out_dir / f"model_lambda_{lam}.pt")

    # ---- Required results table ------------------------------------------
    print("\n===== RESULTS: lambda vs accuracy vs sparsity =====")
    header = f"{'Lambda':>10} | {'Test Acc':>8} | {'Sparsity %':>10} | {'Active Params':>13} | {'Compression':>11}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['lambda']:>10} | {r['test_acc']*100:>7.2f}% | {r['sparsity']*100:>9.2f}% | "
              f"{r['active_params']:>13,} | {r['compression_x']:>10.2f}x")

    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved checkpoints + results.json to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
