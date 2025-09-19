"""Standalone experiment comparing vanilla stacked GCN on Cora and Cornell."""

import argparse
import csv
import os
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid, WebKB
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.nn import GCNConv


# ----------------------------
# Utilities
# ----------------------------

def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


# ----------------------------
# Model
# ----------------------------

class StackedGCN(nn.Module):
    """Vanilla GCNConv stack without sampling."""

    def __init__(
        self,
        in_dim: int,
        hid_dim: int,
        out_dim: int,
        num_layers: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        if num_layers < 2:
            raise ValueError("num_layers must be at least 2")

        self.dropout = dropout
        self.layers = nn.ModuleList()
        self.layers.append(GCNConv(in_dim, hid_dim))
        for _ in range(num_layers - 2):
            self.layers.append(GCNConv(hid_dim, hid_dim))
        self.layers.append(GCNConv(hid_dim, out_dim))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for idx, conv in enumerate(self.layers):
            x = conv(x, edge_index)
            if idx < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


# ----------------------------
# Training & evaluation
# ----------------------------

def evaluate(model: nn.Module, data) -> Tuple[float, float]:
    model.eval()
    out = model(data.x, data.edge_index)
    pred = out.argmax(dim=1)
    loss = F.cross_entropy(out[data.val_mask], data.y[data.val_mask]).item()
    acc = (pred[data.test_mask] == data.y[data.test_mask]).float().mean().item()
    return loss, acc


def train_one_run(
    model: nn.Module,
    data,
    max_epochs: int,
    lr: float,
    wd: float,
    verbose: bool = False,
) -> Dict[str, float | List[float]]:
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    train_losses: List[float] = []
    val_losses: List[float] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        opt.step()

        train_losses.append(float(loss.item()))
        vloss, _ = evaluate(model, data)
        val_losses.append(vloss)
        if verbose and epoch % 50 == 0:
            print(f"  epoch {epoch:03d} | train_loss {loss.item():.4f} | val_loss {vloss:.4f}")

    _, test_acc = evaluate(model, data)
    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "test_acc": float(test_acc),
    }


# ----------------------------
# Experiment driver
# ----------------------------

def load_dataset(name: str, root: str):
    lower = name.lower()
    if lower == "cora":
        dataset = Planetoid(root=root, name="Cora", transform=NormalizeFeatures())
    elif lower in {"cornell", "texas", "wisconsin"}:
        dataset = WebKB(root=root, name=name.capitalize(), transform=NormalizeFeatures())
    else:
        raise ValueError(f"Unsupported dataset '{name}'.")
    data = dataset[0]
    for attr in ("train_mask", "val_mask", "test_mask"):
        mask = getattr(data, attr)
        if mask.dim() > 1:
            setattr(data, attr, mask[:, 0].to(torch.bool))
        else:
            setattr(data, attr, mask.to(torch.bool))
    return data.to(torch.device("cpu")), dataset.num_features, dataset.num_classes


def run_experiment(
    dataset: str,
    depths: Iterable[int],
    seeds: Iterable[int],
    epochs: int,
    hid_dim: int,
    dropout: float,
    lr: float,
    wd: float,
    outdir: str,
    verbose: bool,
) -> Dict[str, Dict[str, float]]:
    data, in_dim, out_dim = load_dataset(dataset, root="./data")
    os.makedirs(outdir, exist_ok=True)

    summary_rows: List[Dict[str, float]] = []
    for depth in depths:
        print(f"\nDataset: {dataset} | Layers: {depth}")
        test_scores: List[float] = []
        for seed in seeds:
            print(f" Seed {seed}")
            set_seed(seed)
            model = StackedGCN(
                in_dim=in_dim,
                hid_dim=hid_dim,
                out_dim=out_dim,
                num_layers=depth,
                dropout=dropout,
            )
            model.to(torch.device("cpu"))
            history = train_one_run(
                model,
                data,
                max_epochs=epochs,
                lr=lr,
                wd=wd,
                verbose=verbose and seed == seeds[0],
            )

            curve_path = os.path.join(outdir, f"{dataset.lower()}_L{depth}_seed{seed}.csv")
            with open(curve_path, "w", encoding="utf-8") as fh:
                fh.write("epoch,train_loss,val_loss\n")
                for idx, (tr, vl) in enumerate(zip(history["train_losses"], history["val_losses"])):
                    fh.write(f"{idx + 1},{tr:.6f},{vl:.6f}\n")

            test_scores.append(history["test_acc"])

        mean_acc = float(np.mean(test_scores))
        std_acc = float(np.std(test_scores))
        summary_rows.append(
            {
                "dataset": dataset,
                "layers": depth,
                "test_acc_mean": mean_acc,
                "test_acc_std": std_acc,
            }
        )
        print(f" Summary L={depth}: Test@Full {mean_acc:.4f}±{std_acc:.4f}")

    summary_path = os.path.join(outdir, f"summary_{dataset.lower()}.csv")
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("dataset,layers,test_acc_mean,test_acc_std\n")
        for row in summary_rows:
            fh.write(
                f"{row['dataset']},{row['layers']},{row['test_acc_mean']:.6f},{row['test_acc_std']:.6f}\n"
            )

    result: Dict[str, Dict[str, float]] = defaultdict(dict)
    for row in summary_rows:
        key = f"L{row['layers']}"
        result[key]["test_acc_mean"] = row["test_acc_mean"]
        result[key]["test_acc_std"] = row["test_acc_std"]
    return result


# ----------------------------
# CLI
# ----------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare vanilla stacked GCN accuracy on homophilic and heterophilic datasets",
    )
    parser.add_argument("--datasets", nargs="+", default=["Cora", "Cornell"])
    parser.add_argument("--depths", nargs="+", type=int, default=[2, 4, 6])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hid_dim", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--outdir", type=str, default="baseline_results")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for dataset in args.datasets:
        ds_out = os.path.join(args.outdir, dataset.lower())
        stats = run_experiment(
            dataset=dataset,
            depths=args.depths,
            seeds=args.seeds,
            epochs=args.epochs,
            hid_dim=args.hid_dim,
            dropout=args.dropout,
            lr=args.lr,
            wd=args.wd,
            outdir=ds_out,
            verbose=args.verbose,
        )
        results[dataset] = stats

    print("\n=== Vanilla GCN summary ===")
    for dataset, layers in results.items():
        print(f"Dataset: {dataset}")
        for depth_key, metrics in layers.items():
            print(
                f" {depth_key}: Test@Full {metrics['test_acc_mean']:.4f}±{metrics['test_acc_std']:.4f}"
            )


if __name__ == "__main__":
    main()
