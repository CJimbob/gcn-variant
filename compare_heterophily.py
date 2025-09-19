"""Standalone experiment to compare node-sampling GCN on homophilic (Cora)
versus heterophilic (Cornell) benchmarks.

The script trains only StackedGCNWithNodeSampler models with per-epoch
80/20 neighbor sampling and reports full-graph and resampled test metrics.
"""

import argparse
import os
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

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


def sample_in_neighbors_80_20(
    edge_index: torch.Tensor,
    num_nodes: int,
    keep_ratio: float = 0.8,
    add_node_ratio: float = 0.2,
    forbid_self: bool = True,
) -> torch.Tensor:
    """Sample incoming neighbors per node with 80% retention and 20% random additions."""
    row, col = edge_index
    device = edge_index.device

    buckets: List[List[int]] = [[] for _ in range(num_nodes)]
    for e in range(col.numel()):
        tgt = int(col[e])
        buckets[tgt].append(int(row[e]))

    kept_edges: List[torch.Tensor] = []
    added_edges: List[torch.Tensor] = []
    all_nodes = torch.arange(num_nodes, device=device)

    for tgt in range(num_nodes):
        in_srcs = buckets[tgt]
        deg = len(in_srcs)

        if deg == 0:
            continue

        keep_k = deg if keep_ratio >= 1.0 else max(1, int(round(deg * keep_ratio)))
        src_tensor = torch.tensor(in_srcs, device=device, dtype=row.dtype)
        if keep_k < deg:
            idx = torch.randperm(deg, device=device)[:keep_k]
            kept_srcs = src_tensor[idx]
        else:
            kept_srcs = src_tensor

        kept_edges.append(
            torch.stack([kept_srcs, torch.full_like(kept_srcs, tgt)], dim=0)
        )

        add_k = int(round(add_node_ratio * deg))
        if add_k <= 0:
            continue

        candidates = all_nodes
        if forbid_self:
            candidates = candidates[candidates != tgt]

        if kept_srcs.numel() > 0:
            mask = torch.ones(candidates.numel(), dtype=torch.bool, device=device)
            kept_set = set(kept_srcs.tolist())
            for idx, node in enumerate(candidates.tolist()):
                if node in kept_set:
                    mask[idx] = False
            unique_candidates = candidates[mask]
        else:
            unique_candidates = candidates

        if unique_candidates.numel() >= add_k:
            chosen = unique_candidates[torch.randperm(unique_candidates.numel(), device=device)[:add_k]]
        else:
            picks = [unique_candidates] if unique_candidates.numel() > 0 else []
            remaining = add_k - (unique_candidates.numel() if unique_candidates.numel() > 0 else 0)
            if remaining > 0 and candidates.numel() > 0:
                picks.append(
                    candidates[torch.randint(0, candidates.numel(), (remaining,), device=device)]
                )
            if not picks:
                continue
            chosen = torch.cat(picks, dim=0)

        added_edges.append(
            torch.stack([chosen, torch.full_like(chosen, tgt)], dim=0)
        )

    kept_tensor = (
        torch.cat(kept_edges, dim=1)
        if kept_edges
        else torch.empty((2, 0), dtype=edge_index.dtype, device=device)
    )
    added_tensor = (
        torch.cat(added_edges, dim=1)
        if added_edges
        else torch.empty((2, 0), dtype=edge_index.dtype, device=device)
    )
    return torch.cat([kept_tensor, added_tensor], dim=1) if added_tensor.numel() > 0 else kept_tensor


# ----------------------------
# Model
# ----------------------------

class StackedGCNWithNodeSampler(nn.Module):
    """Stacked GCN that resamples incoming neighbors once per epoch."""

    def __init__(
        self,
        in_dim: int,
        hid_dim: int,
        out_dim: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        keep_ratio: float = 0.8,
        add_node_ratio: float = 0.2,
    ) -> None:
        super().__init__()
        if num_layers < 2:
            raise ValueError("num_layers must be at least 2")

        self.dropout = dropout
        self.keep_ratio = keep_ratio
        self.add_node_ratio = add_node_ratio
        self.layers = nn.ModuleList()
        self.layers.append(GCNConv(in_dim, hid_dim))
        for _ in range(num_layers - 2):
            self.layers.append(GCNConv(hid_dim, hid_dim))
        self.layers.append(GCNConv(hid_dim, out_dim))

        self._epoch_edges: Optional[torch.Tensor] = None
        self._orig_edges: Optional[torch.Tensor] = None

    def new_epoch(self) -> None:
        self._epoch_edges = None

    def _get_edges_train(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if self._orig_edges is None:
            self._orig_edges = edge_index
        if self._epoch_edges is None:
            self._epoch_edges = sample_in_neighbors_80_20(
                self._orig_edges,
                x.size(0),
                keep_ratio=self.keep_ratio,
                add_node_ratio=self.add_node_ratio,
            )
        return self._epoch_edges

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if self.training:
            edge_index = self._get_edges_train(x, edge_index)
        for idx, conv in enumerate(self.layers):
            x = conv(x, edge_index)
            if idx < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


# ----------------------------
# Training & evaluation
# ----------------------------

def evaluate(model: nn.Module, data, mode: str = "full") -> Tuple[float, float]:
    model.eval()
    if mode == "full":
        out = model(data.x, data.edge_index)
    elif mode == "resampled":
        old_dropout = getattr(model, "dropout", None)
        try:
            if old_dropout is not None:
                model.dropout = 0.0
            model.train()
            if hasattr(model, "new_epoch"):
                model.new_epoch()
            out = model(data.x, data.edge_index)
        finally:
            model.eval()
            if old_dropout is not None:
                model.dropout = old_dropout
    else:
        raise ValueError("mode must be 'full' or 'resampled'")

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
        if hasattr(model, "new_epoch"):
            model.new_epoch()

        opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        opt.step()

        train_losses.append(float(loss.item()))
        vloss, _ = evaluate(model, data, mode="full")
        val_losses.append(vloss)

        if verbose and epoch % 50 == 0:
            print(f"  epoch {epoch:03d} | train_loss {loss.item():.4f} | val_loss {vloss:.4f}")

    _, test_full = evaluate(model, data, mode="full")
    _, test_rs = evaluate(model, data, mode="resampled")
    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "test_full": float(test_full),
        "test_resampled": float(test_rs),
    }


# ----------------------------
# Experiment driver
# ----------------------------

def load_dataset(name: str, root: str):
    name_lower = name.lower()
    if name_lower == "cora":
        dataset = Planetoid(root=root, name="Cora", transform=NormalizeFeatures())
    elif name_lower in {"cornell", "texas", "wisconsin"}:
        dataset = WebKB(root=root, name=name.capitalize(), transform=NormalizeFeatures())
    else:
        raise ValueError(f"Unsupported dataset '{name}'.")
    data = dataset[0]
    # WebKB masks are [N, 10]; collapse to first split for consistency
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
    keep: float,
    add: float,
    outdir: str,
    verbose: bool,
) -> Dict[str, Dict[str, float]]:
    data, in_dim, out_dim = load_dataset(dataset, root="./data")
    metrics: Dict[str, Dict[str, float]] = {}

    os.makedirs(outdir, exist_ok=True)
    summary_rows: List[Dict[str, float]] = []

    for depth in depths:
        print(f"\nDataset: {dataset} | Layers: {depth}")
        test_full_scores: List[float] = []
        test_rs_scores: List[float] = []
        for seed in seeds:
            print(f" Seed {seed}")
            set_seed(seed)
            model = StackedGCNWithNodeSampler(
                in_dim,
                hid_dim,
                out_dim,
                num_layers=depth,
                dropout=dropout,
                keep_ratio=keep,
                add_node_ratio=add,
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

            curve_path = os.path.join(
                outdir,
                f"{dataset.lower()}_L{depth}_seed{seed}.csv",
            )
            with open(curve_path, "w", encoding="utf-8") as fh:
                fh.write("epoch,train_loss,val_loss\n")
                for idx, (tr, vl) in enumerate(zip(history["train_losses"], history["val_losses"])):
                    fh.write(f"{idx + 1},{tr:.6f},{vl:.6f}\n")

            test_full_scores.append(history["test_full"])
            test_rs_scores.append(history["test_resampled"])

        tf_mean = float(np.mean(test_full_scores))
        tf_std = float(np.std(test_full_scores))
        tr_mean = float(np.mean(test_rs_scores))
        tr_std = float(np.std(test_rs_scores))
        summary_rows.append(
            {
                "dataset": dataset,
                "layers": depth,
                "test_full_mean": tf_mean,
                "test_full_std": tf_std,
                "test_resampled_mean": tr_mean,
                "test_resampled_std": tr_std,
            }
        )
        print(
            f" Summary L={depth}: Test@Full {tf_mean:.4f}±{tf_std:.4f} | "
            f"Test@Resampled {tr_mean:.4f}±{tr_std:.4f}"
        )

    summary_path = os.path.join(outdir, f"summary_{dataset.lower()}.csv")
    with open(summary_path, "w", encoding="utf-8") as sfh:
        sfh.write(
            "dataset,layers,test_full_mean,test_full_std,test_resampled_mean,test_resampled_std\n"
        )
        for row in summary_rows:
            sfh.write(
                f"{row['dataset']},{row['layers']},{row['test_full_mean']:.6f},{row['test_full_std']:.6f},"
                f"{row['test_resampled_mean']:.6f},{row['test_resampled_std']:.6f}\n"
            )

    agg: Dict[str, Dict[str, float]] = defaultdict(dict)
    for row in summary_rows:
        key = f"L{row['layers']}"
        agg[key]["test_full_mean"] = row["test_full_mean"]
        agg[key]["test_full_std"] = row["test_full_std"]
        agg[key]["test_resampled_mean"] = row["test_resampled_mean"]
        agg[key]["test_resampled_std"] = row["test_resampled_std"]
    return agg


# ----------------------------
# CLI
# ----------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "Compare StackedGCNWithNodeSampler on Cora vs a heterophilic dataset"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["Cora", "Cornell"],
        help="Datasets to evaluate (supports Cora, Cornell, Texas, Wisconsin).",
    )
    parser.add_argument("--depths", nargs="+", type=int, default=[2, 4, 6])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hid_dim", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--keep", type=float, default=0.8)
    parser.add_argument("--add", type=float, default=0.2)
    parser.add_argument(
        "--outdir",
        type=str,
        default="heterophily_results",
        help="Directory to store per-run curves and summaries.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print training loss every 50 epochs for the first seed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for dataset in args.datasets:
        ds_out = os.path.join(args.outdir, dataset.lower())
        agg = run_experiment(
            dataset,
            depths=args.depths,
            seeds=args.seeds,
            epochs=args.epochs,
            hid_dim=args.hid_dim,
            dropout=args.dropout,
            lr=args.lr,
            wd=args.wd,
            keep=args.keep,
            add=args.add,
            outdir=ds_out,
            verbose=args.verbose,
        )
        results[dataset] = agg

    print("\n=== Comparison summary ===")
    for dataset, rows in results.items():
        print(f"Dataset: {dataset}")
        for depth_key, metrics in rows.items():
            print(
                f" {depth_key}: Test@Full {metrics['test_full_mean']:.4f}±{metrics['test_full_std']:.4f} | "
                f"Test@Resampled {metrics['test_resampled_mean']:.4f}±{metrics['test_resampled_std']:.4f}"
            )


if __name__ == "__main__":
    main()
