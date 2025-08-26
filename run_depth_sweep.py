# run_depth_sweep.py
import argparse, csv, os, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# 复用你已有的数据加载、NormalizeFeatures、采样器与 set_seed
import gcn_node_80_20_experiment as exp

# ----------------------------
# n-layer 模型（Vanilla / Node80-20 per-epoch）
# ----------------------------
class StackedGCN(nn.Module):
    """Vanilla GCNConv 堆叠，num_layers>=2；dropout 作用于除最后一层外。"""
    def __init__(self, in_dim, hid_dim, out_dim, num_layers=2, dropout=0.5):
        super().__init__()
        assert num_layers >= 2
        self.dropout = dropout
        self.layers = nn.ModuleList()
        self.layers.append(torch_geometric_nn_GCNConv(in_dim, hid_dim))
        for _ in range(num_layers - 2):
            self.layers.append(torch_geometric_nn_GCNConv(hid_dim, hid_dim))
        self.layers.append(torch_geometric_nn_GCNConv(hid_dim, out_dim))

    def forward(self, x, edge_index):
        for li, conv in enumerate(self.layers):
            x = conv(x, edge_index)
            if li < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x

class StackedGCNWithNodeSampler(nn.Module):
    """
    与 StackedGCN 同构；区别：训练时 per-epoch 使用 80/20 入邻居采样后的 edge_index。
    评估 full/resampled 由外部 evaluate 控制；内部只提供 per-epoch 缓存。
    """
    def __init__(self, in_dim, hid_dim, out_dim, num_layers=2, dropout=0.5,
                 keep_ratio=0.8, add_node_ratio=0.2):
        super().__init__()
        assert num_layers >= 2
        self.dropout = dropout
        self.keep_ratio = keep_ratio
        self.add_node_ratio = add_node_ratio
        self.layers = nn.ModuleList()
        self.layers.append(torch_geometric_nn_GCNConv(in_dim, hid_dim))
        for _ in range(num_layers - 2):
            self.layers.append(torch_geometric_nn_GCNConv(hid_dim, hid_dim))
        self.layers.append(torch_geometric_nn_GCNConv(hid_dim, out_dim))
        self._epoch_edges = None
        self._orig_edges = None

    def new_epoch(self):
        self._epoch_edges = None

    def _get_edges_train(self, x, edge_index):
        if self._orig_edges is None:
            self._orig_edges = edge_index
        if self._epoch_edges is None:
            self._epoch_edges = exp.sample_in_neighbors_80_20(
                self._orig_edges, x.size(0), keep_ratio=self.keep_ratio, add_node_ratio=self.add_node_ratio
            )
        return self._epoch_edges

    def forward(self, x, edge_index):
        # 训练：用采样图；评估：外面会传 full-graph edge_index
        if self.training:
            edge_index = self._get_edges_train(x, edge_index)
        for li, conv in enumerate(self.layers):
            x = conv(x, edge_index)
            if li < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x

# 为了避免对用户主文件的 import 路径差异，在此安全获取 GCNConv
from torch_geometric.nn import GCNConv as torch_geometric_nn_GCNConv

# ----------------------------
# 训练 & 评估（无早停）
# ----------------------------
@torch.no_grad()
def evaluate(model, data, mode="full"):
    """
    mode = 'full'        -> 用全图评估（标准）
    mode = 'resampled'   -> 评估时也按训练策略采样一次，但关闭dropout干扰
    返回: (val_loss, val_acc, test_acc)
    """
    if mode == "full":
        model.eval()
        out = model(data.x, data.edge_index)
    elif mode == "resampled":
        # 触发采样，但屏蔽dropout
        model.eval()
        old_drop = getattr(model, "dropout", None)
        try:
            if old_drop is not None:
                model.dropout = 0.0
            model.train()
            out = model(data.x, data.edge_index)  # 这时 forward 会用采样边
        finally:
            model.eval()
            if old_drop is not None:
                model.dropout = old_drop
    else:
        raise ValueError("mode must be 'full' or 'resampled'")

    pred = out.argmax(dim=1)
    val_loss = F.cross_entropy(out[data.val_mask], data.y[data.val_mask]).item()
    val_acc = (pred[data.val_mask] == data.y[data.val_mask]).float().mean().item()
    test_acc = (pred[data.test_mask] == data.y[data.test_mask]).float().mean().item()
    return val_loss, val_acc, test_acc

def train_one_run(model, data, max_epochs=200, lr=0.01, wd=5e-4, verbose=False):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    train_losses, val_losses, val_accs = [], [], []
    for ep in range(1, max_epochs + 1):
        model.train()
        # per-epoch 重采样（仅 Node80/20 模型有）
        if hasattr(model, "new_epoch"):
            model.new_epoch()
        opt.zero_grad()
        out = model(data.x, data.edge_index)   # 训练：Vanilla=全图；Node80/20=采样图
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        opt.step()

        train_losses.append(float(loss.item()))
        vloss, vacc, _ = evaluate(model, data, mode="full")
        val_losses.append(float(vloss))
        val_accs.append(float(vacc))

        if verbose and ep % 50 == 0:
            print(f"epoch {ep:04d} | train_loss {loss.item():.4f} | val_loss {vloss:.4f} | val_acc {vacc:.4f}")

    # 训练结束后：做两种测试
    _, _, test_full = evaluate(model, data, mode="full")
    _, _, test_rs   = evaluate(model, data, mode="resampled")
    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_accs": val_accs,
        "test_full": float(test_full),
        "test_resampled": float(test_rs),
    }

# ----------------------------
# 工具
# ----------------------------
def pad_to_same_length(curves):
    T = max(len(c) for c in curves)
    out = []
    for c in curves:
        if len(c) < T:
            out.append(c + [c[-1]] * (T - len(c)))
        else:
            out.append(c)
    return np.array(out, dtype=float), T

def save_curve_csv(path, train_losses, val_losses, val_accs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss", "val_acc"])
        for i in range(len(train_losses)):
            w.writerow([i + 1, train_losses[i], val_losses[i], val_accs[i]])

def plot_val_loss_agg(outfile, agg):  # agg[(method, depth)] = {"val_losses": [list per seed]}
    plt.figure(figsize=(8, 5))
    for (method, depth), d in sorted(agg.items(), key=lambda x: x[0][1]):
        arr, T = pad_to_same_length(d["val_losses"])
        mean = arr.mean(axis=0)
        std  = arr.std(axis=0)
        epochs = np.arange(1, T + 1)
        label = f"{method}, L={depth}"
        plt.plot(epochs, mean, label=label)
        plt.fill_between(epochs, mean - std, mean + std, alpha=0.2)
    plt.xlabel("Epoch")
    plt.ylabel("Validation Loss")
    plt.title("Validation Loss (mean ± std) — depths & methods")
    plt.grid(alpha=0.3)
    plt.legend(ncol=2, fontsize=9)
    plt.tight_layout()
    plt.savefig(outfile, dpi=200)
    plt.close()

def latex_table(summary_rows):
    """
    summary_rows: list of dict with keys:
      method, depth, test_full_mean, test_full_std, test_rs_mean, test_rs_std
    """
    lines = []
    lines.append("\\begin{table}[h]")
    lines.append("  \\centering")
    lines.append("  \\caption{Cora (2/4/6/8/10 layers, hidden=16, dropout=0.5, lr=0.01, wd=5e-4). "
                 "Mean $\\pm$ std over 5 seeds; no early stopping; Test@Full and Test@Resampled.}")
    lines.append("  \\label{tab:cora_depth_sweep}")
    lines.append("  \\begin{tabular}{lcccc}")
    lines.append("    \\toprule")
    lines.append("    \\textbf{Method} & \\textbf{Layers} & \\textbf{Test@Full} & \\textbf{Test@Resampled} & \\textbf{Val Loss (last)}\\\\")
    lines.append("    \\midrule")
    for r in summary_rows:
        tf = f"{r['test_full_mean']:.4f} $\\pm$ {r['test_full_std']:.4f}"
        tr = f"{r['test_rs_mean']:.4f} $\\pm$ {r['test_rs_std']:.4f}"
        vl = f"{r['val_loss_mean_last']:.4f} $\\pm$ {r['val_loss_std_last']:.4f}"
        method = "Vanilla" if r["method"] == "vanilla" else "Node80/20 (per\\_epoch)"
        lines.append(f"    {method} & {r['depth']} & {tf} & {tr} & {vl} \\\\")
    lines.append("    \\bottomrule")
    lines.append("  \\end{tabular}")
    lines.append("\\end{table}")
    return "\n".join(lines)

# ----------------------------
# 主程序
# ----------------------------
def main():
    p = argparse.Namespace()
    parser = argparse.ArgumentParser("Depth sweep for Vanilla vs Node80/20 (per-epoch)")
    parser.add_argument("--depths", type=int, nargs="+", default=[2,4,6,8,10])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42,43,44,45,46])
    parser.add_argument("--epochs", type=int, default=200)  # mimic GCN paper: 200
    parser.add_argument("--hid_dim", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--keep", type=float, default=0.8)
    parser.add_argument("--add", type=float, default=0.2)
    parser.add_argument("--outdir", type=str, default="depth_results")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("Loading Cora...")
    dataset = exp.Planetoid(root="./data", name="Cora", transform=exp.NormalizeFeatures())
    data = dataset[0].to(torch.device("cpu"))
    in_dim, out_dim = dataset.num_features, dataset.num_classes

    methods = ["vanilla", "node8020"]
    summary = []
    agg_for_plot = {}  # {(method, depth): {"val_losses":[list per seed]}}

    for depth in args.depths:
        for method in methods:
            print(f"\n=== Method: {method} | Layers: {depth} ===")
            test_full_list, test_rs_list = [], []
            val_last_list = []

            for i, sd in enumerate(args.seeds, 1):
                print(f"Seed {sd} ({i}/{len(args.seeds)})")
                exp.set_seed(sd)

                if method == "vanilla":
                    model = StackedGCN(in_dim, args.hid_dim, out_dim, num_layers=depth, dropout=args.dropout)
                else:
                    model = StackedGCNWithNodeSampler(
                        in_dim, args.hid_dim, out_dim, num_layers=depth, dropout=args.dropout,
                        keep_ratio=args.keep, add_node_ratio=args.add
                    )
                model.to(torch.device("cpu"))

                hist = train_one_run(
                    model, data, max_epochs=args.epochs, lr=args.lr, wd=args.wd, verbose=(i==1)
                )

                # 保存每个 run 的曲线
                curve_path = os.path.join(args.outdir, f"curves_{method}_L{depth}_seed{sd}.csv")
                save_curve_csv(curve_path, hist["train_losses"], hist["val_losses"], hist["val_accs"])

                # 记录汇总
                test_full_list.append(hist["test_full"])
                test_rs_list.append(hist["test_resampled"])
                val_last_list.append(hist["val_losses"][-1])

                # 聚合用于画 Val Loss
                key = (method, depth)
                agg_for_plot.setdefault(key, {"val_losses": []})
                agg_for_plot[key]["val_losses"].append(hist["val_losses"])

            # 每个 (method, depth) 统计
            tf_mean, tf_std = float(np.mean(test_full_list)), float(np.std(test_full_list))
            tr_mean, tr_std = float(np.mean(test_rs_list)), float(np.std(test_rs_list))
            vl_mean, vl_std = float(np.mean(val_last_list)), float(np.std(val_last_list))
            summary.append({
                "method": method, "depth": depth,
                "test_full_mean": tf_mean, "test_full_std": tf_std,
                "test_rs_mean": tr_mean,   "test_rs_std": tr_std,
                "val_loss_mean_last": vl_mean, "val_loss_std_last": vl_std,
            })
            print(f"Summary L={depth} {method}: Test@Full {tf_mean:.4f}±{tf_std:.4f} | "
                  f"Test@Resampled {tr_mean:.4f}±{tr_std:.4f} | ValLoss(last) {vl_mean:.4f}±{vl_std:.4f}")

    # 保存 summary.csv
    sum_csv = os.path.join(args.outdir, "summary.csv")
    with open(sum_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method","layers","test_full_mean","test_full_std","test_resampled_mean","test_resampled_std","val_loss_last_mean","val_loss_last_std"])
        for r in summary:
            w.writerow([r["method"], r["depth"], r["test_full_mean"], r["test_full_std"],
                        r["test_rs_mean"], r["test_rs_std"], r["val_loss_mean_last"], r["val_loss_std_last"]])

    # 画 Val Loss 聚合曲线
    if not args.no_plot:
        plot_val_loss_agg(os.path.join(args.outdir, "val_loss_agg.png"), agg_for_plot)

    # 打印 LaTeX 表格
    print("\n--- LaTeX table (paste to Overleaf) ---")
    print(latex_table(summary))
    print(f"\nSaved to: {args.outdir} (curves per run, summary.csv, and val_loss_agg.png if plotting enabled)")

if __name__ == "__main__":
    main()
