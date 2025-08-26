# track_loss_runner.py
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

import gcn_node_80_20_experiment as exp  # 复用你的代码：数据、模型、采样器、set_seed

def build_model(model_name, in_dim, hid_dim, out_dim, dropout, scope, keep_ratio, add_ratio, device):
    if model_name == "vanilla":
        model = exp.VanillaGCN(in_dim, hid_dim, out_dim, dropout=dropout).to(device)
    elif model_name == "node8020":
        model = exp.GCNWithNodeSampler(
            in_dim, hid_dim, out_dim, dropout=dropout,
            resample_scope=scope, keep_ratio=keep_ratio, add_node_ratio=add_ratio
        ).to(device)
    else:
        raise ValueError(f"Unknown model_name={model_name}")
    return model

@torch.no_grad()
def eval_val_loss_acc(model, data):
    model.eval()
    out = model(data.x, data.edge_index)
    val_loss = F.cross_entropy(out[data.val_mask], data.y[data.val_mask]).item()
    pred = out.argmax(dim=1)
    val_acc = (pred[data.val_mask] == data.y[data.val_mask]).float().mean().item()
    return val_loss, val_acc

def train_with_loss_curve(model, data, max_epochs=1000, patience=10, lr=0.01, wd=5e-4, verbose=False):
    """和原来的训练几乎一致，但记录每个 epoch 的 train_loss，并返回 loss 曲线。"""
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best_state, best_val_loss, patience_cnt = None, float('inf'), 0
    train_losses = []
    val_losses = []
    val_accs = []

    for ep in range(1, max_epochs + 1):
        model.train()
        if hasattr(model, 'new_epoch'):
            model.new_epoch()

        opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        opt.step()

        train_losses.append(float(loss.item()))
        vloss, vacc = eval_val_loss_acc(model, data)
        val_losses.append(float(vloss))
        val_accs.append(float(vacc))

        if vloss < best_val_loss - 1e-6:
            best_val_loss = vloss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1

        if verbose and ep % 50 == 0:
            print(f'epoch {ep:04d} | train_loss {loss.item():.4f} | val_loss {vloss:.4f} | val_acc {vacc:.4f}')

        if patience_cnt >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_accs": val_accs,
        "best_val_loss": best_val_loss,
        "epochs": len(train_losses),
    }

def pad_to_same_length(curves, fill="last"):
    max_len = max(len(c) for c in curves)
    out = []
    for c in curves:
        if len(c) == max_len:
            out.append(c)
        else:
            if fill == "last":
                pad_val = c[-1]
            else:
                pad_val = 0.0
            out.append(c + [pad_val] * (max_len - len(c)))
    return out

def save_csv(path, seeds, train_curves, val_curves):
    # 行：epoch；列：seed_train / seed_val
    max_len = max(len(c) for c in train_curves + val_curves)
    header = ["epoch"] + [f"train_seed{sd}" for sd in seeds] + [f"val_seed{sd}" for sd in seeds]
    rows = []
    for i in range(max_len):
        row = [i + 1]
        for c in train_curves:
            row.append(c[i] if i < len(c) else c[-1])
        for c in val_curves:
            row.append(c[i] if i < len(c) else c[-1])
        rows.append(row)

    import csv
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

def main():
    parser = argparse.ArgumentParser(description="Track training loss curves for GCN / Node80-20")
    parser.add_argument("--model", choices=["vanilla", "node8020"], default="vanilla")
    parser.add_argument("--scope", choices=["per_epoch", "per_layer"], default="per_epoch")
    parser.add_argument("--keep", type=float, default=0.8, help="keep_ratio for original IN-neighbors")
    parser.add_argument("--add", type=float, default=0.2, help="add_node_ratio relative to original indegree")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--max_epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--hid_dim", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--outfile", type=str, default=None)
    args = parser.parse_args()

    print("Loading Cora...")
    dataset = exp.Planetoid(root="./data", name="Cora", transform=exp.NormalizeFeatures())
    data = dataset[0].to(torch.device("cpu"))

    in_dim, out_dim = dataset.num_features, dataset.num_classes

    train_curves = []
    val_curves = []
    seeds = args.seeds

    for i, sd in enumerate(seeds, 1):
        print(f"\nSeed {sd} ({i}/{len(seeds)}) | model={args.model} | scope={args.scope}")
        exp.set_seed(sd)
        model = build_model(args.model, in_dim, args.hid_dim, out_dim, args.dropout,
                            args.scope, args.keep, args.add, device=torch.device("cpu"))
        history = train_with_loss_curve(
            model, data,
            max_epochs=args.max_epochs, patience=args.patience,
            lr=args.lr, wd=args.wd, verbose=(i == 1)
        )
        train_curves.append(history["train_losses"])
        val_curves.append(history["val_losses"])
        print(f"  epochs={history['epochs']}, best_val_loss={history['best_val_loss']:.4f}")

    # 对齐长度（用最后值填充）
    train_curves_padded = pad_to_same_length(train_curves, fill="last")
    val_curves_padded = pad_to_same_length(val_curves, fill="last")
    train_arr = np.array(train_curves_padded, dtype=float)  # shape: [runs, T]
    val_arr = np.array(val_curves_padded, dtype=float)

    # 均值/方差
    train_mean = train_arr.mean(axis=0)
    train_std  = train_arr.std(axis=0)
    val_mean   = val_arr.mean(axis=0)
    val_std    = val_arr.std(axis=0)

    # 画图（两张图：Train Loss，Val Loss）
    tag = f"{args.model}_{args.scope}" if args.model == "node8020" else "vanilla"
    png_train = f"loss_curves_{tag}_train.png"
    png_val   = f"loss_curves_{tag}_val.png"

    # 训练损失
    plt.figure(figsize=(7,4))
    epochs = np.arange(1, len(train_mean) + 1)
    plt.plot(epochs, train_mean, label="Train Loss (mean)")
    plt.fill_between(epochs, train_mean - train_std, train_mean + train_std, alpha=0.2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Training Loss — {tag}")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(png_train, dpi=200)
    plt.close()

    # 验证损失
    plt.figure(figsize=(7,4))
    epochs = np.arange(1, len(val_mean) + 1)
    plt.plot(epochs, val_mean, label="Val Loss (mean)")
    plt.fill_between(epochs, val_mean - val_std, val_mean + val_std, alpha=0.2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Validation Loss — {tag}")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(png_val, dpi=200)
    plt.close()

    # 存 CSV
    csv_path = f"loss_curves_{tag}.csv" if args.outfile is None else args.outfile
    save_csv(csv_path, seeds, train_curves, val_curves)

    print(f"\nSaved: {png_train}, {png_val}, {csv_path}")

if __name__ == "__main__":
    main()
