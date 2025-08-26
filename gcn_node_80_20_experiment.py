# gcn_node_80_20_experiment.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.nn import GCNConv

# ----------------------------
# Utilities
# ----------------------------
def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

# ----------------------------
# Sampler: per-node 80/20 (IN-neighbors)
#  - keep 80% of original IN-neighbors for every target node
#  - then add 20% *nodes* (random from whole graph) as extra IN-neighbors
#  - no coalesce / no undirected; duplicates allowed; no self-edge added here
# ----------------------------
def sample_in_neighbors_80_20(edge_index, num_nodes, keep_ratio=0.8, add_node_ratio=0.2,
                              forbid_self=True):
    """
    Per-target-node IN-neighbor sampling (no undirected/coalesce):
      - For each target node i:
          keep ~ keep_ratio of its ORIGINAL IN-neighbors
          then add ~ add_node_ratio * (original_in_degree(i)) extra IN-neighbors
        Extra neighbors are sampled from all nodes, excluding (optionally) self
        and (preferably) existing kept neighbors to avoid duplicates; if the
        candidate pool is smaller than needed, fall back to sampling with replacement.
    Args:
        edge_index: LongTensor [2, E], (row=src, col=tgt)
        num_nodes : int
        keep_ratio: float in [0,1]
        add_node_ratio: float in [0,1]
        forbid_self: bool, if True, do not add self-edges here
    Returns:
        sampled_edge_index: LongTensor [2, E']
    """
    row, col = edge_index
    device = edge_index.device

    # 预先把每个 target 的入邻居索引分桶（Cora 规模小，for 循环足够）
    in_lists = [[] for _ in range(num_nodes)]
    for e in range(col.numel()):
        tgt = int(col[e])
        in_lists[tgt].append(int(row[e]))

    kept_edges = []
    added_edges = []

    all_nodes = torch.arange(num_nodes, device=device)

    for tgt in range(num_nodes):
        in_srcs = in_lists[tgt]
        deg_orig = len(in_srcs)

        # ---- 0 入度：只能通过“新增”来连入 ----
        if deg_orig == 0:
            num_add = int(round(add_node_ratio * 0))
            if num_add > 0:
                cand = all_nodes
                if forbid_self:
                    cand = cand[cand != tgt]
                if cand.numel() > 0:
                    # 有放回采样
                    pick = cand[torch.randint(0, cand.numel(), (num_add,), device=device)]
                    tgts = torch.full_like(pick, tgt)
                    added_edges.append(torch.stack([pick, tgts], dim=0))
            continue

        # ---- 1) 保留 ~80% 原始入邻居 ----
        k_keep = deg_orig if keep_ratio >= 1.0 else max(1, int(round(deg_orig * keep_ratio)))
        in_srcs_tensor = torch.tensor(in_srcs, device=device, dtype=row.dtype)
        if k_keep < deg_orig:
            perm = torch.randperm(deg_orig, device=device)[:k_keep]
            kept_srcs = in_srcs_tensor[perm]
        else:
            kept_srcs = in_srcs_tensor

        kept_tgts = torch.full_like(kept_srcs, tgt)
        kept_edges.append(torch.stack([kept_srcs, kept_tgts], dim=0))

        # ---- 2) 新增 ~20% * 原始入度 的额外入邻居 ----
        num_add = int(round(add_node_ratio * deg_orig))
        if num_add <= 0:
            continue

        # 候选池：全体节点，剔除（可选）self 和（尽量）已保留的 src，避免重复
        # 若候选池不足，再用“有放回”补齐
        cand = all_nodes
        if forbid_self:
            cand = cand[cand != tgt]

        # 剔除已保留的 src（无放回优先，尽量减少重复）
        if cand.numel() > 0 and kept_srcs.numel() > 0:
            # 用布尔掩码剔除 kept_srcs
            # （注意：这里是 O(N) 但 Cora 规模很小，足够了）
            mask = torch.ones(cand.numel(), dtype=torch.bool, device=device)
            # 为了效率，构建一个 set 再映射（Cora小，直接循环也可）
            kept_set = set(kept_srcs.tolist())
            for idx in range(cand.numel()):
                if int(cand[idx]) in kept_set:
                    mask[idx] = False
            cand_uniq = cand[mask]
        else:
            cand_uniq = cand

        if cand_uniq.numel() >= num_add:
            # 无放回抽样（优先）
            perm = torch.randperm(cand_uniq.numel(), device=device)[:num_add]
            add_srcs = cand_uniq[perm]
        else:
            # 候选不足：先把 cand_uniq 全拿了，剩余部分用 cand 有放回补齐
            picks = []
            if cand_uniq.numel() > 0:
                picks.append(cand_uniq)
            remain = num_add - (cand_uniq.numel() if cand_uniq.numel() > 0 else 0)
            if remain > 0 and cand.numel() > 0:
                picks.append(cand[torch.randint(0, cand.numel(), (remain,), device=device)])
            if len(picks) == 0:
                continue
            add_srcs = torch.cat(picks, dim=0)

        add_tgts = torch.full_like(add_srcs, tgt)
        added_edges.append(torch.stack([add_srcs, add_tgts], dim=0))

    # 拼接输出（不做对称化、不去重）
    kept = torch.cat(kept_edges, dim=1) if len(kept_edges) > 0 else torch.empty(
        (2, 0), dtype=edge_index.dtype, device=device
    )
    added = torch.cat(added_edges, dim=1) if len(added_edges) > 0 else torch.empty(
        (2, 0), dtype=edge_index.dtype, device=device
    )
    sampled = torch.cat([kept, added], dim=1) if added.numel() > 0 else kept
    return sampled

# ----------------------------
# Models
# ----------------------------
class VanillaGCN(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hid_dim, cached=False)
        self.conv2 = GCNConv(hid_dim, out_dim, cached=False)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x

class GCNWithNodeSampler(nn.Module):
    """
    与 Vanilla 完全同构（2层 GCNConv），区别仅在于 forward 时使用采样过的 edge_index（训练期）。
    """
    def __init__(self, in_dim, hid_dim, out_dim, dropout=0.5,
                 resample_scope='per_epoch', keep_ratio=0.8, add_node_ratio=0.2):
        super().__init__()
        assert resample_scope in ['per_epoch', 'per_layer']
        self.conv1 = GCNConv(in_dim, hid_dim, cached=False)
        self.conv2 = GCNConv(hid_dim, out_dim, cached=False)
        self.dropout = dropout

        self.resample_scope = resample_scope
        self.keep_ratio = keep_ratio
        self.add_node_ratio = add_node_ratio

        self._epoch_edges = None  # for per_epoch
        self._orig_edge_index = None

    def new_epoch(self):
        if self.resample_scope == 'per_epoch':
            self._epoch_edges = None

    def _maybe_sample(self, x, edge_index):
        if self._orig_edge_index is None:
            self._orig_edge_index = edge_index

        if not self.training:
            # 评估阶段：用全图（论文对齐）
            return self._orig_edge_index

        if self.resample_scope == 'per_epoch':
            if self._epoch_edges is None:
                self._epoch_edges = sample_in_neighbors_80_20(
                    edge_index, x.size(0), self.keep_ratio, self.add_node_ratio
                )
            return self._epoch_edges

        # per_layer 的采样在每一层前向各自做
        return edge_index

    def forward(self, x, edge_index):
        edge_index1 = self._maybe_sample(x, edge_index)
        if self.resample_scope == 'per_layer' and self.training:
            edge_index1 = sample_in_neighbors_80_20(
                edge_index, x.size(0), self.keep_ratio, self.add_node_ratio
            )

        x = self.conv1(x, edge_index1)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        edge_index2 = self._maybe_sample(x, edge_index)
        if self.resample_scope == 'per_layer' and self.training:
            edge_index2 = sample_in_neighbors_80_20(
                edge_index, x.size(0), self.keep_ratio, self.add_node_ratio
            )

        x = self.conv2(x, edge_index2)
        return x

# ----------------------------
# Train / Eval (val loss early stopping = 10)
# ----------------------------
@torch.no_grad()
def evaluate(model, data, use_full_graph=True):
    model.eval()
    if use_full_graph:
        out = model(data.x, data.edge_index)
    else:
        # 评估时按“训练策略采样”的版本（给 Step-3 准备）
        was_training = model.training
        model.train()  # 临时设为训练态以触发采样，再立刻 eval 不回传梯度
        out = model(data.x, data.edge_index)
        model.eval()
        if was_training:
            pass
    pred = out.argmax(dim=1)
    acc = (pred[data.test_mask] == data.y[data.test_mask]).float().mean().item()
    val_loss = F.cross_entropy(out[data.val_mask], data.y[data.val_mask]).item()
    val_acc = (pred[data.val_mask] == data.y[data.val_mask]).float().mean().item()
    return val_loss, val_acc, acc

def train_one_run(model, data, max_epochs=1000, patience=10, lr=0.01, wd=5e-4, verbose=False):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best_state, best_val_loss, patience_cnt = None, float('inf'), 0
    for ep in range(1, max_epochs+1):
        model.train()
        if hasattr(model, 'new_epoch'):
            model.new_epoch()
        opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        opt.step()

        # val (full graph)
        val_loss, val_acc, _ = evaluate(model, data, use_full_graph=True)

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1

        if verbose and ep % 50 == 0:
            print(f'epoch {ep:04d} | train_loss {loss.item():.4f} | val_loss {val_loss:.4f} | val_acc {val_acc:.4f}')

        if patience_cnt >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Final eval
    val_loss, val_acc, test_acc_full = evaluate(model, data, use_full_graph=True)
    _, _, test_acc_resampled = evaluate(model, data, use_full_graph=False)
    return val_loss, val_acc, test_acc_full, test_acc_resampled

# ----------------------------
# Main experiment (Step-1: vanilla vs per_epoch)
# ----------------------------
def main():
    print('Loading Cora...')
    dataset = Planetoid(root='./data', name='Cora', transform=NormalizeFeatures())
    data = dataset[0]
    device = torch.device('cpu')
    data = data.to(device)

    in_dim, out_dim = dataset.num_features, dataset.num_classes

    # 论文对齐配置
    hid_dim = 16
    dropout = 0.5
    lr = 0.01
    wd = 5e-4
    patience = 10
    max_epochs = 1000
    seeds = [42, 43, 44, 45, 46]

    # 采样参数（节点级 80/20，按入邻居）
    keep_ratio = 0.8
    add_node_ratio = 0.2

    results = {
        'vanilla': [],
        'node80_20_per_epoch': [],
        # 先不跑 per_layer，等 Step-2 再加
    }

    for run, seed in enumerate(seeds, 1):
        print(f'\nRun {run}/{len(seeds)} (seed={seed})')
        set_seed(seed)

        # Vanilla
        vanilla = VanillaGCN(in_dim, hid_dim, out_dim, dropout=dropout).to(device)
        v_val_loss, v_val_acc, v_test_full, v_test_rs = train_one_run(
            vanilla, data, max_epochs=max_epochs, patience=patience, lr=lr, wd=wd, verbose=(run==1)
        )
        results['vanilla'].append((v_val_loss, v_val_acc, v_test_full, v_test_rs))
        print(f'  Vanilla   | val_loss {v_val_loss:.4f} | val_acc {v_val_acc:.4f} | test@full {v_test_full:.4f} | test@resampled {v_test_rs:.4f}')

        # Node 80/20 (per_epoch)
        node8020 = GCNWithNodeSampler(
            in_dim, hid_dim, out_dim, dropout=dropout,
            resample_scope='per_epoch', keep_ratio=keep_ratio, add_node_ratio=add_node_ratio
        ).to(device)
        n_val_loss, n_val_acc, n_test_full, n_test_rs = train_one_run(
            node8020, data, max_epochs=max_epochs, patience=patience, lr=lr, wd=wd, verbose=(run==1)
        )
        results['node80_20_per_epoch'].append((n_val_loss, n_val_acc, n_test_full, n_test_rs))
        print(f'  Node80/20 | val_loss {n_val_loss:.4f} | val_acc {n_val_acc:.4f} | test@full {n_test_full:.4f} | test@resampled {n_test_rs:.4f}')

    # 汇总
    def mean_std(xs): 
        arr = np.array(xs, dtype=float)
        return float(arr.mean()), float(arr.std())

    print('\n=== SUMMARY (5 runs) ===')
    for name, rows in results.items():
        vloss = [r[0] for r in rows]
        vacc  = [r[1] for r in rows]
        tfull = [r[2] for r in rows]
        trs   = [r[3] for r in rows]
        mvl, svl = mean_std(vloss)
        mva, sva = mean_std(vacc)
        mtf, stf = mean_std(tfull)
        mrs, srs = mean_std(trs)
        print(f'{name:18s} | val_loss {mvl:.4f}±{svl:.4f} | val_acc {mva:.4f}±{sva:.4f} | test@full {mtf:.4f}±{stf:.4f} | test@resampled {mrs:.4f}±{srs:.4f}')

if __name__ == "__main__":
    main()
