GCN Node Sampling Experiments

This repository contains PyTorch Geometric implementations and experiments for Graph Convolutional Networks (GCNs) with node-level neighbor sampling (80/20 strategy).

We reproduce the Vanilla GCN setup from Kipf & Welling (2017), and compare it against our variant where each node keeps 80% of its original in-neighbors and replaces 20% with random nodes.

📂 Repository Structure

gcn_node_80_20_experiment.py – Main experiment script comparing Vanilla GCN and Node80/20 variant.

track_loss_runner.py – Utility for logging training/validation loss across epochs.

run_depth_sweep.py – Sweeps GCN depth (2, 4, 6, 8, 10 layers) for both Vanilla and Node80/20 models.

⚙️ Requirements

Python 3.8+

PyTorch

PyTorch Geometric

NumPy

Matplotlib (for visualization)

Install dependencies:

pip install torch torchvision torchaudio
pip install torch-geometric
pip install matplotlib numpy

🚀 Running Experiments
1. Vanilla vs Node80/20 (2-layer GCN)
python gcn_node_80_20_experiment.py


This will:

Train Vanilla GCN (2 layers, 16 hidden dim, dropout 0.5, lr=0.01, wd=5e-4).

Train Node80/20 variant under the same config.

Run 5 seeds and summarize mean ± std for validation loss, validation acc, test acc (full graph), and test acc (resampled).

2. Depth Sweep (2, 4, 6, 8, 10 layers)
python run_depth_sweep.py


This will:

Run both Vanilla and Node80/20 across different depths.

Record validation loss/accuracy and test performance.

Optionally produce plots and LaTeX tables for Overleaf.

3. Track Loss Curves

To log training loss curves:

python track_loss_runner.py


This produces epoch-wise curves for train loss, val loss, and val accuracy.

📊 Results

Vanilla GCN reproduces reported results on Cora (~80% test acc).

Node80/20 sampling shows similar or slightly higher accuracy on full graph evaluation, but significantly worse under resampled evaluation.

Example (Cora, 2 layers, 5 runs):

Model	Val Acc	Test@Full	Test@Resampled
Vanilla (2L)	78.6%	80.6%	73.9%
Node80/20 (2L)	78.9%	81.1%	65.4%
📌 Notes

Node80/20 sampling:

For each target node, keep ~80% of original in-neighbors.

Replace ~20% with random nodes sampled from the graph (excluding self).

No undirected symmetrization, no coalescing, duplicates allowed.

Evaluation:

Test@Full = evaluate on original graph.

Test@Resampled = evaluate with the same sampling strategy as training.
