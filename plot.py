import matplotlib.pyplot as plt

layers = [2, 4, 6]

# 随机采样 80_20 的结果 (之前你给的)
cora_full = [0.73, 0.62, 0.35]
cora_full_err = [0.02, 0.03, 0.02]
cora_resampled = [0.72, 0.59, 0.33]
cora_resampled_err = [0.01, 0.04, 0.03]

cornell_full = [0.41, 0.38, 0.42]
cornell_full_err = [0.01, 0.02, 0.01]
cornell_resampled = [0.39, 0.36, 0.42]
cornell_resampled_err = [0.02, 0.01, 0.01]

# Vanilla GCN (你刚提供的数值)
cora_vanilla = [0.7980, 0.6613, 0.3597]
cora_vanilla_err = [0.0037, 0.0823, 0.1632]

cornell_vanilla = [0.4054, 0.3874, 0.3964]
cornell_vanilla_err = [0.0221, 0.0127, 0.0127]

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

# ---- Cora ----
axes[0].errorbar(layers, cora_full, yerr=cora_full_err,
                 fmt='o-', color='tab:blue', label="Test@Full (80/20)", capsize=4)
axes[0].errorbar(layers, cora_resampled, yerr=cora_resampled_err,
                 fmt='s-', color='tab:orange', label="Test@Resampled (80/20)", capsize=4)
axes[0].errorbar(layers, cora_vanilla, yerr=cora_vanilla_err,
                 fmt='^-', color='tab:green', label="Vanilla GCN", capsize=4)
axes[0].set_title("Cora")
axes[0].set_xlabel("Layers")
axes[0].set_ylabel("Accuracy")
axes[0].set_ylim(0.2, 1.0)
axes[0].legend()

# ---- Cornell ----
axes[1].errorbar(layers, cornell_full, yerr=cornell_full_err,
                 fmt='o-', color='tab:blue', label="Test@Full (80/20)", capsize=4)
axes[1].errorbar(layers, cornell_resampled, yerr=cornell_resampled_err,
                 fmt='s-', color='tab:orange', label="Test@Resampled (80/20)", capsize=4)
axes[1].errorbar(layers, cornell_vanilla, yerr=cornell_vanilla_err,
                 fmt='^-', color='tab:green', label="Vanilla GCN", capsize=4)
axes[1].set_title("Cornell")
axes[1].set_xlabel("Layers")
axes[1].set_ylim(0.2, 1.0)
axes[1].legend()

plt.tight_layout()
plt.show()