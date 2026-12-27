"""Plots the test-set ablation results into results/ablations.png."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIMS = [64, 128, 384]
# Recall@10 and nDCG@10 at 64, 128 and 384 dimensions
RESULTS = {
    "pretrained": ([0.279, 0.384, 0.441], [0.233, 0.309, 0.369]),
    "in-batch negatives": ([0.310, 0.401, 0.481], [0.252, 0.333, 0.403]),
    "+ hard negatives": ([0.305, 0.412, 0.491], [0.252, 0.348, 0.420]),
    "+ hard negatives + Matryoshka": ([0.345, 0.432, 0.490], [0.285, 0.365, 0.416]),
}
STYLE = [("#8a8f98", "o", "--"), ("#4c78a8", "s", "-"), ("#f58518", "^", "-"), ("#2e8b57", "D", "-")]

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
for col, (ax, title) in enumerate(zip(axes, ["Recall@10", "nDCG@10"])):
    for (name, values), (color, marker, line) in zip(RESULTS.items(), STYLE):
        ax.plot(range(len(DIMS)), values[col], color=color, marker=marker, linestyle=line, label=name)
    ax.set_xticks(range(len(DIMS)), DIMS)
    ax.set_xlabel("Embedding dimensions")
    ax.set_title(title)
    ax.grid(alpha=0.3)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=9)
fig.suptitle("FiQA test set (648 queries, one seed)")
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(Path(__file__).parent.parent / "results" / "ablations.png", dpi=160)
