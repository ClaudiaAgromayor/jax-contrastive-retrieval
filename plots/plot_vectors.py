"""Plots results/vector_forms.json (written by src/compare_vectors.py) into results/vector_forms.png."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).parent.parent / "results"
INK, MUTED, GRID, BASE, ACCENT = "#1a1a19", "#6b6a63", "#e6e5e0", "#a9a89f", "#2a78d6"
HIGHLIGHT = "binary + int8 rescoring"
LABELS = {
    "multi-vector rerank": "Multi-vector rerank",
    "dense float32 (384)": "Dense float32, 384d",
    "int8 (384)": "int8, 384d",
    "binary + int8 rescoring": "Binary + int8 rescoring",
    "hybrid dense + BM25": "Hybrid dense + BM25",
    "binary, 1 bit (384)": "Binary (1 bit), 384d",
    "dense float32 (64)": "Dense float32, 64d",
    "sparse BM25": "Sparse BM25",
}

results = json.loads((RESULTS_DIR / "vector_forms.json").read_text())
names = sorted(LABELS, key=lambda n: (results[n]["recall@10"], -results[n]["bytes_per_doc"]))
rows = range(len(names))
recall = [results[n]["recall@10"] for n in names]
size = [results[n]["bytes_per_doc"] for n in names]
colors = [ACCENT if n == HIGHLIGHT else BASE for n in names]

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "text.color": INK})
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5), sharey=True, gridspec_kw={"wspace": 0.08})
fig.patch.set_facecolor("white")

left.barh(rows, recall, height=0.6, color=colors)
for y, value in zip(rows, recall):
    left.text(value + 0.008, y, f"{value:.3f}", va="center", fontsize=10)
left.set_xlim(0, 0.58)
left.set_yticks(rows, [LABELS[n] for n in names], fontsize=10.5)
left.set_title("Recall@10  (higher is better)", loc="left", fontsize=11, color=MUTED)

right.hlines(rows, 20, size, color=GRID, linewidth=1.5)
right.scatter(size, rows, s=70, color=colors, zorder=3)
for y, name, value in zip(rows, names, size):
    note = "  (+384 on disk)" if name == HIGHLIGHT else ""
    right.text(value * 1.35, y, f"{value:,} B{note}", va="center", fontsize=10,
               bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
right.set_xscale("log")
right.set_xlim(20, 4e6)
right.set_title("Bytes per document, log scale  (lower is better)", loc="left", fontsize=11, color=MUTED)

for ax in (left, right):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks([])
    ax.minorticks_off()
for tick, name in zip(left.get_yticklabels(), names):
    tick.set_fontweight("bold" if name == HIGHLIGHT else "normal")

fig.text(0.02, 0.945, "A 32× smaller search index keeps almost all the retrieval quality",
         fontsize=15, fontweight="bold")
fig.text(0.02, 0.9, "FiQA test set, 648 queries, 57,638 documents, one seed. Same fine-tuned encoder (BM25 uses none).",
         fontsize=10, color=MUTED)
fig.subplots_adjust(left=0.22, right=0.98, top=0.82, bottom=0.03)
fig.savefig(RESULTS_DIR / "vector_forms.png", dpi=200)
