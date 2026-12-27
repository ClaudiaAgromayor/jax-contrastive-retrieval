# Optional notebook cell: add it at the end of notebook.ipynb and run it in the same session.
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

tuned = train("final", hard=True, matryoshka=True)  # the ablation loop did not keep the weights
models = {"pretrained": init_params, "fine-tuned": tuned}
q_ids = list(test_q)
chosen = [q for q in q_ids if len(test_q[q]) >= 3][:12]  # fixed rule, not picked by hand
doc_emb = {name: embed(p, D_ids, D_mask) for name, p in models.items()}
q_tok = tokenize([query_text[q] for q in q_ids], Q_LEN)
query_emb = {name: embed(p, *q_tok) for name, p in models.items()}

# 1. Latent space: each colour is one question (star) and its relevant documents (dots)
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
colors = plt.cm.tab20(np.linspace(0, 1, len(chosen)))
for ax, name in zip(axes, models):
    points = np.stack([v for q in chosen
                       for v in [query_emb[name][q_ids.index(q)], *doc_emb[name][test_q[q]]]])
    xy = TSNE(n_components=2, perplexity=8, metric="cosine", init="random", random_state=SEED).fit_transform(points)
    start = 0
    for q, color in zip(chosen, colors):
        end = start + 1 + len(test_q[q])
        for doc in xy[start + 1:end]:
            ax.plot(*zip(xy[start], doc), color=color, alpha=0.35, linewidth=1)
        ax.scatter(*xy[start + 1:end].T, color=color, s=28)
        ax.scatter(*xy[start], color=color, marker="*", s=220, edgecolor="black", linewidth=0.6)
        start = end
    ax.set_title(name)
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle("t-SNE of 12 test questions (stars) and their relevant documents")
fig.tight_layout()
fig.savefig("latent_space.png", dpi=160)
plt.show()

# 2. Measured in the full space, over all test queries: relevant vs best non-relevant document
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True, sharey=True)
for ax, name in zip(axes, models):
    scores = query_emb[name] @ doc_emb[name].T
    relevant = np.array([scores[i, test_q[q]].max() for i, q in enumerate(q_ids)])
    for i, q in enumerate(q_ids):
        scores[i, test_q[q]] = -np.inf
    other = scores.max(1)
    margin = relevant - other
    ax.hist(margin, bins=40, range=(-0.5, 0.5), color="#2e8b57")
    ax.axvline(0, color="black", linewidth=1)
    ax.set_title(f"{name}: relevant document ranked first for {np.mean(margin > 0):.0%} of queries")
    ax.set_xlabel("cosine(best relevant) - cosine(best non-relevant)")
fig.tight_layout()
fig.savefig("margin.png", dpi=160)
plt.show()
