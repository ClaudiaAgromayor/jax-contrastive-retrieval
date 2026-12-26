# %% [markdown]
# # Fine-tuning a text embedding model in JAX
# Contrastive fine-tuning of all-MiniLM-L6-v2 for financial question retrieval (BeIR/FiQA),
# with hard-negative mining, a Matryoshka loss for compact embeddings, and an ablation table.
#
# Kaggle settings: Accelerator = **GPU T4 x2**, Internet = **On**. Then "Save Version" > "Save & Run All".

# %%
import json, random, time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file
from transformers import AutoTokenizer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SEED, BATCH, EPOCHS, LR, TEMP = 0, 64, 2, 2e-5, 0.05
Q_LEN, D_LEN = 64, 256
DIMS = (384, 128, 64)  # full and truncated embedding sizes
N_LAYERS, N_HEADS = 6, 12

print(jax.devices())
assert jax.default_backend() == "gpu", "Turn on the GPU in the Kaggle session settings"

# %% [markdown]
# ## Data

# %%
corpus = load_dataset("BeIR/fiqa", "corpus", split="corpus")
queries = load_dataset("BeIR/fiqa", "queries", split="queries")
doc_ids = [str(x) for x in corpus["_id"]]
doc_texts = [f"{t} {x}".strip() for t, x in zip(corpus["title"], corpus["text"])]
doc_row = {d: i for i, d in enumerate(doc_ids)}
query_text = {str(i): t for i, t in zip(queries["_id"], queries["text"])}


def qrels(split):
    out = {}
    for r in load_dataset("BeIR/fiqa-qrels", split=split):
        if r["score"] > 0:
            out.setdefault(str(r["query-id"]), []).append(doc_row[str(r["corpus-id"])])
    return out


train_q, dev_q, test_q = qrels("train"), qrels("validation"), qrels("test")
pairs = [(q, d) for q, ds in train_q.items() for d in ds]
print(f"{len(doc_texts)} docs, {len(train_q)} train / {len(dev_q)} dev / {len(test_q)} test queries, {len(pairs)} pairs")

tok = AutoTokenizer.from_pretrained(MODEL)


def tokenize(texts, length):
    e = tok(texts, padding="max_length", truncation=True, max_length=length, return_tensors="np")
    return e["input_ids"].astype(np.int32), e["attention_mask"].astype(np.int32)


D_ids, D_mask = tokenize(doc_texts, D_LEN)

# %% [markdown]
# ## BERT encoder written in JAX
# Weights are read straight from the Hugging Face checkpoint. Dropout is not used.

# %%
weights = load_file(hf_hub_download(MODEL, "model.safetensors"))
init_params = {k: jnp.asarray(v, jnp.float32) for k, v in weights.items()
               if v.dtype.kind == "f" and not k.startswith("pooler")}


def linear(p, name, x):
    return x @ p[name + ".weight"].T + p[name + ".bias"]


def layer_norm(p, name, x):
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / jnp.sqrt(var + 1e-12) * p[name + ".weight"] + p[name + ".bias"]


def encode(p, ids, mask):
    """Mean-pooled, L2-normalised sentence embeddings."""
    batch, length = ids.shape
    x = (p["embeddings.word_embeddings.weight"][ids]
         + p["embeddings.position_embeddings.weight"][:length]
         + p["embeddings.token_type_embeddings.weight"][0])
    x = layer_norm(p, "embeddings.LayerNorm", x)
    bias = jnp.where(mask[:, None, None, :] > 0, 0.0, -1e9)
    for i in range(N_LAYERS):
        pre = f"encoder.layer.{i}."

        def heads(name):
            y = linear(p, pre + "attention.self." + name, x)
            return y.reshape(batch, length, N_HEADS, -1).transpose(0, 2, 1, 3)

        q, k, v = heads("query"), heads("key"), heads("value")
        att = jax.nn.softmax(q @ k.transpose(0, 1, 3, 2) / jnp.sqrt(q.shape[-1]) + bias, axis=-1)
        ctx = (att @ v).transpose(0, 2, 1, 3).reshape(batch, length, -1)
        x = layer_norm(p, pre + "attention.output.LayerNorm", x + linear(p, pre + "attention.output.dense", ctx))
        h = jax.nn.gelu(linear(p, pre + "intermediate.dense", x), approximate=False)
        x = layer_norm(p, pre + "output.LayerNorm", x + linear(p, pre + "output.dense", h))
    emb = (x * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
    return emb / jnp.linalg.norm(emb, axis=-1, keepdims=True)


encode_jit = jax.jit(encode)

# %% [markdown]
# Sanity check: the JAX encoder must give the same embeddings as the reference PyTorch model.

# %%
import torch
from transformers import AutoModel

sample = ["What is a good way to save for retirement?", "Stocks fell."]
ids, mask = tokenize(sample, Q_LEN)
with torch.no_grad():
    hidden = AutoModel.from_pretrained(MODEL).eval()(
        input_ids=torch.tensor(ids).long(), attention_mask=torch.tensor(mask).long()).last_hidden_state.numpy()
ref = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
ref /= np.linalg.norm(ref, axis=-1, keepdims=True)
cos = (np.asarray(encode_jit(init_params, ids, mask)) * ref).sum(-1)
print("cosine with PyTorch:", cos)
assert (cos > 0.999).all(), "JAX encoder does not match the reference"

# %% [markdown]
# ## Evaluation

# %%
def embed(p, ids, mask, size=256):
    out = []
    for s in range(0, len(ids), size):
        i, m = ids[s:s + size], mask[s:s + size]
        n = len(i)
        if n < size:  # fixed shape, so jit compiles only once
            i = np.pad(i, ((0, size - n), (0, 0)))
            m = np.pad(m, ((0, size - n), (0, 0)), constant_values=1)
        out.append(np.asarray(encode_jit(p, i, m))[:n])
    return np.concatenate(out)


def truncate(e, dim):
    e = e[:, :dim]
    return e / np.linalg.norm(e, axis=-1, keepdims=True)


@partial(jax.jit, static_argnames="k")
def topk(q, d, k):
    return jax.lax.top_k(q @ d.T, k)[1]


def retrieve(p, q_ids, d_emb, dim, k):
    ids, mask = tokenize([query_text[q] for q in q_ids], Q_LEN)
    q = truncate(embed(p, ids, mask), dim)
    d = jnp.asarray(truncate(d_emb, dim))
    return np.concatenate([np.asarray(topk(q[s:s + 256], d, k)) for s in range(0, len(q), 256)])


def metrics(ranked, q_ids, rel):
    recall, mrr, ndcg = [], [], []
    for row, q in zip(ranked, q_ids):
        gold = set(rel[q])
        hits = [1.0 if d in gold else 0.0 for d in row[:10]]
        recall.append(sum(hits) / len(gold))
        mrr.append(next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0))
        dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
        ndcg.append(dcg / sum(1 / np.log2(i + 2) for i in range(min(len(gold), 10))))
    return {"recall@10": float(np.mean(recall)), "mrr@10": float(np.mean(mrr)), "ndcg@10": float(np.mean(ndcg))}


def evaluate(p, rel):
    d_emb = embed(p, D_ids, D_mask)
    q_ids = list(rel)
    return {dim: metrics(retrieve(p, q_ids, d_emb, dim, 10), q_ids, rel) for dim in DIMS}

# %% [markdown]
# ## Training
# InfoNCE with in-batch negatives. Optional extras: one mined hard negative per query, and a
# Matryoshka loss (same objective on truncated embeddings).

# %%
def mine_hard_negatives(p):
    """For each train query, documents the model ranks high but that are not labelled relevant.
    The first 5 are skipped, since many of them are unlabelled positives."""
    q_ids = list(train_q)
    ranked = retrieve(p, q_ids, embed(p, D_ids, D_mask), DIMS[0], 50)
    return {q: [int(d) for d in row[5:] if int(d) not in set(train_q[q])] for q, row in zip(q_ids, ranked)}


def loss_fn(p, q_ids, q_mask, d_ids, d_mask, same, dims):
    q = encode(p, q_ids, q_mask)
    d = encode(p, d_ids, d_mask)  # positives first, then hard negatives
    loss = 0.0
    for dim in dims:
        a = q[:, :dim] / jnp.linalg.norm(q[:, :dim], axis=-1, keepdims=True)
        b = d[:, :dim] / jnp.linalg.norm(d[:, :dim], axis=-1, keepdims=True)
        logits = jnp.where(same, -1e9, a @ b.T / TEMP)  # hide false negatives
        loss += optax.softmax_cross_entropy_with_integer_labels(logits, jnp.arange(len(a))).mean()
    return loss / len(dims)


def train(name, hard=False, matryoshka=False):
    rng = random.Random(SEED)
    dims = DIMS if matryoshka else DIMS[:1]
    steps = len(pairs) // BATCH
    schedule = optax.warmup_cosine_decay_schedule(0.0, LR, steps // 10, steps * EPOCHS)
    opt = optax.adamw(schedule, weight_decay=0.01)
    params, state = init_params, opt.init(init_params)

    @jax.jit
    def step(params, state, *batch):
        loss, grads = jax.value_and_grad(loss_fn)(params, *batch, dims=dims)
        updates, state = opt.update(grads, state, params)
        return optax.apply_updates(params, updates), state, loss

    for epoch in range(EPOCHS):
        negatives = mine_hard_negatives(params) if hard else None
        order, t = pairs[:], time.time()
        rng.shuffle(order)
        for s in range(steps):
            batch = order[s * BATCH:(s + 1) * BATCH]
            docs = [d for _, d in batch]
            if hard:
                docs += [rng.choice(negatives[q]) for q, _ in batch]
            # a document that is relevant to a query is never used as its negative
            same = np.array([[d in train_q[q] and j != i for j, d in enumerate(docs)]
                             for i, (q, _) in enumerate(batch)])
            q_ids, q_mask = tokenize([query_text[q] for q, _ in batch], Q_LEN)
            params, state, loss = step(params, state, q_ids, q_mask, D_ids[docs], D_mask[docs], same)
            if s % 50 == 0:
                print(f"{name} epoch {epoch} step {s}/{steps} loss {float(loss):.3f}")
        print(f"{name} epoch {epoch}: {time.time() - t:.0f}s, dev {evaluate(params, dev_q)[DIMS[0]]}")
    return params

# %% [markdown]
# ## Ablation study (test set)

# %%
results = {"pretrained": evaluate(init_params, test_q)}
for name, kwargs in [("in-batch negatives", {}),
                     ("+ hard negatives", {"hard": True}),
                     ("+ hard negatives + Matryoshka", {"hard": True, "matryoshka": True})]:
    results[name] = evaluate(train(name, **kwargs), test_q)
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)

# %%
print("| Model | Dim | Recall@10 | MRR@10 | nDCG@10 |\n|---|---|---|---|---|")
for name, by_dim in results.items():
    for dim, m in by_dim.items():
        print(f"| {name} | {dim} | {m['recall@10']:.3f} | {m['mrr@10']:.3f} | {m['ndcg@10']:.3f} |")
