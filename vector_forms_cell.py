# New cell for the Kaggle notebook. Run first every cell up to "Training" (not the ablations).
# Compares ways of representing the same texts: compact, sparse, hybrid and multi-vector.
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

tuned = train("final", hard=True, matryoshka=True)
np.savez("tuned.npz", **{k: np.asarray(v) for k, v in tuned.items()})  # no need to retrain next time

q_ids = list(test_q)
d = embed(tuned, D_ids, D_mask)
q_tok, q_mask = tokenize([query_text[i] for i in q_ids], Q_LEN)
q = embed(tuned, q_tok, q_mask)


def top(scores, k=100):
    """Best k documents per query, best first."""
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, 1), axis=1)
    return np.take_along_axis(part, order, 1)


results = {}


def report(name, ranked, bytes_per_doc):
    results[name] = {**metrics(ranked, q_ids, test_q), "bytes_per_doc": bytes_per_doc}
    print(name, {k: round(v, 3) for k, v in results[name].items()})


# 1. Dense: the full vector, or only its first 64 numbers (Matryoshka)
dense = top(q @ d.T)
report("dense float32 (384)", dense, 384 * 4)
report("dense float32 (64)", top(truncate(q, 64) @ truncate(d, 64).T), 64 * 4)

# 2. Quantised: the same vector stored with fewer bits
scale = np.abs(d).max(0) / 127
codes = np.round(d / scale).astype(np.int8)
report("int8 (384)", top(q @ (codes * scale).T), 384)

bits = np.where(d > 0, 1.0, -1.0).astype(np.float32)
binary = top(np.where(q > 0, 1.0, -1.0).astype(np.float32) @ bits.T)
report("binary, 1 bit (384)", binary, 384 // 8)

# binary search for 100 candidates, then reorder them with int8 (kept on disk)
rescored = np.stack([row[np.argsort(-((codes[row] * scale) @ v))] for row, v in zip(binary, q)])
report("binary + int8 rescoring", rescored, 384 // 8)

# 3. Sparse: BM25, one weight per word, no neural network
vectorizer = CountVectorizer()
tf = vectorizer.fit_transform(doc_texts).astype(np.float32)
length = np.asarray(tf.sum(1)).ravel()
df = np.asarray((tf > 0).sum(0)).ravel()
idf = np.log(1 + (tf.shape[0] - df + 0.5) / (df + 0.5))
norm = 1.2 * (1 - 0.75 + 0.75 * length / length.mean())
w = tf.tocoo()
bm25_matrix = sp.csr_matrix((idf[w.col] * w.data * 2.2 / (w.data + norm[w.row]), (w.row, w.col)), shape=tf.shape)
q_words = (vectorizer.transform([query_text[i] for i in q_ids]) > 0).astype(np.float32)
bm25 = top((q_words @ bm25_matrix.T).toarray())
report("sparse BM25", bm25, int(bm25_matrix.nnz * 8 / tf.shape[0]))


# 4. Hybrid: merge the dense and BM25 rankings (reciprocal rank fusion)
def fuse(a, b):
    out = []
    for x, y in zip(a, b):
        score = {}
        for ranking in (x, y):
            for rank, doc in enumerate(ranking):
                score[doc] = score.get(doc, 0) + 1 / (60 + rank)
        out.append(sorted(score, key=score.get, reverse=True)[:100])
    return out


report("hybrid dense + BM25", fuse(dense, bm25), 384 * 4 + results["sparse BM25"]["bytes_per_doc"])


# 5. Multi-vector (ColBERT style): one vector per token, used to reorder the dense top 100
def encode_tokens(p, ids, mask):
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

        a, k, v = heads("query"), heads("key"), heads("value")
        att = jax.nn.softmax(a @ k.transpose(0, 1, 3, 2) / jnp.sqrt(a.shape[-1]) + bias, axis=-1)
        ctx = (att @ v).transpose(0, 2, 1, 3).reshape(batch, length, -1)
        x = layer_norm(p, pre + "attention.output.LayerNorm", x + linear(p, pre + "attention.output.dense", ctx))
        h = jax.nn.gelu(linear(p, pre + "intermediate.dense", x), approximate=False)
        x = layer_norm(p, pre + "output.LayerNorm", x + linear(p, pre + "output.dense", h))
    return x / jnp.linalg.norm(x, axis=-1, keepdims=True)


@jax.jit
def maxsim(p, q_vecs, qm, d_ids, dm):
    """For each query token take its most similar document token, then add them up."""
    sim = jnp.einsum("qh,nth->nqt", q_vecs, encode_tokens(p, d_ids, dm))
    best = jnp.where(dm[:, None, :] > 0, sim, -1e9).max(-1)
    return (best * qm).sum(-1)


query_tokens = jax.jit(encode_tokens)
colbert = []
for n, row in enumerate(dense):
    vecs = query_tokens(tuned, q_tok[n:n + 1], q_mask[n:n + 1])[0]
    scores = np.asarray(maxsim(tuned, vecs, q_mask[n], D_ids[row], D_mask[row]))
    colbert.append(row[np.argsort(-scores)])
tokens_per_doc = D_mask.sum(1).mean()
report("multi-vector rerank", colbert, int(tokens_per_doc * 384 * 4))

# Save the numbers; plot_vector_forms.py draws them
with open("vector_forms.json", "w") as f:
    json.dump(results, f, indent=2)
