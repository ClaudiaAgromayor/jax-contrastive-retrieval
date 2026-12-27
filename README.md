# Contrastive fine-tuning of text embeddings in JAX

all-MiniLM-L6-v2, with a BERT encoder written from scratch in JAX, fine-tuned to retrieve answers to financial questions (BeIR/FiQA, 57,638 documents).

- **Retrieval:** Recall@10 rises from 0.441 to 0.490 with in-batch InfoNCE, hard-negative mining and a Matryoshka loss.
- **Compression:** binary search with int8 rescoring keeps 0.485 with a 32× smaller in-memory index.

## Run it

Import `notebook.ipynb` and run it on a GPU. Dependencies are listed in `requirements.txt`.

## Training ablations (test set, 648 queries, one seed)

![Recall@10 and nDCG@10 by embedding size](results/ablations.png)

| Model | Dim | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| pretrained | 384 | 0.441 | 0.445 | 0.369 |
| pretrained | 128 | 0.384 | 0.373 | 0.309 |
| pretrained | 64 | 0.279 | 0.299 | 0.233 |
| in-batch negatives | 384 | 0.481 | 0.480 | 0.403 |
| in-batch negatives | 128 | 0.401 | 0.399 | 0.333 |
| in-batch negatives | 64 | 0.310 | 0.312 | 0.252 |
| + hard negatives | 384 | 0.491 | 0.501 | 0.420 |
| + hard negatives | 128 | 0.412 | 0.423 | 0.348 |
| + hard negatives | 64 | 0.305 | 0.316 | 0.252 |
| + hard negatives + Matryoshka | 384 | 0.490 | 0.493 | 0.416 |
| + hard negatives + Matryoshka | 128 | 0.432 | 0.438 | 0.365 |
| + hard negatives + Matryoshka | 64 | 0.345 | 0.356 | 0.285 |

- Contrastive fine-tuning gives most of the gain; hard negatives add a small one.
- The Matryoshka loss helps truncated embeddings (128 and 64) at almost no cost at 384.
- Differences of about 0.01 come from a single seed and may be noise.

## Is the relevant document ranked first?

![Margin between the best relevant and the best non-relevant document](results/margin.png)

Each histogram shows, per test query, the similarity of the best relevant document minus that of the best non-relevant one. Right of zero means a relevant document comes first: 35% of queries before fine-tuning and 40% after (final model, retrained for this plot). `src/similarity_analysis.py` produces it.

## Vector representations: quality against memory

![Recall@10 and bytes per document for eight ways of representing the same texts](results/vector_forms.png)

| Representation | Recall@10 | MRR@10 | nDCG@10 | Bytes per document |
|---|---|---|---|---|
| Multi-vector rerank (MaxSim over the dense top 100) | 0.503 | 0.523 | 0.438 | 217,136 |
| Dense float32, 384d | 0.490 | 0.493 | 0.416 | 1,536 |
| int8, 384d | 0.490 | 0.493 | 0.416 | 384 |
| **Binary + int8 rescoring** | **0.485** | **0.493** | **0.414** | **48** in memory, 384 on disk |
| Hybrid dense + BM25 (reciprocal rank fusion) | 0.454 | 0.444 | 0.372 | 2,181 |
| Binary (1 bit), 384d | 0.416 | 0.392 | 0.331 | 48 |
| Dense float32, 64d (Matryoshka) | 0.345 | 0.356 | 0.285 | 256 |
| Sparse BM25 | 0.296 | 0.293 | 0.235 | 645 |

- **Quantisation beats truncation.** int8 loses nothing at this precision. A 48-byte binary code with rescoring reaches 0.485, while a 256-byte truncated vector reaches 0.345.
- **Hybrid search did not help here.** BM25 is much weaker than the fine-tuned encoder on these queries, and equal-weight fusion pulls the ranking down.
- **Multi-vector reranking gains 0.013** at about 140 times the memory of float32. The encoder was not trained for MaxSim, and one seed cannot separate a gap this small from noise.

## Repository

| Path | Content |
|---|---|
| `notebook.ipynb` | Full experiment, ready to run |
| `src/train.py` | Data, JAX encoder, training and ablations |
| `src/compare_vectors.py` | Quantised, binary, sparse, hybrid and multi-vector retrieval |
| `src/similarity_analysis.py` | Similarity margin analysis |
| `src/make_notebook.py` | Rebuilds the notebook from `src/` |
| `plots/` | Scripts that draw the charts |
| `results/` | Charts and numbers |
