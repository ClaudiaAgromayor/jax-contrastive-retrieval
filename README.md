# Contrastive fine-tuning of text embeddings in JAX

all-MiniLM-L6-v2 fine-tuned for financial question retrieval (BeIR/FiQA, 57,638 documents), with a BERT encoder written in JAX, in-batch InfoNCE, hard-negative mining and a Matryoshka loss. Run on a Kaggle GPU: see `kaggle_notebook.ipynb`.

## Results (test set, 648 queries, one seed)

![Recall@10 and nDCG@10 by embedding size](results.png)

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

![Margin between the best relevant and the best non-relevant document](margin.png)

Each histogram shows, per test query, the similarity of the best relevant document minus that of the best non-relevant one. Right of zero means a relevant document comes first: 35% of queries before fine-tuning and 40% after (final model, retrained for this plot). `latent_cell.py` produces it.

## Run it

1. Import `kaggle_notebook.ipynb` in Kaggle.
2. Set Accelerator to **GPU T4 x2** and turn Internet on.
3. Run all cells. The notebook first checks that the JAX encoder matches the PyTorch model.

`train.py` is the source of the notebook (`python make_notebook.py` rebuilds it).
