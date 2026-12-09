# Retrieve-then-Disambiguate

This repository contains a readable implementation of reviewer discovery:

1. Retrieve papers with TF-IDF and cosine similarity.
2. Extract their author records.
3. Embed and disambiguate records within name blocks using constrained DBSCAN.
4. Rank the resulting identities by similarity to the query paper.

## Installation

```bash
python -m pip install -r requirements.txt
```

The first run downloads the SPECTER2 and chars2vec models. The trained NAND checkpoint is included
in the repository:

```text
1_specter_chars2vec_nceepoch=67-val_loss=7.47.ckpt
```

## One paper example

```bash
scripts/run_pipeline \
  --query query.json \
  --papers candidate_papers.parquet \
  --top-n-papers 500 \
  --top-k 500
```

## Evaluation set of 500 query papers

Use `scripts/multi_paper_pipeline` for running multi paper experiments. It loads the models once per GPU, retrieves
each query once, and shares SPECTER2 and chars2vec caches across workers.
This avoids repeated model loading and repeated embedding, for example:

```bash
scripts/multi_paper_pipeline \
  --queries query_papers.parquet \
  --papers candidate_papers.parquet \
  --devices cuda:0 cuda:1 \
  --top-n-papers 500 \
  --specter-batch-size 32 \
  --output batch_rankings.parquet
```

## Reproducing the 500-paper experiment

The exact query-paper bibcodes used by the retrieval experiments are stored in
[`data/query_bibcodes_500.json`](data/query_bibcodes_500.json). The JSON contains bibcodes only and to run the exact reproducition, first crossmatch orcid 2025 data dump and SciX astro and physics papers from 1995-2024 as the retrieval set.

## Fit the retrieval TF-IDF representation

Fit the vocabulary on the same papers and transform the candidate papers:

```bash
scripts/fit_tfidf_index \
  --vocabulary-papers evaluation_papers.parquet \
  --candidate-papers candidate_papers.parquet \
  --output-directory tfidf_index
```

This saves `tfidf_vectorizer.pkl`, `tfidf_candidate_matrix.npz`, and a copy of the candidate paper
metadata. When using the index with `scripts/run_pipeline`, `--papers` must contain the same candidate
papers in the same bibcode order. The fitted vectorizer can also be loaded in ordinary Python code:
