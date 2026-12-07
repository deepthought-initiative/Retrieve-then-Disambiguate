# Retrieve-then-Disambiguate

This repository contains a small, readable implementation of reviewer discovery:

1. Retrieve earlier papers with TF-IDF and cosine similarity.
2. Extract their author mentions.
3. Embed and disambiguate mentions within name blocks using constrained DBSCAN.
4. Rank the resulting identities by similarity to the query paper.

## Installation

```bash
python -m pip install -r requirements.txt
```

The first run downloads the SPECTER2 and chars2vec models. The trained NAND checkpoint is included
at the repository root:

```text
1_specter_chars2vec_nceepoch=67-val_loss=7.47.ckpt
```

## One-paper example

Create `query.json`:

```json
{
  "title": "A paper title",
  "abstract": "A paper abstract.",
  "year": 2024
}
```

The candidate table must be CSV or Parquet with these columns:

```text
bibcode, title, abstract, year, author, aff
```

The `author` and `aff` columns contain lists from ADS. Run:

```bash
python run_pipeline.py \
  --query query.json \
  --papers candidate_papers.parquet \
  --tfidf-index tfidf_index \
  --top-n-papers 500 \
  --top-k 20
```

The `--tfidf-index` option is optional. If it is omitted, the command fits TF-IDF directly on the
candidate table; when supplied, it loads the vectorizer produced by `fit_tfidf_index.py`.

The main code is [`pipeline.py`](pipeline.py).
Its functions correspond directly to the method:

```text
fit_retrieval_vectorizer
retrieve
make_author_mentions
disambiguate
rank
run
```

## Fast 10-paper smoke test

For a small end-to-end experiment, sample ten candidate papers and ten newer query papers from
the existing tables. The helper preserves author and affiliation lists and writes one JSON query
file per query:

```bash
python make_tiny_subset.py \
  --candidate-papers ../tfidf_index/tfidf_papers.parquet \
  --query-papers /path/to/query_papers.parquet \
  --output-directory tiny_example \
  --n-candidates 10 \
  --n-queries 10 \
  --random-state 11
```

Fit retrieval TF-IDF on the ten query papers and build a ten-row candidate index:

```bash
python fit_tfidf_index.py \
  --vocabulary-papers tiny_example/query_papers.parquet \
  --candidate-papers tiny_example/candidate_papers.parquet \
  --output-directory tiny_example/tfidf_index
```

Run one query through the complete pipeline, keeping retrieval small:

```bash
python run_pipeline.py \
  --query tiny_example/queries/<one-bibcode>.json \
  --papers tiny_example/candidate_papers.parquet \
  --tfidf-index tiny_example/tfidf_index \
  --top-n-papers 10 \
  --top-k 10
```

This still loads the chars2vec, SPECTER2, and NAND models, so the first run is dominated by model
loading. Subsequent queries can reuse the same index, but the current command-line entry point
reloads models for each invocation. For a retrieval-only smoke test, call `retrieve` from
`pipeline.py` after fitting the vectorizer; that avoids all neural model work.

The implementation uses the saved TF-IDF matrix when `--tfidf-index` is supplied, but does not use
an embedding cache, process pool, or parallel workers.
Unresolved DBSCAN mentions are treated as singleton identities for ranking, matching the experiment
notebook. This can be disabled when calling `run(..., treat_noise_as_singletons=False)`.

## Fit the retrieval TF-IDF representation

Fit the vocabulary on the same papers used by the retrieval notebook and transform the candidate
corpus with that fitted vectorizer:

```bash
python fit_tfidf_index.py \
  --vocabulary-papers evaluation_papers.parquet \
  --candidate-papers candidate_papers.parquet \
  --output-directory tfidf_index
```

This saves `tfidf_vectorizer.pkl`, `tfidf_candidate_matrix.npz`, and a copy of the candidate paper
metadata. When using the index with `run_pipeline.py`, `--papers` must contain the same candidate
papers in the same bibcode order. The fitted vectorizer can also be loaded in ordinary Python code:

```python
from fit_tfidf_index import load_vectorizer

vectorizer = load_vectorizer("tfidf_index")
```

Pass that `vectorizer` to `pipeline.run(...)` for retrieval.

## Simple evaluation

The evaluator uses the same JSON label format as the experiments:

```json
{
  "bibcode": "...",
  "author": "orcid-id",
  "coauthors": [],
  "cited_authors": []
}
```

Run it with:

```bash
python evaluation.py \
  --labels evaluation_labels.json \
  --query-papers evaluation_papers.parquet \
  --author-records author_records.parquet \
  --candidate-papers candidate_papers.parquet \
  --top-n-papers 500
```

It writes one CSV row per labeled researcher and reports recovery rates by evidence type.

## Code layout

```text
pipeline.py              retrieval, disambiguation, and ranking
fit_tfidf_index.py       fit and save the retrieval TF-IDF representation
dbscanc.py               constrained DBSCAN
nand_embeddings.py       chars2vec and SPECTER2
nand_model.py            trained NAND encoder
run_pipeline.py          one-paper command-line entry point
evaluation.py            batch evaluation command-line entry point
```
