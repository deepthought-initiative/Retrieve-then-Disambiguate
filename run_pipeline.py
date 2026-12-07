#!/usr/bin/env python3
"""Run the readable reference pipeline for one paper.

The paper must be a JSON object with ``title``, ``abstract``, and ``year``.
The candidate table must contain ``bibcode``, ``title``, ``abstract``, ``year``,
``author``, and ``aff`` columns.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

import nand_embeddings
import nand_model
from fit_tfidf_index import load_index
from pipeline import fit_retrieval_vectorizer, run

PROJECT_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--papers", type=Path, required=True)
    parser.add_argument("--tfidf-index", type=Path,
                        help="Directory created by fit_tfidf_index.py; fit a vectorizer if omitted")
    parser.add_argument("--checkpoint", type=Path,
                        default=PROJECT_DIR / nand_model.CHECKPOINT_PATH)
    parser.add_argument("--top-n-papers", type=int, default=500)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    query = json.loads(args.query.read_text())
    papers = pd.read_parquet(args.papers) if args.papers.suffix == ".parquet" else pd.read_csv(args.papers)
    papers = papers.reset_index(drop=True)
    paper_matrix = None
    if args.tfidf_index:
        vectorizer, paper_matrix, indexed_papers = load_index(args.tfidf_index)
        if not papers["bibcode"].equals(indexed_papers["bibcode"]):
            raise ValueError("--papers must have the same bibcode order as the TF-IDF index")
    else:
        vectorizer = fit_retrieval_vectorizer(papers)

    chars2vec_model = nand_embeddings.load_chars2vec_model()
    specter_tokenizer, specter_model = nand_embeddings.load_specter2_model(args.device)
    nand_encoder = nand_model.load_nand_model(str(args.checkpoint), args.device)

    result = run(
        query, papers, vectorizer, chars2vec_model, specter_tokenizer, specter_model,
        nand_encoder, n=args.top_n_papers, device=args.device, paper_matrix=paper_matrix,
    )
    print(f"Retrieved {len(result['candidates'])} papers")
    print(f"Created {len(result['mentions'])} author mentions")
    print(f"Ranked {len(result['ranking'])} resolved identities\n")
    print(result["ranking"].head(args.top_k).to_string(index=False))


if __name__ == "__main__":
    main()
