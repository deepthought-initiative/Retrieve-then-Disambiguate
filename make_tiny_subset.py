#!/usr/bin/env python3
"""Create a small, reproducible smoke-test dataset for the pipeline.

The candidate table is sampled from the existing retrieval corpus. Query papers
are sampled separately and restricted to papers newer than at least one
candidate, so ``pipeline.retrieve`` can return results for every query.
"""

import argparse
import json
from pathlib import Path

import pandas as pd


REQUIRED_CANDIDATE_COLUMNS = [
    "bibcode", "title", "abstract", "year", "author", "aff",
]
REQUIRED_QUERY_COLUMNS = ["bibcode", "title", "abstract", "year"]


def parse_year(series):
    """Parse both integer years and values such as ``2024.parquet``."""
    return pd.to_numeric(series.astype(str).str.extract(r"(\d{4})")[0], errors="coerce")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-papers", type=Path, required=True,
                        help="Existing candidate corpus/index metadata parquet")
    parser.add_argument("--query-papers", type=Path, required=True,
                        help="Query-paper parquet with bibcode/title/abstract/year")
    parser.add_argument("--output-directory", type=Path, default=Path("tiny_example"))
    parser.add_argument("--n-candidates", type=int, default=10)
    parser.add_argument("--n-queries", type=int, default=10)
    parser.add_argument("--random-state", type=int, default=11)
    args = parser.parse_args()

    candidates = pd.read_parquet(args.candidate_papers)
    queries = pd.read_parquet(args.query_papers)
    missing = set(REQUIRED_CANDIDATE_COLUMNS) - set(candidates.columns)
    if missing:
        raise ValueError(f"candidate table is missing columns: {sorted(missing)}")
    missing = set(REQUIRED_QUERY_COLUMNS) - set(queries.columns)
    if missing:
        raise ValueError(f"query table is missing columns: {sorted(missing)}")

    candidates = candidates[REQUIRED_CANDIDATE_COLUMNS].copy()
    candidates["year"] = parse_year(candidates["year"])
    candidates = candidates.dropna(subset=["bibcode", "title", "abstract", "year"])
    candidates = candidates.drop_duplicates("bibcode").reset_index(drop=True)
    if len(candidates) < args.n_candidates:
        raise ValueError(f"only {len(candidates)} usable candidates; need {args.n_candidates}")
    candidates = candidates.sample(args.n_candidates, random_state=args.random_state).reset_index(drop=True)

    queries = queries[REQUIRED_QUERY_COLUMNS].copy()
    queries["year"] = parse_year(queries["year"])
    queries = queries.dropna(subset=["bibcode", "title", "abstract", "year"])
    queries = queries[~queries["bibcode"].isin(set(candidates["bibcode"]))]
    queries = queries[queries["year"] > candidates["year"].min()]
    queries = queries.drop_duplicates("bibcode")
    if len(queries) < args.n_queries:
        raise ValueError(
            f"only {len(queries)} usable queries newer than a candidate; need {args.n_queries}"
        )
    queries = queries.sample(args.n_queries, random_state=args.random_state).reset_index(drop=True)

    output = args.output_directory
    query_dir = output / "queries"
    query_dir.mkdir(parents=True, exist_ok=True)
    candidates.to_parquet(output / "candidate_papers.parquet", index=False)
    queries.to_parquet(output / "query_papers.parquet", index=False)
    for row in queries.to_dict("records"):
        (query_dir / f"{row['bibcode']}.json").write_text(
            json.dumps({key: row[key] for key in REQUIRED_QUERY_COLUMNS}, indent=2) + "\n"
        )

    print(f"Wrote {len(candidates)} candidates to {output / 'candidate_papers.parquet'}")
    print(f"Wrote {len(queries)} queries to {output / 'query_papers.parquet'}")
    print(f"Wrote per-query JSON files to {query_dir}")
    print(f"Candidate year range: {int(candidates['year'].min())}-{int(candidates['year'].max())}")
    print(f"Query year range: {int(queries['year'].min())}-{int(queries['year'].max())}")


if __name__ == "__main__":
    main()
