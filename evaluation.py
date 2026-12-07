"""Evaluate the pipeline on a JSON list of labeled query papers.
Evaluating whether each labeled ORCID appears in the ranked identities.
"""

import argparse
import json
from pathlib import Path
import pandas as pd
import nand_embeddings
import nand_model
from pipeline import build_orcid_lookup, fit_retrieval_vectorizer, run

PROJECT_DIR = Path(__file__).resolve().parent


def rank_for(orcid, result):
    matches = result["mentions"].loc[result["mentions"]["orcid_id"] == orcid, "cluster_id"]
    ranks = result["ranking"].loc[result["ranking"]["cluster_id"].isin(set(matches)), "rank"]
    return int(ranks.min()) if not ranks.empty else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--query-papers", type=Path, required=True)
    parser.add_argument("--author-records", type=Path, required=True)
    parser.add_argument("--candidate-papers", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path,
                        default=PROJECT_DIR / nand_model.CHECKPOINT_PATH)
    parser.add_argument("--top-n-papers", type=int, default=500)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("simple_evaluation.csv"))
    args = parser.parse_args()

    labels = json.loads(args.labels.read_text())
    queries = pd.read_parquet(args.query_papers)
    papers = pd.read_parquet(args.candidate_papers)
    author_records = pd.read_parquet(args.author_records)
    vectorizer = fit_retrieval_vectorizer(papers)
    orcid_lookup = build_orcid_lookup(author_records)

    chars2vec_model = nand_embeddings.load_chars2vec_model()
    specter_tokenizer, specter_model = nand_embeddings.load_specter2_model(args.device)
    nand_encoder = nand_model.load_nand_model(str(args.checkpoint), args.device)

    rows = []
    labels_by_bibcode = {}
    for label in labels:
        labels_by_bibcode.setdefault(label["bibcode"], []).append(label)

    for bibcode, paper_labels in labels_by_bibcode.items():
        query = queries.loc[queries["bibcode"] == bibcode].iloc[0].to_dict()
        result = run(
            query, papers, vectorizer, chars2vec_model, specter_tokenizer, specter_model,
            nand_encoder, n=args.top_n_papers, device=args.device, orcid_lookup=orcid_lookup,
        )
        targets = {"first_author": set(), "coauthor": set(), "citation": set()}
        for label in paper_labels:
            targets["first_author"].add(label["author"])
            targets["coauthor"].update(label.get("coauthors", []))
            targets["citation"].update(label.get("cited_authors", []))
        for evidence_type, ids in targets.items():
            for orcid in ids:
                rows.append({
                    "bibcode": bibcode,
                    "evidence_type": evidence_type,
                    "orcid": orcid,
                    "rank": rank_for(orcid, result),
                })

    output = pd.DataFrame(
        rows,
        columns=["bibcode", "evidence_type", "orcid", "rank"],
    )
    output.to_csv(args.output, index=False)
    if output.empty:
        print("No matching labels were found for the supplied query papers.")
        print("Check that --labels contains records for bibcodes in --query-papers.")
    else:
        print(output.groupby("evidence_type")["rank"].apply(lambda ranks: ranks.notna().mean()))
    print(f"Wrote {len(output)} labeled results to {args.output}")


if __name__ == "__main__":
    main()
