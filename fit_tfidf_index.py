"""Script for TF-IDF vectorizer used for paper retrieval.

The vectorizer is fit on the query papers.
The candidate papers are transformed with the same vectorizer. The saved
vectorizer can then be loaded and passed to ``pipeline.run``.
"""

import argparse
import pickle
from pathlib import Path
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

def paper_text(papers):
    """Return title-plus-abstract document per paper."""
    return (
        papers["title"].fillna("")
        + " "
        + papers["abstract"].fillna("")
    )


def fit_vectorizer(vocabulary_papers):
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    vectorizer.fit(paper_text(vocabulary_papers))
    return vectorizer


def save_index(vectorizer, candidate_papers, output_directory):
    """Transform and save the candidate corpus using a fitted vectorizer."""
    output_directory.mkdir(parents=True, exist_ok=True)
    candidate_matrix = vectorizer.transform(paper_text(candidate_papers))

    with (output_directory / "tfidf_vectorizer.pkl").open("wb") as file:
        pickle.dump(vectorizer, file)
    sparse.save_npz(output_directory / "tfidf_candidate_matrix.npz", candidate_matrix)
    candidate_papers.to_parquet(output_directory / "candidate_papers.parquet", index=False)
    return candidate_matrix


def load_vectorizer(index_directory):
    with (Path(index_directory) / "tfidf_vectorizer.pkl").open("rb") as file:
        return pickle.load(file)


def load_index(index_directory):
    """Load the fitted vectorizer, candidate matrix, and aligned paper metadata."""
    index_directory = Path(index_directory)
    vectorizer = load_vectorizer(index_directory)
    candidate_matrix = sparse.load_npz(index_directory / "tfidf_candidate_matrix.npz")
    candidate_papers = pd.read_parquet(index_directory / "candidate_papers.parquet")
    if candidate_matrix.shape[0] != len(candidate_papers):
        raise ValueError("TF-IDF matrix and candidate metadata contain different row counts")
    return vectorizer, candidate_matrix, candidate_papers.reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocabulary-papers", type=Path, required=True,
                        help="Papers used to fit vocabulary and IDF values")
    parser.add_argument("--candidate-papers", type=Path, required=True,
                        help="Papers to transform with the fitted vectorizer")
    parser.add_argument("--output-directory", type=Path, default=Path("tfidf_index"))
    args = parser.parse_args()

    vocabulary_papers = pd.read_parquet(args.vocabulary_papers)
    candidate_papers = pd.read_parquet(args.candidate_papers)

    print(f"Fitting TF-IDF on {len(vocabulary_papers):,} vocabulary papers")
    vectorizer = fit_vectorizer(vocabulary_papers)
    candidate_matrix = save_index(vectorizer, candidate_papers, args.output_directory)

    # These are the fitted objects used by the rest of the retrieval pipeline.
    print(f"Vocabulary size: {len(vectorizer.vocabulary_):,}")
    print(f"Candidate matrix: {candidate_matrix.shape}")
    print(f"Saved fitted vectorizer and matrix to {args.output_directory}")


if __name__ == "__main__":
    main()
