"""Implementation of retrieve-then-disambiguate on one paper as a query
"""

import numpy as np
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import nand_embeddings, nand_model
from .dbscanc import dbscanc


MIN_EPS = 0.01
MAX_EPS = 0.5
MAX_EXPECTED_BLOCK_SIZE = 1500


def block_key(author_name):
    last, _, first = author_name.lower().partition(",")
    last = re.sub(r"\W+", "", last)
    first_initial = re.sub(r"\W+", "", first.split()[0])[:1] if first.split() else ""
    return f"{first_initial}.{last}"


def adaptive_eps(block_size, min_eps=MIN_EPS, max_eps=MAX_EPS,
                 max_expected_block_size=MAX_EXPECTED_BLOCK_SIZE):
    scale = (np.log1p(block_size) - np.log1p(1)) / (
        np.log1p(max_expected_block_size) - np.log1p(1)
    )
    return np.clip(max_eps - scale * (max_eps - min_eps), min_eps, max_eps)


def singleton_noise(mentions):
    """Give every unresolved mention its own identity for ranking."""
    mentions = mentions.copy()
    noise = mentions["cluster_id"] == -1
    mentions.loc[noise, "cluster_id"] = [f"noise::{i}" for i in mentions.index[noise]]
    return mentions


def build_orcid_lookup(author_records):
    """Build the optional (bibcode, author position) -> ORCID lookup for evaluation."""
    records = author_records.drop_duplicates(["bibcode", "author_position"])
    return pd.Series(
        records["orcid_id"].to_numpy(),
        index=pd.MultiIndex.from_arrays([records["bibcode"], records["author_position"]]),
    )


def paper_text(papers):
    """Return one title-plus-abstract string per row."""
    return (
        papers["title"].fillna("").astype(str)
        + " "
        + papers["abstract"].fillna("").astype(str)
    )


def fit_retrieval_vectorizer(papers):
    """Fit the corpus-wide TF-IDF representation used by retrieval."""
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    vectorizer.fit(paper_text(papers))
    return vectorizer


def retrieve(query, papers, vectorizer, n=500, paper_matrix=None):
    """Retrieve the ``n`` most similar papers published before ``query``."""
    prior = papers[papers["year"] < query["year"]].copy()
    if prior.empty:
        return prior.assign(similarity= pd.Series(dtype=float))

    query_vector = vectorizer.transform([paper_text(pd.DataFrame([query])).iloc[0]])
    if paper_matrix is None:
        paper_vectors = vectorizer.transform(paper_text(prior))
    else:
        paper_vectors = paper_matrix[prior.index.to_numpy()]
    prior["similarity"] = cosine_similarity(query_vector, paper_vectors)[0]
    return prior.sort_values("similarity", ascending=False).head(n).reset_index(drop=True)


def make_author_mentions(candidate_papers, orcid_lookup=None):
    """Turn retrieved paper author lists into one row per author mention."""
    columns = ["bibcode", "title", "abstract", "year", "author", "aff"]
    mentions = candidate_papers[columns].copy()

    # ADS affiliation lists are occasionally shorter than author lists.
    def align(row):
        authors = row["author"] if isinstance(row["author"], (list, np.ndarray)) else []
        affiliations = row["aff"] if isinstance(row["aff"], (list, np.ndarray)) else []
        return list(affiliations)[: len(authors)] + [None] * max(0, len(authors) - len(affiliations))

    mentions["aff"] = mentions.apply(align, axis=1)
    mentions = mentions.explode(["author", "aff"], ignore_index=False)
    mentions["author_position"] = mentions.groupby("bibcode").cumcount()
    mentions = mentions.rename(columns={"author": "author_name", "aff": "affiliation"})
    mentions = mentions[mentions["author_name"].map(lambda x: isinstance(x, str) and bool(x.strip()))]
    if mentions.empty:
        mentions = mentions.copy()
        mentions["orcid_id"] = pd.Series(index=mentions.index, dtype=object)
        return mentions.reset_index(drop=True)
    if orcid_lookup is not None:
        keys = pd.MultiIndex.from_arrays([mentions["bibcode"], mentions["author_position"]])
        mentions["orcid_id"] = orcid_lookup.reindex(keys).to_numpy()
    return mentions.reset_index(drop=True)


def disambiguate(mentions, models, device="cpu", min_samples=5, year_eps=3, author_embedding_cache=None,
                 paper_embedding_cache=None, specter_batch_size=32):
    """Embed and cluster mentions independently inside surname/initial name blocks."""
    if mentions.empty:
        return mentions.assign(cluster_id=pd.Series(dtype=object))

    if author_embedding_cache is None:
        name_vectors = nand_embeddings.embed_author_names(models.chars2vec, mentions["author_name"])
    else:
        name_vectors = np.stack([author_embedding_cache[name] for name in mentions["author_name"]])
    unique_papers = mentions.drop_duplicates("bibcode")
    if paper_embedding_cache is None:
        paper_vectors = nand_embeddings.embed_papers(
            models.specter_tokenizer, models.specter, unique_papers["title"], unique_papers["abstract"],
            device=device, batch_size=specter_batch_size,
        )
        paper_vectors = dict(zip(unique_papers["bibcode"], paper_vectors))
    else:
        paper_vectors = paper_embedding_cache
    paper_vectors = np.stack([paper_vectors[bibcode] for bibcode in mentions["bibcode"]])
    mention_vectors = nand_model.encode_mentions(models.nand, name_vectors, paper_vectors, device=device)

    labels = pd.Series(-1, index=mentions.index, dtype=object)
    for block, rows in mentions.groupby(mentions["author_name"].map(block_key)):
        epsilon = adaptive_eps(len(rows))
        _, local_labels = dbscanc(
            mention_vectors[rows.index], rows["year"].tolist(), rows["author_name"].tolist(),
            eps=epsilon, min_samples=min_samples, year_eps=year_eps,
        )
        labels.loc[rows.index] = [f"{block}::{label}" if label != -1 else -1 for label in local_labels]

    return mentions.assign(cluster_id=labels)


def rank(query, disambiguated_mentions):
    """Build one document per resolved identity and rank identities by TF-IDF similarity."""
    mentions = disambiguated_mentions[disambiguated_mentions["cluster_id"] != -1].copy()
    if mentions.empty:
        return pd.DataFrame(columns=["cluster_id", "display_name", "paper_count", "score", "rank"])

    rows = []
    for cluster_id, group in mentions.groupby("cluster_id"):
        papers = group.drop_duplicates("bibcode")
        rows.append({
            "cluster_id": cluster_id,
            "display_name": group["author_name"].mode().iloc[0],
            "paper_count": len(papers),
            "document": " ".join(paper_text(papers)),
        })
    identities = pd.DataFrame(rows)

    documents = [paper_text(pd.DataFrame([query])).iloc[0]] + identities["document"].tolist()
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(documents)
    identities["score"] = cosine_similarity(matrix[0], matrix[1:])[0]
    identities = identities.sort_values("score", ascending=False).reset_index(drop=True)
    identities["rank"] = np.arange(1, len(identities) + 1)
    return identities.drop(columns="document")


def run(query, papers, vectorizer, models, n=500, device="cpu", orcid_lookup=None,
        treat_noise_as_singletons=True, paper_matrix=None, author_embedding_cache=None,
        paper_embedding_cache=None, specter_batch_size=32, candidates=None):
    """Run all three stages and return intermediate results for inspection."""
    if candidates is None:
        candidates = retrieve(query, papers, vectorizer, n=n, paper_matrix=paper_matrix)
    mentions = make_author_mentions(candidates, orcid_lookup=orcid_lookup)
    mentions = disambiguate(
        mentions, models, device=device,
        author_embedding_cache=author_embedding_cache, paper_embedding_cache=paper_embedding_cache,
        specter_batch_size=specter_batch_size,
    )
    if treat_noise_as_singletons:
        # This is the policy used by the experiment notebook for ranking.  It means
        # "unmerged" is not treated as "irrelevant"; each unresolved mention is
        # still allowed to contribute its one paper to the ranking.
        mentions = singleton_noise(mentions)
    ranking = rank(query, mentions)
    return {"candidates": candidates, "mentions": mentions, "ranking": ranking}
