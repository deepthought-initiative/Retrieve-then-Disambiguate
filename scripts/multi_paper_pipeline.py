"""Run many query papers across multiple GPUs.

Retrieval and shared embeddings are computed once in the parent process. Each spawned worker then
loads its own neural models and processes a disjoint query chunk on one GPU.
"""

import argparse
import gc
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from retrieve_then_disambiguate import nand_embeddings, nand_model
from retrieve_then_disambiguate.fit_tfidf_index import load_index
from retrieve_then_disambiguate.io_utils import load_queries, load_table, save_results
from retrieve_then_disambiguate.model_loader import load_models
from retrieve_then_disambiguate.pipeline import fit_retrieval_vectorizer, make_author_mentions, retrieve, run


def pipeline_worker(job):
    """Load one model set and process one query chunk."""
    device, queries, candidates, paper_cache, author_cache, checkpoint = job
    print(f'[worker {device}] loading models for {len(queries)} queries', flush=True)
    models = load_models(device, checkpoint)

    rows = []
    for query_id, query in queries:
        result = run(
            query, pd.DataFrame(), None, models,
            device=device, candidates=candidates[query_id],
            paper_embedding_cache=paper_cache, author_embedding_cache=author_cache,
        )
        ranking = result['ranking'].copy()
        ranking.insert(0, 'query_bibcode', query.get('bibcode', str(query_id)))
        rows.append(ranking)

    print(f'[worker {device}] finished {len(queries)} queries', flush=True)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--papers', type=Path, required=True)
    parser.add_argument('--tfidf-index', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--devices', nargs='+', required=True,
                        help='One device per worker, e.g. cuda:0 cuda:1')
    parser.add_argument('--checkpoint', type=Path,
                        default=Path(__file__).resolve().parents[1] / nand_model.CHECKPOINT_PATH)
    parser.add_argument('--top-n-papers', type=int, default=500)
    parser.add_argument('--specter-batch-size', type=int, default=32)
    args = parser.parse_args()

    queries = load_queries(args.queries).reset_index(drop=True)
    papers = load_table(args.papers)

    if args.tfidf_index:
        vectorizer, paper_matrix, indexed_papers = load_index(args.tfidf_index)
        if not papers['bibcode'].equals(indexed_papers['bibcode']):
            raise ValueError('--papers must have the same bibcode order as the TF-IDF index')
    else:
        vectorizer = fit_retrieval_vectorizer(papers)
        paper_matrix = None

    candidates = {}
    candidate_bibcodes = set()
    author_names = set()
    for query_id, query_row in queries.iterrows():
        query = query_row.to_dict()
        candidate = retrieve(query, papers, vectorizer, n=args.top_n_papers,
                             paper_matrix=paper_matrix)
        candidates[query_id] = candidate
        mentions = make_author_mentions(candidate)
        candidate_bibcodes.update(mentions['bibcode'])
        author_names.update(name for name in mentions['author_name'] if isinstance(name, str))

    print(f'Retrieved {len(queries):,} queries; caching {len(candidate_bibcodes):,} papers and '
          f'{len(author_names):,} names')

    # Build shared caches once. They are sliced below so each worker receives only what it needs.
    cache_device = args.devices[0]
    chars2vec = nand_embeddings.load_chars2vec_model()
    tokenizer, specter = nand_embeddings.load_specter2_model(cache_device)
    paper_cache = nand_embeddings.precompute_paper_embeddings(
        candidate_bibcodes, papers, tokenizer, specter, device=cache_device,
        batch_size=args.specter_batch_size,
    )
    author_cache = nand_embeddings.precompute_author_name_embeddings(author_names, chars2vec)
    del chars2vec, tokenizer, specter
    gc.collect()
    if cache_device.startswith('cuda'):
        import torch
        torch.cuda.empty_cache()

    chunks = [[] for _ in args.devices]
    for query_id, query_row in queries.iterrows():
        chunks[query_id % len(chunks)].append((query_id, query_row.to_dict()))

    jobs = []
    for device, chunk in zip(args.devices, chunks):
        if not chunk:
            continue
        worker_candidates = {query_id: candidates[query_id] for query_id, _ in chunk}
        worker_bibcodes = set(pd.concat(list(worker_candidates.values()))['bibcode'])
        worker_names = set()
        for candidate in worker_candidates.values():
            worker_names.update(
                name for name in make_author_mentions(candidate)['author_name']
                if isinstance(name, str)
            )
        jobs.append((
            device, chunk, worker_candidates,
            {key: paper_cache[key] for key in worker_bibcodes},
            {key: author_cache[key] for key in worker_names},
            args.checkpoint,
        ))

    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=len(jobs), mp_context=context) as pool:
        parts = list(pool.map(pipeline_worker, jobs))

    save_results(parts, args.output)
    print(f'Saved rankings for {len(queries):,} queries to {args.output}')


if __name__ == '__main__':
    main()
