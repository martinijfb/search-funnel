"""Combine retriever outputs.

Reciprocal rank fusion (Cormack et al. 2009): score(d) = sum_r w_r / (k + rank_r(d)).
Only ranks are used, so BM25 scores (unbounded) and cosines (-1..1) never need to be
put on one scale. A doc missing from a run gets nothing from that run.
"""

import numpy as np

from searchfunnel.eval.trec import Run, ranked


def rrf(
    runs: list[Run], k: float = 60, weights: list[float] | None = None, depth: int | None = None
) -> Run:
    weights = weights or [1.0] * len(runs)
    fused: Run = {}
    for run, w in zip(runs, weights, strict=True):
        for qid, docs in run.items():
            out = fused.setdefault(qid, {})
            for rank, docid in enumerate(ranked(docs), start=1):
                out[docid] = out.get(docid, 0.0) + w / (k + rank)
    if depth is not None:
        fused = {q: {d: docs[d] for d in ranked(docs)[:depth]} for q, docs in fused.items()}
    return fused


def rrf_from_ranks(ranks: list[np.ndarray], k: float, weights: list[float]) -> np.ndarray:
    """The same score from aligned arrays of 1-based ranks (NaN = not retrieved)."""
    return sum(
        np.nan_to_num(w / (k + np.asarray(r, dtype=np.float64)))
        for r, w in zip(ranks, weights, strict=True)
    )


def union(runs: list[Run], depth: int) -> Run:
    """Every doc in the top `depth` of any run. Score = best reciprocal rank (for ordering only)."""
    out: Run = {}
    for run in runs:
        for qid, docs in run.items():
            u = out.setdefault(qid, {})
            for rank, docid in enumerate(ranked(docs)[:depth], start=1):
                u[docid] = max(u.get(docid, 0.0), 1.0 / rank)
    return out
