"""Ranking metrics, written from scratch and cross-checked against ranx / pytrec_eval.

Conventions:
- Graded gains live in the qrels (default E/S/C/I = 3/2/1/0).
- "Relevant" for binary metrics (P, R, MRR) means gain >= min_rel (default 2: E or S).
- DCG uses exponential gain 2^g - 1 by default (Burges; matches LightGBM lambdarank).
  gain="linear" uses g itself (Jarvelin & Kekalainen; matches trec_eval ndcg_cut).
- A metric that is undefined for a query (no relevant docs, IDCG = 0) is NaN and is
  left out of the mean. `evaluate` reports how many queries each mean covers.
- judged_only=True drops unjudged docs from the run before ranking ("condensed
  list"). Use it for NDCG on ESCI, where most retrieved products have no label.
- Queries in the qrels but missing from the run score 0 (not skipped).
"""

import math
import re

import numpy as np
import pandas as pd

from searchfunnel.eval.trec import Qrels, Run, ranked

METRIC_RE = re.compile(r"^(precision|recall|mrr|dcg|ndcg|unjudged)@(\d+)$")


def _gain(g: float, kind: str) -> float:
    return 2.0**g - 1.0 if kind == "exp" else g


def dcg(gains: list[float], k: int, kind: str = "exp") -> float:
    return sum(_gain(g, kind) / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def precision_at_k(ranking: list[str], rels: dict[str, float], k: int, min_rel: float) -> float:
    if not any(g >= min_rel for g in rels.values()):
        return math.nan
    return sum(rels.get(d, 0) >= min_rel for d in ranking[:k]) / k


def recall_at_k(ranking: list[str], rels: dict[str, float], k: int, min_rel: float) -> float:
    n_rel = sum(g >= min_rel for g in rels.values())
    if n_rel == 0:
        return math.nan
    return sum(rels.get(d, 0) >= min_rel for d in ranking[:k]) / n_rel


def mrr_at_k(ranking: list[str], rels: dict[str, float], k: int, min_rel: float) -> float:
    if not any(g >= min_rel for g in rels.values()):
        return math.nan
    for i, d in enumerate(ranking[:k]):
        if rels.get(d, 0) >= min_rel:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranking: list[str], rels: dict[str, float], k: int, kind: str = "exp") -> float:
    ideal = dcg(sorted(rels.values(), reverse=True), k, kind)
    if ideal == 0:
        return math.nan
    return dcg([rels.get(d, 0) for d in ranking], k, kind) / ideal


def unjudged_at_k(ranking: list[str], rels: dict[str, float], k: int) -> float:
    top = ranking[:k]
    if not top:
        return math.nan
    return sum(d not in rels for d in top) / len(top)


def per_query(
    qrels: Qrels,
    run: Run,
    metrics: list[str],
    min_rel: float = 2,
    gain: str = "exp",
    judged_only: bool = False,
) -> pd.DataFrame:
    """One row per query in `qrels`, one column per metric (e.g. "ndcg@10")."""
    parsed = []
    for m in metrics:
        match = METRIC_RE.match(m)
        if not match:
            raise ValueError(f"unknown metric {m!r}")
        parsed.append((m, match.group(1), int(match.group(2))))

    rows = {}
    for qid, rels in qrels.items():
        docs = run.get(qid, {})
        if judged_only:
            docs = {d: s for d, s in docs.items() if d in rels}
        ranking = ranked(docs)
        row = {}
        for name, kind, k in parsed:
            if kind == "precision":
                row[name] = precision_at_k(ranking, rels, k, min_rel)
            elif kind == "recall":
                row[name] = recall_at_k(ranking, rels, k, min_rel)
            elif kind == "mrr":
                row[name] = mrr_at_k(ranking, rels, k, min_rel)
            elif kind == "dcg":
                row[name] = dcg([rels.get(d, 0) for d in ranking], k, gain)
            elif kind == "ndcg":
                row[name] = ndcg_at_k(ranking, rels, k, gain)
            else:
                # Always measured on the full run, even when judged_only=True.
                row[name] = unjudged_at_k(ranked(run.get(qid, {})), rels, k)
        rows[qid] = row
    return pd.DataFrame.from_dict(rows, orient="index", columns=[m for m, _, _ in parsed])


def evaluate(qrels: Qrels, run: Run, metrics: list[str], **kwargs) -> dict[str, dict]:
    """Mean of each metric over the queries where it is defined, plus that query count."""
    df = per_query(qrels, run, metrics, **kwargs)
    return {m: {"mean": float(np.nanmean(df[m])), "n": int(df[m].notna().sum())} for m in df}
