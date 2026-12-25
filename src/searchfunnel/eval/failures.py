"""Draw the failure cases to write up, by rule instead of by hand.

A query fails in a group when that part of its lost NDCG@10 (see eval/final.py) is at least
MIN_LOSS, or, for "regression", when the final list is at least MIN_DROP worse than plain BM25.
Each group gets a random sample with a fixed seed, so the cases are not cherry-picked. The reasons
are written by reading them, and are stored in reports/failure_cases.json.

Run: uv run python -m searchfunnel.eval.failures val|test    # prints every case
"""

import json
import sys

import numpy as np
import pandas as pd

from searchfunnel.data.esci import load_judgements, load_products, load_queries
from searchfunnel.eval.final import FINAL_DIR, SYSTEMS
from searchfunnel.eval.trec import ranked
from searchfunnel.paths import RUNS

SEED = 0
MIN_LOSS, MIN_DROP = 0.5, 0.3
# How many cases each group gets; groups are drawn in this order, without repeating a query
CASES = {"retrieval": 4, "l1_cut": 3, "l2_order": 3, "regression": 3, "unjudged": 2}


def failing(per_query: pd.DataFrame, group: str) -> pd.Series:
    if group == "regression":
        return per_query["bm25|ndcg@10"] - per_query["final|ndcg@10"] >= MIN_DROP
    return per_query[f"lost|{group}"] >= MIN_LOSS


def draw(per_query: pd.DataFrame) -> list[dict]:
    rng, taken, cases = np.random.default_rng(SEED), set(), []
    for group, n in CASES.items():
        pool = sorted(set(per_query.query_id[failing(per_query, group)]) - taken)
        picks = rng.choice(pool, min(n, len(pool)), replace=False).tolist()
        taken |= set(picks)
        cases += [{"query_id": q, "group": group, "pool": len(pool)} for q in picks]
    return cases


def read_ranks(system: str, split: str, qids: set[str], depth: int = 500) -> dict:
    """{query_id: {product_id: rank}} for a few queries."""
    docs: dict[str, dict[str, float]] = {}
    with open(RUNS / f"{SYSTEMS[system]}__{split}.trec") as f:
        for line in f:
            qid, _, docid, rank, score, _ = line.split()
            if qid in qids and int(rank) <= depth:
                docs.setdefault(qid, {})[docid] = float(score)
    return {q: {d: i for i, d in enumerate(ranked(s), start=1)} for q, s in docs.items()}


def main(split: str) -> None:
    per_query = pd.read_parquet(FINAL_DIR / f"per_query_{split}.parquet")
    cases = draw(per_query)
    qids = {c["query_id"] for c in cases}
    stages = ("bm25", "dense", "hybrid", "lambdamart", "final")
    ranks = {s: read_ranks(s, split, qids) for s in stages}
    judged = load_judgements(split)
    labels = {
        q: dict(zip(g.product_id, g.esci_label, strict=True))
        for q, g in judged[judged.query_id.isin(qids)].groupby("query_id")
    }
    titles = load_products(["product_id", "title", "brand"]).set_index("product_id")
    queries = load_queries(split).set_index("query_id")
    row = per_query.set_index("query_id")

    def line(q: str, d: str) -> str:
        at = "/".join(str(ranks[s].get(q, {}).get(d, "-")) for s in stages)
        t = titles.loc[d]
        return f"  [{labels[q].get(d, '?')}] {at:>20}  {t.title[:95]} | {t.brand}"

    for i, c in enumerate(cases, start=1):
        q = c["query_id"]
        r = row.loc[q]
        lost = {k: round(float(r[f"lost|{k}"]), 2) for k in list(CASES) if f"lost|{k}" in row}
        print(f"\n#{i} {c['group']} (pool {c['pool']}) {q}: {queries['query'][q]!r}")
        print(
            f"  source {queries.source[q]}, words {r['group|words']}, "
            f"full matches {r['group|full_matches']}, NDCG@10 bm25 {r['bm25|ndcg@10']:.2f} "
            f"final {r['final|ndcg@10']:.2f} judged-only {r['final|ndcg@10_judged']:.2f}, "
            f"lost {json.dumps(lost)}"
        )
        n = pd.Series(labels[q]).value_counts().to_dict()
        print(f"  judged {n}; ranks are {'/'.join(stages)}")
        print("  final top 10:")
        print("\n".join(line(q, d) for d in ranked_ids(ranks["final"][q])[:10]))
        top = set(ranked_ids(ranks["final"][q])[:10])
        missed = [d for d, x in labels[q].items() if x == "E" and d not in top][:6]
        print("  Exact products outside the top 10 (up to 6):")
        print("\n".join(line(q, d) for d in missed))


def ranked_ids(at: dict[str, int]) -> list[str]:
    return sorted(at, key=at.get)


if __name__ == "__main__":
    main(sys.argv[1])
