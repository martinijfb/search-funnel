"""The final comparison: every stage of the funnel on one split, from saved run files.

Test is used once, here. The systems, metrics, comparisons, query groups and the rule that
picks failure cases were all fixed in this file and checked on val first.

Every run is cut to its top 500, the funnel's candidate depth, so no system is judged on a
longer list than another. No model library is loaded.

Run: uv run python -m searchfunnel.eval.final val|test
Writes reports/metrics/final_<split>.json and artifacts/final/per_query_<split>.parquet.
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from searchfunnel.data.esci import load_qrels, load_queries
from searchfunnel.eval.metrics import ndcg_at_k, per_query
from searchfunnel.eval.report import save_metrics
from searchfunnel.eval.significance import paired_bootstrap
from searchfunnel.eval.trec import ranked, read_run
from searchfunnel.paths import ARTIFACTS, RUNS
from searchfunnel.retrieval.bm25 import BM25Index
from searchfunnel.retrieval.text import tokenize

DEPTH, L1_CUT = 500, 50
FINAL_DIR = ARTIFACTS / "final"

SYSTEMS = {
    "bm25": "bm25__bm25f_tuned",
    "dense": "dense__bge-small-ft60",
    "hybrid": "hybrid__bge-small-ft60",
    "pointwise": "l1__pointwise_zero",
    "lambdamart": "l1__lambdamart_zero",
    "final": "l2__lgbm_ce_zero",
    # Not steps of the funnel: what the comparisons below need
    "dense_base": "dense__bge-small",
    "ce_base": "l2__ce-minilm",
    "ce_only": "l2__ce-minilm-lambda",
}
LADDER = ("bm25", "dense", "hybrid", "pointwise", "lambdamart", "final")
# Each step against the one before it, with the metric that step is meant to improve
PRIMARY = {
    ("bm25", "dense"): "recall@500",
    ("dense", "hybrid"): "recall@500",
    ("hybrid", "pointwise"): "ndcg@10",
    ("pointwise", "lambdamart"): "ndcg@10",
    ("lambdamart", "final"): "ndcg@10",
}
SIDE = (
    ("bm25", "final"),
    ("dense_base", "dense"),  # what fine-tuning the bi-encoder bought
    ("ce_base", "ce_only"),  # what fine-tuning the cross-encoder bought
    ("lambdamart", "ce_only"),
    ("ce_only", "final"),
)
METRICS = ["recall@500", "recall@50", "ndcg@10", "mrr@10", "unjudged@10"]
TESTED = ["recall@500", "recall@50", "ndcg@10", "ndcg@10_judged", "mrr@10_exact"]
LOSSES = ("retrieval", "l1_cut", "l2_order", "unjudged")
WORKERS = 3  # a test run is ~4.5M rows


def score_system(args: tuple[str, str]) -> pd.DataFrame:
    name, split = args
    qrels, run = load_qrels(split), read_run(RUNS / f"{SYSTEMS[name]}__{split}.trec", DEPTH)
    df = per_query(qrels, run, METRICS)
    df["ndcg@10_judged"] = per_query(qrels, run, ["ndcg@10"], judged_only=True)["ndcg@10"]
    df["mrr@10_exact"] = per_query(qrels, run, ["mrr@10"], min_rel=3)["mrr@10"]
    return df


def ndcg_losses(rels: dict[str, float], candidates: list, top: list, final: list) -> dict:
    """Where one query's NDCG@10 goes. The four parts add up to 1 - NDCG@10.

    retrieval: the best order of the candidates still falls short of the ideal list
    l1_cut:    what the best order loses when only L1's top 50 is left
    l2_order:  the final order of the judged products in that top 50, against their best order
    unjudged:  products without a label in the top 10, which NDCG counts as irrelevant
    """

    def best(docs):
        return ndcg_at_k(sorted(docs, key=lambda d: -rels.get(d, 0)), rels, 10)

    in_top = set(top)
    judged_final = [d for d in final if d in rels and d in in_top]
    levels = [1.0, best(candidates), best(top)]
    levels += [ndcg_at_k(judged_final, rels, 10), ndcg_at_k(final, rels, 10)]
    return dict(zip(LOSSES, -np.diff(levels), strict=True))


def losses(split: str) -> pd.DataFrame:
    hybrid, l1, final = (
        read_run(RUNS / f"{SYSTEMS[s]}__{split}.trec", DEPTH)
        for s in ("hybrid", "lambdamart", "final")
    )
    # with fewer than 10, a product that L1 cut could still show up in the final top 10
    assert min(len(docs) for docs in l1.values()) >= L1_CUT
    rows = {
        q: ndcg_losses(rels, list(hybrid[q]), ranked(l1[q])[:L1_CUT], ranked(final[q]))
        for q, rels in load_qrels(split).items()
        if any(g > 0 for g in rels.values())
    }
    return pd.DataFrame.from_dict(rows, orient="index")


# ---- query groups ------------------------------------------------------------------------


def full_matches(index: BM25Index, query: str) -> int:
    """Catalog products that contain every query word, in any field."""
    hits = None
    for term in dict.fromkeys(tokenize(query)):
        has = np.zeros(index.n_docs, dtype=bool)
        for f in index.fields.values():
            if (p := f.postings(term)) is not None:
                has[p[0]] = True
        hits = has if hits is None else hits & has
    return 0 if hits is None else int(np.count_nonzero(hits))


def query_groups(split: str) -> pd.DataFrame:
    """One row per query, one column per breakdown.

    ESCI has no query frequencies, so "common or rare" is approximated by how many products
    match the whole query. It has no "hard" flag to split on either: Task 1 is already the
    hard part of ESCI, the easy queries were filtered out. `source` is how ESCI sampled it.
    """
    q = load_queries(split).set_index("query_id")
    index = BM25Index.load()
    n_match = np.array([full_matches(index, text) for text in q["query"]])
    words = q["query"].str.split().str.len()
    return pd.DataFrame(
        {
            "words": pd.cut(words, [0, 2, 4, 6, np.inf], labels=["1-2", "3-4", "5-6", "7+"]),
            "full_matches": pd.cut(
                n_match,
                [-1, 0, 9, 99, 999, np.inf],
                labels=["0", "1-9", "10-99", "100-999", "1000+"],
            ),
            "source": q.source,
        },
        index=q.index,
    ).astype(str)


def breakdown(
    frames: dict[str, pd.DataFrame], groups: pd.DataFrame, lost: pd.DataFrame, qrels
) -> list[dict]:
    n_judged = pd.Series({q: len(r) for q, r in qrels.items()})
    rows = []
    for col in groups:
        for value, g in groups.groupby(col):
            ids = g.index
            row = {"group": col, "value": value, "n": len(ids)}
            row["judged_per_query"] = float(n_judged[ids].mean())
            row["recall@500"] = float(frames["hybrid"].loc[ids, "recall@500"].mean())
            for s in ("bm25", "hybrid", "lambdamart", "final"):
                row[f"ndcg@10 {s}"] = float(frames[s].loc[ids, "ndcg@10"].mean())
                row[f"judged {s}"] = float(frames[s].loc[ids, "ndcg@10_judged"].mean())
            row["unjudged@10"] = float(frames["final"].loc[ids, "unjudged@10"].mean())
            for a in ("bm25", "lambdamart"):
                test = paired_bootstrap(
                    frames[a].loc[ids, "ndcg@10"], frames["final"].loc[ids, "ndcg@10"]
                )
                row[f"final vs {a}"] = vars(test)
            row["lost"] = lost.reindex(ids).mean().to_dict()
            rows.append(row)
    return rows


def compare(frames: dict[str, pd.DataFrame], a: str, b: str) -> list[dict]:
    out = []
    for m in TESTED:
        x, y = frames[a][m], frames[b][m]
        if not x.equals(y):  # re-rankers of the same 500 candidates share Recall@500
            out.append({"a": a, "b": b, "metric": m, **vars(paired_bootstrap(x, y))})
            out[-1]["primary"] = PRIMARY.get((a, b)) == m
    return out


def means(df: pd.DataFrame) -> dict:
    return {m: {"mean": float(df[m].mean()), "n": int(df[m].notna().sum())} for m in df}


def main(split: str) -> None:
    qrels = load_qrels(split)
    with ProcessPoolExecutor(WORKERS) as pool:
        scored = pool.map(score_system, [(s, split) for s in SYSTEMS])
        frames = dict(zip(SYSTEMS, scored, strict=True))
        lost = pool.submit(losses, split)
        groups = pool.submit(query_groups, split)
        lost, groups = lost.result(), groups.result()
    check = 1 - lost.sum(axis=1) - frames["final"]["ndcg@10"].reindex(lost.index)
    assert check.abs().max() < 1e-9, "the four losses must add up to 1 - NDCG@10"

    change = (frames["final"]["ndcg@10"] - frames["bm25"]["ndcg@10"]).dropna()

    results = {
        "systems": {s: means(df) for s, df in frames.items()},
        "tests": [t for a, b in [*PRIMARY, *SIDE] for t in compare(frames, a, b)],
        "ndcg@10_lost": lost.mean().to_dict(),
        "final_vs_bm25": {
            "better": float((change > 1e-9).mean()),
            "worse": float((change < -1e-9).mean()),
        },
        "breakdowns": breakdown(frames, groups, lost, qrels),
    }
    config = {"systems": SYSTEMS, "depth": DEPTH, "gains": "E/S/C/I = 3/2/1/0"}
    save_metrics(f"final_{split}", split, config, results)

    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    wide = pd.concat({s: df for s, df in frames.items()}, axis=1)
    wide.columns = [f"{s}|{m}" for s, m in wide]
    wide = wide.join(lost.add_prefix("lost|")).join(groups.add_prefix("group|"))
    wide.rename_axis("query_id").reset_index().to_parquet(
        FINAL_DIR / f"per_query_{split}.parquet", index=False
    )

    table = pd.DataFrame({s: df.mean() for s, df in frames.items()}).T
    print(table.round(4).to_markdown())
    cols = ["a", "b", "metric", "primary", "delta", "ci_low", "ci_high", "p_value"]
    print(pd.DataFrame(results["tests"])[cols].round(4).to_markdown(index=False))
    print(lost.mean().round(4).to_dict())
    flat = [
        {k: v["delta"] if k.startswith("final vs") else v for k, v in r.items() if k != "lost"}
        for r in results["breakdowns"]
    ]
    print(pd.DataFrame(flat).round(3).to_markdown(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
