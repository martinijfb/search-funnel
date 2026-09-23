"""Tune multi-field BM25 on val, then evaluate the Phase 1 systems.

Objective: Recall@500 (E+S relevant), because 500 is the candidate depth the L1 ranker
receives. Coordinate ascent: tune one parameter at a time over a grid, keep the best,
repeat until a full pass changes nothing.

Run: uv run python -m searchfunnel.retrieval.tune_bm25
Writes configs/bm25.json (the tuned configs later phases use), reports/metrics/*.json,
reports/phase1_bm25.md, and runs/bm25__<system>__val.trec.
"""

import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from searchfunnel.data.esci import load_qrels, load_queries
from searchfunnel.eval.metrics import evaluate, per_query
from searchfunnel.eval.report import save_metrics
from searchfunnel.eval.significance import paired_bootstrap
from searchfunnel.eval.trec import write_run
from searchfunnel.paths import REPORTS, ROOT, RUNS
from searchfunnel.retrieval.bm25 import FIELDS, BM25Config, BM25Index

SPLIT = "val"
DEPTH = 1000
OBJECTIVE = "recall@500"
THREADS = 8
CONFIG_PATH = ROOT / "configs" / "bm25.json"

WEIGHT_GRID = [0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
K1_GRID = [0.5, 0.8, 1.2, 1.6, 2.0, 3.0]
B_GRID = [0.3, 0.5, 0.75, 0.9]
REPORT_METRICS = ["recall@100", "recall@500", "recall@1000", "ndcg@10", "mrr@10", "unjudged@10"]


def run_queries(index: BM25Index, queries: pd.DataFrame, cfg: BM25Config, k: int = DEPTH):
    """Returns (run, per-query latency in ms)."""

    def one(query: str):
        t0 = time.perf_counter()
        res = index.search(query, cfg, k)
        return res, (time.perf_counter() - t0) * 1000

    with ThreadPoolExecutor(THREADS) as pool:
        out = list(pool.map(one, queries["query"]))
    run = {qid: res for qid, (res, _) in zip(queries.query_id, out, strict=True)}
    return run, np.array([ms for _, ms in out])


def coordinate_ascent(index, queries, qrels, cfg: BM25Config, log: list) -> BM25Config:
    cache: dict[str, float] = {}

    def score(c: BM25Config) -> float:
        key = json.dumps(c.to_dict(), sort_keys=True)
        if key not in cache:
            run, _ = run_queries(index, queries, c)
            cache[key] = evaluate(qrels, run, [OBJECTIVE])[OBJECTIVE]["mean"]
            log.append({"config": c.to_dict(), OBJECTIVE: cache[key]})
        return cache[key]

    # title weight is fixed at 1: scaling all weights is absorbed by k1 (bm25f) or
    # doesn't change the ranking at all (sum)
    params = [("weights", f) for f in FIELDS if f != "title"] + [("k1", None)]
    params += [("b", f) for f in ("title", "bullets", "description")]
    best, best_score = cfg, score(cfg)
    for sweep in range(3):
        improved = False
        for kind, name in params:
            grid = {"weights": WEIGHT_GRID, "k1": K1_GRID, "b": B_GRID}[kind]
            for value in grid:
                cand = copy.deepcopy(best)
                if kind == "k1":
                    cand.k1 = value
                else:
                    getattr(cand, kind)[name] = value
                s = score(cand)
                if s > best_score + 1e-6:
                    best, best_score, improved = cand, s, True
            print(f"  sweep {sweep} {kind}[{name}] -> {best_score:.4f}")
        if not improved:
            break
    return best


def main() -> None:
    index = BM25Index.load()
    queries = load_queries(SPLIT)
    qrels = load_qrels(SPLIT)

    tuned, log = {}, []
    for method in ("sum", "bm25f"):
        print(f"tuning {method} on {len(queries)} {SPLIT} queries")
        t0 = time.time()
        tuned[method] = coordinate_ascent(index, queries, qrels, BM25Config(method), log)
        print(f"  best {tuned[method].to_dict()} ({time.time() - t0:.0f}s)")

    CONFIG_PATH.parent.mkdir(exist_ok=True)
    CONFIG_PATH.write_text(json.dumps({m: c.to_dict() for m, c in tuned.items()}, indent=2))
    (REPORTS / "bm25_tuning_log.json").write_text(json.dumps(log, indent=1))

    systems = {
        "title_default": BM25Config("sum", {"title": 1.0}, 1.2, {"title": 0.75}),
        "sum_default": BM25Config("sum"),
        "bm25f_default": BM25Config("bm25f"),
        "sum_tuned": tuned["sum"],
        "bm25f_tuned": tuned["bm25f"],
    }
    rows, frames = [], {}
    for name, cfg in systems.items():
        run, ms = run_queries(index, queries, cfg)
        write_run(run, RUNS / f"bm25__{name}__{SPLIT}.trec", tag=f"bm25_{name}")
        res = evaluate(qrels, run, REPORT_METRICS)
        res_exact = evaluate(qrels, run, ["recall@500"], min_rel=3)
        res_judged = evaluate(qrels, run, ["ndcg@10"], judged_only=True)
        results = {
            **res,
            "recall@500_exact": res_exact["recall@500"],
            "ndcg@10_judged": res_judged["ndcg@10"],
            "latency_ms": {
                "p50": float(np.percentile(ms, 50)),
                "p95": float(np.percentile(ms, 95)),
            },
        }
        save_metrics(f"bm25_{name}_{SPLIT}", SPLIT, {"stage": "bm25", **cfg.to_dict()}, results)
        frames[name] = per_query(qrels, run, ["recall@500"])
        rows.append(
            {
                "system": name,
                **{m: r["mean"] for m, r in results.items() if "mean" in r},
                "p50_ms": results["latency_ms"]["p50"],
                "p95_ms": results["latency_ms"]["p95"],
            }
        )
        print(name, {k: round(v, 4) for k, v in rows[-1].items() if k != "system"})

    table = pd.DataFrame(rows).set_index("system")
    sig = {
        name: paired_bootstrap(frames["title_default"]["recall@500"], frames[name]["recall@500"])
        for name in systems
        if name != "title_default"
    }
    write_report(table, sig, tuned, index, queries, qrels, systems["bm25f_tuned"])


def recall_by_group(qrels, run, queries: pd.DataFrame, by: pd.Series) -> pd.DataFrame:
    df = per_query(qrels, run, ["recall@500"]).join(
        queries.set_index("query_id")[[]].assign(g=by.values)
    )
    return df.groupby("g")["recall@500"].agg(["mean", "count"])


def write_report(table, sig, tuned, index, queries, qrels, best_cfg) -> None:
    run, _ = run_queries(index, queries, best_cfg)
    n_words = (
        queries["query"].str.split().str.len().clip(upper=7).astype(str).str.replace("7", "7+")
    )
    by_len = recall_by_group(qrels, run, queries, n_words)
    by_source = recall_by_group(qrels, run, queries, queries["source"])

    lines = [
        "# Phase 1: lexical retrieval (BM25)",
        "",
        f"Split: {SPLIT} ({len(queries):,} queries). Relevant = Exact or Substitute unless noted. "
        f"Tuned by coordinate ascent on {OBJECTIVE}. NDCG@10 counts unjudged products as "
        "irrelevant; `ndcg@10_judged` drops them first.",
        "",
        "## Systems",
        "",
        table.round(4).to_markdown(),
        "",
        "Recall@500 vs title-only BM25 (paired bootstrap):",
        "",
    ]
    for name, r in sig.items():
        lines.append(
            f"- {name}: {r.delta:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}], p={r.p_value:.4f}"
        )
    lines += [
        "",
        "## Tuned configs",
        "",
        "```json",
        json.dumps({m: c.to_dict() for m, c in tuned.items()}, indent=2),
        "```",
        "",
        "## Best system (bm25f_tuned) Recall@500 by query length (words)",
        "",
        by_len.round(4).to_markdown(),
        "",
        "## Best system Recall@500 by ESCI query source",
        "",
        by_source.round(4).to_markdown(),
        "",
    ]
    (REPORTS / "phase1_bm25.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
