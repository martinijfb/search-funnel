"""Evaluate dense retrieval and BM25 + dense hybrids on val.

For each model: HNSW run (depth 1000), exact (flat) run to measure what the ANN index
loses, latency, then RRF with tuned BM25F. Writes runs/, reports/metrics/*.json and
reports/phase2_dense.md.

This process loads faiss only (never torch, see retrieval/dense.py). Query embeddings
come from `python -m searchfunnel.retrieval.dense queries <key> val` run beforehand.

Run: uv run python -m searchfunnel.retrieval.eval_dense minilm bge-small [bge-small-ft]
"""

import json
import sys
import time

import faiss
import numpy as np
import pandas as pd

from searchfunnel.data.esci import load_products, load_qrels, load_queries
from searchfunnel.eval.metrics import evaluate, per_query
from searchfunnel.eval.report import save_metrics
from searchfunnel.eval.significance import paired_bootstrap
from searchfunnel.eval.trec import read_run, write_run
from searchfunnel.paths import REPORTS, RUNS
from searchfunnel.retrieval.dense import DENSE_DIR, build_flat, query_path, search
from searchfunnel.retrieval.fusion import rrf, union

SPLIT = "val"
DEPTH = 1000
EF_SEARCH = 1000  # >= DEPTH; at 256, only 72% of the top 1000 matched exact search
METRICS = ["recall@100", "recall@500", "recall@1000", "ndcg@10", "unjudged@10"]
RRF_K_GRID = [10, 30, 60, 100, 200, 400]
RRF_W_GRID = [0.5, 1.0, 1.5, 2.0]  # weight on dense, BM25 fixed at 1


def ann_latency_ms(index, q_emb: np.ndarray, n: int = 200) -> dict:
    """Single-query HNSW latency (batch of 1, 1 FAISS thread)."""
    faiss.omp_set_num_threads(1)
    ms = []
    for e in q_emb[:n]:
        t0 = time.perf_counter()
        index.search(e[None, :], DEPTH)
        ms.append((time.perf_counter() - t0) * 1000)
    faiss.omp_set_num_threads(0)  # back to default
    return {"ann_p50": float(np.percentile(ms, 50)), "ann_p95": float(np.percentile(ms, 95))}


def summarize(qrels, run) -> dict:
    res = evaluate(qrels, run, METRICS)
    res["recall@500_exact"] = evaluate(qrels, run, ["recall@500"], min_rel=3)["recall@500"]
    res["ndcg@10_judged"] = evaluate(qrels, run, ["ndcg@10"], judged_only=True)["ndcg@10"]
    return res


def main(keys: list[str]) -> None:
    queries, qrels = load_queries(SPLIT), load_qrels(SPLIT)
    qids = queries.query_id.tolist()
    doc_ids = load_products(["product_id"]).product_id.to_numpy()
    bm25 = read_run(RUNS / "bm25__bm25f_tuned__val.trec")

    rows = {"bm25f_tuned": summarize(qrels, bm25)}
    runs = {"bm25f_tuned": bm25}
    extra = {}
    for key in keys:
        print(f"== {key}", flush=True)
        q_emb = np.load(query_path(key, SPLIT))
        assert len(q_emb) == len(qids)
        emb = np.load(DENSE_DIR / key / "emb.f16.npy").astype(np.float32)

        hnsw = faiss.read_index(str(DENSE_DIR / key / "hnsw.faiss"))
        hnsw.hnsw.efSearch = EF_SEARCH
        run = search(hnsw, doc_ids, qids, q_emb, DEPTH)
        exact = search(build_flat(emb), doc_ids, qids, q_emb, DEPTH)
        del emb

        overlap = np.mean([len(set(run[q]) & set(exact[q])) / max(len(exact[q]), 1) for q in qids])
        extra[key] = {
            "ann_overlap@1000_vs_exact": float(overlap),
            "exact_recall@500": evaluate(qrels, exact, ["recall@500"])["recall@500"]["mean"],
            **json.loads((DENSE_DIR / key / f"queries_{SPLIT}.latency.json").read_text()),
            **ann_latency_ms(hnsw, q_emb),
        }
        print(f"   {extra[key]}", flush=True)

        runs[f"dense_{key}"] = run
        rows[f"dense_{key}"] = summarize(qrels, run)
        write_run(run, RUNS / f"dense__{key}__{SPLIT}.trec", tag=f"dense_{key}")
        save_metrics(
            f"dense_{key}_{SPLIT}",
            SPLIT,
            {"stage": "dense", "model": key, "ef_search": EF_SEARCH, **extra[key]},
            rows[f"dense_{key}"],
        )

        # RRF: small grid on val, objective Recall@500
        best = max(
            ((k, w) for k in RRF_K_GRID for w in RRF_W_GRID),
            key=lambda kw: evaluate(
                qrels, rrf([bm25, run], k=kw[0], weights=[1.0, kw[1]], depth=500), ["recall@500"]
            )["recall@500"]["mean"],
        )
        hybrid = rrf([bm25, run], k=best[0], weights=[1.0, best[1]], depth=DEPTH)
        name = f"hybrid_{key}"
        runs[name] = hybrid
        rows[name] = summarize(qrels, hybrid)
        extra[name] = {"rrf_k": best[0], "dense_weight": best[1]}
        write_run(hybrid, RUNS / f"hybrid__{key}__{SPLIT}.trec", tag=name)
        save_metrics(
            f"{name}_{SPLIT}", SPLIT, {"stage": "hybrid", "model": key, **extra[name]}, rows[name]
        )

        u = union([bm25, run], depth=500)
        extra[key]["union@500_recall"] = evaluate(qrels, u, ["recall@1000"])["recall@1000"]["mean"]
        extra[key]["union@500_size"] = float(np.mean([len(v) for v in u.values()]))
        print(
            f"   hybrid {extra[name]} recall@500 {rows[name]['recall@500']['mean']:.4f}", flush=True
        )

    write_report(queries, qrels, rows, runs, extra)


def write_report(queries, qrels, rows, runs, extra) -> None:
    table = pd.DataFrame({n: {m: r["mean"] for m, r in res.items()} for n, res in rows.items()}).T
    frames = {n: per_query(qrels, r, ["recall@500"])["recall@500"] for n, r in runs.items()}
    lines = [
        "# Phase 2: dense retrieval and hybrid",
        "",
        f"Split: {SPLIT} ({len(queries):,} queries). Relevant = Exact or Substitute. HNSW "
        f"(M=32, efConstruction=200, efSearch={EF_SEARCH}). Hybrid = RRF of BM25F (tuned) and "
        "dense, with k and dense weight tuned on val Recall@500.",
        "",
        "## Systems",
        "",
        table.round(4).to_markdown(),
        "",
        "## Recall@500 vs BM25F (paired bootstrap)",
        "",
    ]
    for n, s in frames.items():
        if n != "bm25f_tuned":
            r = paired_bootstrap(frames["bm25f_tuned"], s)
            lines.append(
                f"- {n}: {r.delta:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}], p={r.p_value:.4f}"
            )
    lines += [
        "",
        "## ANN quality, latency, union recall",
        "",
        "```json",
        json.dumps(extra, indent=2),
        "```",
        "",
    ]

    # Which queries does dense rescue? Zero-recall BM25 queries and what dense does on them.
    zero = frames["bm25f_tuned"][frames["bm25f_tuned"] == 0].index
    lines += [f"## BM25 zero-recall queries ({len(zero)}): Recall@500 by system", ""]
    lines.append(
        pd.DataFrame({n: s.loc[zero] for n, s in frames.items()}).mean().round(4).to_markdown()
    )
    lines.append("")
    (REPORTS / "phase2_dense.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
