"""Time every stage of the funnel on the same queries, one query at a time.

torch, faiss and LightGBM can't share a process, so each command times its
stages and saves per-query ms; `combine` adds them up query by query. That sum is what the
work costs, not a measured round trip: there is no server or network in it, and BM25 and the
dense side run one after the other. Uses val queries, and nothing else should be running.

Run, in order: uv run python -m searchfunnel.eval.latency retrieval | rank | torch | combine
Writes artifacts/latency/<part>.parquet, then reports/metrics/final_latency_val.json.
"""

import json
import sys
import time

import numpy as np
import pandas as pd

from searchfunnel.data.esci import load_queries
from searchfunnel.eval.report import save_metrics
from searchfunnel.paths import ARTIFACTS, CONFIGS, LTR

OUT = ARTIFACTS / "latency"
N_WARMUP, N_TIMED = 20, 200
CANDIDATES, RERANKED, DEMO = 500, 50, 25
DEVICES = ("mps", "cpu")


def config(name: str) -> dict:
    return json.loads((CONFIGS / f"{name}.json").read_text())


def picks() -> pd.DataFrame:
    """The timed queries (index = row in the split, which is the query embedding's row)."""
    q = load_queries("val")
    return q.sample(N_WARMUP + N_TIMED, random_state=0)


def timed(steps: dict, queries: pd.DataFrame) -> pd.DataFrame:
    """Run the steps in order for each query. A step is f(query row, results so far)."""
    rows = {}
    for q in queries.itertuples():
        done, ms = {}, {}
        for name, step in steps.items():
            t0 = time.perf_counter()
            done[name] = step(q, done)
            ms[name] = (time.perf_counter() - t0) * 1000
        rows[q.query_id] = ms
    return pd.DataFrame.from_dict(rows, orient="index").iloc[N_WARMUP:]


def save(part: str, t: pd.DataFrame) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t.rename_axis("query_id").reset_index().to_parquet(OUT / f"{part}.parquet", index=False)
    print(t.quantile([0.5, 0.95]).round(1).to_markdown(), flush=True)


def retrieval() -> None:
    import faiss

    from searchfunnel.retrieval.bm25 import BM25Config, BM25Index
    from searchfunnel.retrieval.candidates import fuse_ranks, top
    from searchfunnel.retrieval.dense import DENSE_DIR, query_path
    from searchfunnel.retrieval.eval_dense import DEPTH, EF_SEARCH

    hybrid, bm25_cfg = config("hybrid"), BM25Config(**config("bm25")["bm25f"])
    index, q_emb = BM25Index.load(), np.load(query_path(hybrid["model"], "val"))
    row_of = pd.Series(np.arange(index.n_docs), index=index.doc_ids)
    id_order = np.empty(index.n_docs, dtype=np.int64)
    id_order[np.argsort(index.doc_ids)] = np.arange(index.n_docs)
    hnsw = faiss.read_index(str(DENSE_DIR / hybrid["model"] / "hnsw.faiss"))
    hnsw.hnsw.efSearch = EF_SEARCH
    faiss.omp_set_num_threads(1)

    def fuse(q, done):
        docs = done["bm25"]
        rows = row_of[sorted(docs, key=docs.get, reverse=True)].to_numpy()
        lists = fuse_ranks(rows, done["ann"][1][0])
        return top(*lists, id_order, hybrid["rrf_k"], hybrid["dense_weight"], CANDIDATES)

    steps = {
        "bm25": lambda q, _: index.search(q.query, bm25_cfg, DEPTH),
        "ann": lambda q, _: hnsw.search(q_emb[q.Index][None, :], DEPTH),
        "fuse": fuse,
    }
    save("retrieval", timed(steps, picks()))


def rank() -> None:
    import lightgbm as lgb

    from searchfunnel.features.extract import load_extractor
    from searchfunnel.ranking.eval_l2 import with_ce
    from searchfunnel.ranking.ltr import load_table
    from searchfunnel.retrieval.dense import query_path

    model_key, l2 = config("hybrid")["model"], config("l2")
    extractor, q_emb = load_extractor(model_key), np.load(query_path(model_key, "val"))
    extractor.emb = np.array(extractor.emb)  # the server keeps embeddings in memory
    queries = picks()
    ids = set(queries.query_id)
    table, top = load_table("val"), with_ce("val", l2["cross_encoder"])
    lists = dict(list(table[table.query_id.isin(ids)].groupby("query_id")))
    names = ("pointwise_zero", config("l1")["system"], f"l2_{l2['ranker']}")
    pointwise, l1, final = (lgb.Booster(model_file=LTR / f"{n}.txt") for n in names)
    # L1's features are reused at L2, so L2 only pays for its own trees
    top = {
        q: g[final.feature_name()].to_numpy()
        for q, g in top[top.query_id.isin(ids)].groupby("query_id")
    }

    def features(q, _):
        c = lists[q.query_id]
        ranks = c.bm25_rank.to_numpy(), c.dense_rank.to_numpy()
        return extractor.extract(q.query, q_emb[q.Index], c.row.to_numpy(), *ranks)

    steps = {
        "features": features,
        "pointwise": lambda q, done: pointwise.predict(done["features"], num_threads=1),
        "l1": lambda q, done: l1.predict(done["features"], num_threads=1),
        "l2": lambda q, _: final.predict(top[q.query_id], num_threads=1),
    }
    save("rank", timed(steps, queries))


def torch_stages() -> None:
    from searchfunnel.ranking.cross_encoder import load_model as load_ce
    from searchfunnel.ranking.cross_encoder import product_texts, score_pairs
    from searchfunnel.retrieval.dense import encode, load_model, spec_for

    key, ce_key = config("hybrid")["model"], config("l2")["cross_encoder"]
    prefix, queries = spec_for(key).query_prefix, picks()
    lists = pd.read_parquet(LTR / "l1_top_val.parquet")
    lists = lists[lists.query_id.isin(set(queries.query_id)) & (lists.l1_rank <= RERANKED)]
    texts = product_texts(lists.product_id)
    docs = {q: texts[g.product_id].tolist() for q, g in lists.groupby("query_id")}
    parts = []
    for on in DEVICES:
        encoder = load_model(str(ARTIFACTS / "models" / key)).to(on)
        ce = load_ce(ce_key, on=on)

        def rerank(k, ce=ce):
            return lambda q, _: score_pairs(ce, [q.query] * k, docs[q.query_id][:k], batch_size=k)

        # one stage at a time, so that a model never waits for the other's GPU work
        for name, step in {
            "encode": lambda q, _, m=encoder: encode(m, [q.query], prefix, batch_size=1),
            f"ce{RERANKED}": rerank(RERANKED),
            f"ce{DEMO}": rerank(DEMO),
        }.items():
            parts.append(timed({f"{name}_{on}": step}, queries))
    save("torch", pd.concat(parts, axis=1))


def combine() -> None:
    t = pd.concat(
        [
            pd.read_parquet(OUT / f"{p}.parquet").set_index("query_id")
            for p in ("retrieval", "rank", "torch")
        ],
        axis=1,
        join="inner",
    )
    assert len(t) == N_TIMED
    systems = {}
    for on in DEVICES:
        dense = t[f"encode_{on}"] + t.ann
        hybrid = t.bm25 + dense + t.fuse
        l1 = hybrid + t.features + t.l1
        total = {
            "bm25": t.bm25,
            "dense": dense,
            "hybrid": hybrid,
            "pointwise": hybrid + t.features + t.pointwise,
            "lambdamart": l1,
            "final": l1 + t[f"ce{RERANKED}_{on}"] + t.l2,
            f"final@{DEMO}": l1 + t[f"ce{DEMO}_{on}"] + t.l2,
        }
        systems[on] = total

    def summary(ms: pd.Series) -> dict:
        return {"p50": float(ms.quantile(0.5)), "p95": float(ms.quantile(0.95))}

    results = {
        "stages": {c: summary(t[c]) for c in t},
        "systems": {on: {s: summary(ms) for s, ms in x.items()} for on, x in systems.items()},
    }
    threads = "1 for BM25, HNSW, features and LightGBM; PyTorch's default on the CPU"
    save_metrics("final_latency_val", "val", {"queries": N_TIMED, "threads": threads}, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    {"retrieval": retrieval, "rank": rank, "torch": torch_stages, "combine": combine}[sys.argv[1]]()
