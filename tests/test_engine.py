"""The live engine must rank like the offline runs that the results tables come from.

Needs the full catalog, the test runs and the ONNX models; skipped without them. The engine is
loaded in a separate process: it uses faiss, and this test session may have loaded torch.
"""

import json
import subprocess
import sys

import pandas as pd
import pytest

from searchfunnel.data.esci import load_products
from searchfunnel.paths import ARTIFACTS, LTR, RUNS

N = 60
CANDIDATES = LTR / "candidates_test.parquet"  # the exact ranks the offline rankers saw
RUN_FILES = {"l1": "l1__lambdamart_zero__test", "l2": "l2__lgbm_ce_zero__test"}
# Share of ranks that must agree. Dense: products with the same text tie, in arbitrary order.
# L2: offline, the cross-encoder ran in half precision, so near-ties can swap.
FLOORS = {"bm25": 1.0, "dense": 0.995, "hybrid": 0.995, "l1": 0.995, "l2": 0.97}
needs = [
    CANDIDATES,
    ARTIFACTS / "serve" / "models" / "l2.onnx",
    *(RUNS / f"{r}.trec" for r in RUN_FILES.values()),
]

SCRIPT = """
import json, sys
import numpy as np
from searchfunnel.data.esci import load_queries
from searchfunnel.serve.catalog import FULL
from searchfunnel.serve.engine import SearchEngine

queries = load_queries("test").sample(int(sys.argv[1]), random_state=3)
engine, out = SearchEngine(FULL), {}
for q in queries.itertuples():
    docs = engine.search(q.query).docs
    out[q.query_id] = {
        s: {d.product_id: d.stages[s].rank for d in docs}
        for s in ("bm25", "dense", "hybrid", "l1", "l2")
    }
loaded = [m for m in ("torch", "lightgbm", "sklearn") if m in sys.modules]
json.dump({"loaded": loaded, "ranks": out}, sys.stdout)
"""


@pytest.fixture(scope="module")
def engine_output():
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(N)], capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout)


def offline_ranks(qids: set[str]) -> dict[str, dict]:
    """{stage: {(query_id, product_id): rank}}"""
    ids = load_products(["product_id"]).product_id.to_numpy()
    c = pd.read_parquet(CANDIDATES)
    c = c[c.query_id.isin(qids)]
    keys = list(zip(c.query_id, ids[c.row], strict=True))
    columns = {"bm25": c.bm25_rank, "dense": c.dense_rank, "hybrid": c["rank"]}
    ranks = {s: dict(zip(keys, col, strict=True)) for s, col in columns.items()}
    for stage, run in RUN_FILES.items():
        ranks[stage] = {}
        with open(RUNS / f"{run}.trec") as f:
            for line in f:
                qid, _, docid, rank, _, _ = line.split()
                if qid in qids:
                    ranks[stage][qid, docid] = int(rank)
    return ranks


@pytest.mark.skipif(not all(p.exists() for p in needs), reason="needs test runs and ONNX models")
def test_engine_ranks_like_the_offline_runs(engine_output):
    assert engine_output["loaded"] == []  # they can't share a process with faiss
    ranks = engine_output["ranks"]
    assert len(ranks) == N
    offline = offline_ranks(set(ranks))
    for stage, floor in FLOORS.items():
        pairs = [
            (rank, offline[stage].get((qid, docid)))
            for qid, stages in ranks.items()
            for docid, rank in stages[stage].items()
        ]
        # None (live) and NaN (offline) both mean "this retriever did not return it"
        same = [a == b or (a is None and (b is None or b != b)) for a, b in pairs]
        assert len(same) == 50 * N
        assert sum(same) / len(same) >= floor, stage


@pytest.mark.skipif(not all(p.exists() for p in needs), reason="needs test runs and ONNX models")
def test_engine_top_10_matches(engine_output):
    ranks = engine_output["ranks"]
    offline = offline_ranks(set(ranks))["l2"]
    top = {q: {d for d, r in stages["l2"].items() if r and r <= 10} for q, stages in ranks.items()}
    same = [all(offline[q, d] <= 10 for d in docs) and len(docs) == 10 for q, docs in top.items()]
    assert sum(same) / N >= 0.95
