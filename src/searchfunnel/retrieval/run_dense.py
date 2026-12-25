"""Write an HNSW run (depth 1000) for any dense model and split.

The funnel's own bi-encoder gets its run from retrieval/candidates.py; this is for the models it
is compared with. faiss process: needs `dense queries <key> <split>` first.

Run: uv run python -m searchfunnel.retrieval.run_dense bge-small test
"""

import sys

import faiss
import numpy as np

from searchfunnel.data.esci import load_products, load_queries
from searchfunnel.eval.trec import write_run
from searchfunnel.paths import RUNS
from searchfunnel.retrieval.dense import DENSE_DIR, query_path, search
from searchfunnel.retrieval.eval_dense import DEPTH, EF_SEARCH


def main(key: str, split: str) -> None:
    qids = load_queries(split).query_id.tolist()
    q_emb = np.load(query_path(key, split))
    assert len(q_emb) == len(qids)
    hnsw = faiss.read_index(str(DENSE_DIR / key / "hnsw.faiss"))
    hnsw.hnsw.efSearch = EF_SEARCH
    run = search(hnsw, load_products(["product_id"]).product_id.to_numpy(), qids, q_emb, DEPTH)
    write_run(run, RUNS / f"dense__{key}__{split}.trec", tag=f"dense_{key}")
    print(f"{key} {split}: {len(run):,} queries")


if __name__ == "__main__":
    main(*sys.argv[1:])
