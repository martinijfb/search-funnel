"""Candidate lists for the rankers: RRF of tuned BM25F and the funnel's bi-encoder, top 500.

- val: tunes RRF (k, dense weight) on Recall@500 -> configs/hybrid.json, writes the dense and
  hybrid runs and their metrics, and compares with the Phase 2 bi-encoder that was
  fine-tuned on all train queries.
- ltr: the train queries no encoder was fine-tuned on. LTR training data.
- encoder: the other train queries. Hard negatives for fine-tuning the cross-encoder.
- test: final tables only.

This process loads faiss (never torch or LightGBM). Needs the BM25 runs (run_bm25) and the
query embeddings (dense queries) of the split.

Run: uv run python -m searchfunnel.retrieval.candidates val ltr
Writes artifacts/ltr/candidates_<split>.parquet: query_id, row, bm25_rank, dense_rank, rank.
"""

import json
import sys

import faiss
import numpy as np
import pandas as pd

from searchfunnel.data.esci import (
    TRAIN_PARTS,
    load_products,
    load_qrels,
    load_queries,
    load_train_part,
)
from searchfunnel.eval.metrics import per_query
from searchfunnel.eval.report import save_metrics
from searchfunnel.eval.significance import paired_bootstrap
from searchfunnel.eval.trec import read_run, write_run
from searchfunnel.paths import CONFIGS, LTR, RUNS
from searchfunnel.retrieval.dense import DENSE_DIR, query_path
from searchfunnel.retrieval.eval_dense import DEPTH, EF_SEARCH, RRF_K_GRID, RRF_W_GRID, summarize
from searchfunnel.retrieval.fusion import rrf_from_ranks

MODEL = "bge-small-ft60"
PHASE2_MODEL = "bge-small-ft"
K = 500


def bm25_rows(path, qids: list[str], row_of: pd.Series) -> dict[str, np.ndarray]:
    """{query_id: catalog rows in rank order} from a TREC run file."""
    run = pd.read_csv(
        path,
        sep=" ",
        header=None,
        usecols=[0, 2, 3],
        names=["query_id", "q0", "product_id", "rank", "score", "tag"],
        dtype={"query_id": str, "product_id": str},
        keep_default_na=False,
    )
    run = run[run.query_id.isin(set(qids))].sort_values(["query_id", "rank"])
    run["row"] = row_of[run.product_id].to_numpy()
    return {q: g.to_numpy() for q, g in run.groupby("query_id").row}


def fuse_ranks(bm25: np.ndarray, dense: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rows, bm25_rank, dense_rank) over the union of two ranked row lists."""
    rows = np.union1d(bm25, dense)
    ranks = []
    for ranked_rows in (bm25, dense):
        r = np.full(len(rows), np.nan)
        r[np.searchsorted(rows, ranked_rows)] = np.arange(1, len(ranked_rows) + 1)
        ranks.append(r)
    return rows, ranks[0], ranks[1]


def top(rows, r_bm25, r_dense, id_order, k: float, w: float, depth: int) -> np.ndarray:
    """Positions of the best `depth` docs by RRF; ties break on product id, as in `ranked`."""
    score = rrf_from_ranks([r_bm25, r_dense], k, [1.0, w])
    return np.lexsort((id_order[rows], -score))[:depth]


def tune_rrf(lists: dict, relevant: dict[str, np.ndarray], id_order) -> dict:
    def recall(k, w):
        return np.mean(
            [
                np.isin(relevant[q], lists[q][0][top(*lists[q], id_order, k, w, K)]).mean()
                for q in relevant
            ]
        )

    grid = {(k, w): recall(k, w) for k in RRF_K_GRID for w in RRF_W_GRID}
    k, w = max(grid, key=grid.get)
    return {"model": MODEL, "rrf_k": k, "dense_weight": w, "val_recall@500": float(grid[k, w])}


def main(splits: list[str]) -> None:
    ids = load_products(["product_id"]).product_id.to_numpy().astype(str)
    row_of = pd.Series(np.arange(len(ids)), index=ids)
    id_order = np.empty(len(ids), dtype=np.int64)
    id_order[np.argsort(ids)] = np.arange(len(ids))
    hnsw = faiss.read_index(str(DENSE_DIR / MODEL / "hnsw.faiss"))
    hnsw.hnsw.efSearch = EF_SEARCH
    LTR.mkdir(parents=True, exist_ok=True)

    for split in splits:
        source = "train" if split in TRAIN_PARTS else split
        queries = load_train_part(split) if split in TRAIN_PARTS else load_queries(split)
        qids = queries.query_id.tolist()
        emb_row = pd.Series(np.arange(len(load_queries(source))), load_queries(source).query_id)
        q_emb = np.load(query_path(MODEL, source))[emb_row[qids]]
        scores, dense = hnsw.search(np.ascontiguousarray(q_emb, dtype=np.float32), DEPTH)
        bm25 = bm25_rows(RUNS / f"bm25__bm25f_tuned__{source}.trec", qids, row_of)
        none = np.array([], dtype=np.int64)
        lists = {
            q: fuse_ranks(bm25.get(q, none), d[d >= 0]) for q, d in zip(qids, dense, strict=True)
        }

        if split == "val":
            qrels = load_qrels(split)
            relevant = {
                q: row_of[[d for d, g in docs.items() if g >= 2]].to_numpy()
                for q, docs in qrels.items()
                if any(g >= 2 for g in docs.values())
            }
            cfg = tune_rrf(lists, relevant, id_order)
            (CONFIGS / "hybrid.json").write_text(json.dumps(cfg, indent=2) + "\n")
            print(cfg, flush=True)
        cfg = json.loads((CONFIGS / "hybrid.json").read_text())
        k, w = cfg["rrf_k"], cfg["dense_weight"]

        frames, hybrid = [], {}
        for q in qids:
            rows, rb, rd = lists[q]
            order = top(rows, rb, rd, id_order, k, w, DEPTH)
            score = rrf_from_ranks([rb, rd], k, [1.0, w])[order]
            hybrid[q] = dict(zip(ids[rows[order]].tolist(), score.tolist(), strict=True))
            o = order[:K]
            frames.append(
                pd.DataFrame(
                    {
                        "query_id": q,
                        "row": rows[o],
                        "bm25_rank": rb[o],
                        "dense_rank": rd[o],
                        "rank": np.arange(1, len(o) + 1),
                    }
                )
            )
        cands = pd.concat(frames, ignore_index=True)
        cands.to_parquet(LTR / f"candidates_{split}.parquet", index=False)
        print(f"{split}: {len(qids):,} queries, {len(cands):,} candidates", flush=True)
        if split in TRAIN_PARTS:
            continue

        dense_run = {
            q: dict(zip(ids[d[d >= 0]].tolist(), s[d >= 0].astype(float).tolist(), strict=True))
            for q, d, s in zip(qids, dense, scores, strict=True)
        }
        qrels = load_qrels(split)
        for stage, run in (("dense", dense_run), ("hybrid", hybrid)):
            write_run(run, RUNS / f"{stage}__{MODEL}__{split}.trec", tag=f"{stage}_{MODEL}")
            res = summarize(qrels, run)
            conf = {"stage": stage, "model": MODEL, "ef_search": EF_SEARCH}
            conf |= cfg if stage == "hybrid" else {}
            save_metrics(f"{stage}_{MODEL}_{split}", split, conf, res)
            print(stage, {m: round(r["mean"], 4) for m, r in res.items()}, flush=True)
            old_path = RUNS / f"{stage}__{PHASE2_MODEL}__{split}.trec"
            if old_path.exists():
                old = per_query(qrels, read_run(old_path), ["recall@500"])["recall@500"]
                new = per_query(qrels, run, ["recall@500"])["recall@500"]
                r = paired_bootstrap(old, new)
                print(
                    f"  Recall@500 vs {PHASE2_MODEL}: {r.delta:+.4f} "
                    f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}], p={r.p_value:.4f}"
                )


if __name__ == "__main__":
    main(sys.argv[1:] or ["val", "ltr"])
