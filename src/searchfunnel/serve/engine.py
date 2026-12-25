"""The whole funnel for one query, in one process: what the live API and the static export run.

No torch and no LightGBM (see serve/models.py). Every ranking decision reuses the offline code:
the same BM25, fusion, feature extraction and product text, so live results match the run files.
`tests/test_engine.py` checks that.
"""

import time
from collections.abc import Callable

import faiss
import numpy as np
import pandas as pd

from searchfunnel.eval.metrics import ndcg_at_k
from searchfunnel.features.extract import FEATURES, make_extractor
from searchfunnel.retrieval.bm25 import BM25Index
from searchfunnel.retrieval.dense import DEPTH, EF_SEARCH, doc_text
from searchfunnel.retrieval.fusion import fuse_ranks, id_order_of, rrf_from_ranks, top
from searchfunnel.serve.catalog import Catalog
from searchfunnel.serve.models import CrossEncoder, QueryEncoder, Trees
from searchfunnel.serve.schema import DocTrace, SearchResponse, Stage, StagePosition

CANDIDATES, L1_KEEP, FINAL = 500, 50, 10
MIN_REL = 2  # Exact or Substitute
GAINS = {"E": 3, "S": 2, "C": 1, "I": 0}
STAGES = {
    "bm25": "BM25F",
    "dense": "Fine-tuned bge-small (HNSW)",
    "hybrid": "Hybrid (RRF)",
    "l1": "LightGBM LambdaMART",
    "l2": "LightGBM + cross-encoder",
}


class Clock:
    def __init__(self):
        self.ms: dict[str, float] = {}

    def __call__(self, name: str, step: Callable):
        t0 = time.perf_counter()
        out = step()
        self.ms[name] = self.ms.get(name, 0.0) + (time.perf_counter() - t0) * 1000
        return out


class SearchEngine:
    def __init__(self, catalog: Catalog):
        columns = ["product_id", "title", "brand", "color", "bullets"]
        products = pd.read_parquet(catalog.products, columns=columns)
        self.index = BM25Index.load(catalog.bm25)
        emb = np.load(catalog.dense / "emb.f16.npy")
        self.extractor, self.hybrid = make_extractor(self.index, products, emb)
        self.bullets = products.bullets.astype(object).to_numpy()
        self.ids = self.index.doc_ids
        self.id_order = id_order_of(self.ids)
        self.row_of = dict(zip(self.ids.tolist(), range(len(self.ids)), strict=True))
        self.hnsw = faiss.read_index(str(catalog.dense / "hnsw.faiss"))
        self.hnsw.hnsw.efSearch = EF_SEARCH
        assert self.hnsw.ntotal == len(self.ids) == len(emb)
        self.encoder = QueryEncoder(catalog.models)
        self.cross_encoder = CrossEncoder(catalog.models)
        self.l1, self.l2 = Trees(catalog.models, "l1"), Trees(catalog.models, "l2")
        assert self.l1.features == FEATURES
        assert self.l2.features == [*FEATURES, "ce_score"]

    # ---- the stages --------------------------------------------------------------------

    def order(self, rows: np.ndarray, scores: np.ndarray) -> np.ndarray:
        """Positions by descending score; ties break on product id, as in `trec.ranked`."""
        return np.lexsort((self.id_order[rows], -np.asarray(scores, dtype=np.float64)))

    def bm25(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        rows, scores = self.index.search_rows(query, self.extractor.cfg, DEPTH)
        o = self.order(rows, scores)
        return rows[o], scores[o]

    def dense(self, q_emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scores, rows = self.hnsw.search(q_emb[None, :], DEPTH)
        found = rows[0] >= 0
        return rows[0][found], scores[0][found]

    def text(self, row: int) -> str:
        x = self.extractor
        return doc_text(x.titles[row], x.brands[row], x.colors[row], self.bullets[row])

    def search(
        self,
        query: str,
        rerank: int = L1_KEEP,
        labels: dict[str, str] | None = None,
        query_id: str | None = None,
        source: str = "live",
    ) -> SearchResponse:
        """Run the funnel. `labels` ({product_id: E/S/C/I}) adds judgements and metrics."""
        clock = Clock()
        b_rows, b_scores = clock("bm25", lambda: self.bm25(query))
        q_emb = clock("dense", lambda: self.encoder.encode(query))
        d_rows, d_scores = clock("dense", lambda: self.dense(q_emb))

        def fuse():
            rows, rb, rd = fuse_ranks(b_rows, d_rows)
            k, w = self.hybrid["rrf_k"], self.hybrid["dense_weight"]
            o = top(rows, rb, rd, self.id_order, k, w, CANDIDATES)
            return rows[o], rb[o], rd[o], rrf_from_ranks([rb[o], rd[o]], k, [1.0, w])

        rows, rb, rd, h_scores = clock("hybrid", fuse)
        X = clock("l1", lambda: self.extractor.extract(query, q_emb, rows, rb, rd))
        l1_scores = clock("l1", lambda: self.l1.predict(X))
        l1_order = clock("l1", lambda: self.order(rows, l1_scores))

        head = l1_order[: min(rerank, L1_KEEP)]
        ce = clock(
            "l2", lambda: self.cross_encoder.score(query, [self.text(r) for r in rows[head]])
        )
        l2_scores = clock("l2", lambda: self.l2.predict(np.column_stack([X[head], ce])))
        l2_order = head[self.order(rows[head], l2_scores)]

        ranked = {
            "bm25": (b_rows, b_scores),
            "dense": (d_rows, d_scores),
            "hybrid": (rows, h_scores),
            "l1": (rows[l1_order], l1_scores[l1_order]),
            "l2": (rows[l2_order], np.sort(l2_scores)[::-1]),
        }
        n = len(self.ids)
        sizes = {
            "bm25": (n, len(b_rows)),
            "dense": (n, len(d_rows)),
            "hybrid": (len(np.union1d(b_rows, d_rows)), len(rows)),
            "l1": (len(rows), min(L1_KEEP, len(rows))),
            "l2": (len(head), min(FINAL, len(head))),
        }
        final = np.concatenate([rows[l2_order], rows[l1_order[len(head) : L1_KEEP]]])
        lost = []
        if labels:
            # Compare all lists at one depth; the final list is L2's order, then the rest of L1's
            full = {s: r for s, (r, _) in ranked.items()}
            full["l2"] = np.concatenate([rows[l2_order], rows[l1_order[len(head) :]]])
            relevant = {d for d, x in labels.items() if GAINS[x] >= MIN_REL}
            shown = set(self.ids[final].tolist())
            lost = sorted(d for d in relevant - shown if d in self.row_of)
        stages = [
            Stage(
                name=s,
                label=STAGES[s],
                input_count=sizes[s][0],
                output_count=sizes[s][1],
                latency_ms=round(clock.ms[s], 2),
                metrics=self.quality(full[s], sizes[s][1], labels) if labels else None,
            )
            for s in STAGES
        ]
        at = {
            s: {int(r): (i, float(x)) for i, (r, x) in enumerate(zip(*pair, strict=True), 1)}
            for s, pair in ranked.items()
        }
        docs = [int(r) for r in final] + [self.row_of[d] for d in lost]
        return SearchResponse(
            query=query,
            query_id=query_id,
            source=source,
            stages=stages,
            docs=[self.trace(r, at, labels or {}) for r in docs],
            total_latency_ms=round(sum(clock.ms.values()), 2),
            relevant_count=len(relevant) if labels else None,
        )

    def quality(self, rows: np.ndarray, keep: int, labels: dict[str, str]) -> dict[str, float]:
        ranking = self.ids[rows[:CANDIDATES]].tolist()
        gains = {d: float(GAINS[x]) for d, x in labels.items()}
        relevant = {d for d, g in gains.items() if g >= MIN_REL}
        out = {
            "ndcg@10": ndcg_at_k(ranking, gains, 10),
            "ndcg@10_judged": ndcg_at_k([d for d in ranking if d in gains], gains, 10),
            "relevant_kept": len(relevant & set(self.ids[rows[:keep]].tolist())) / len(relevant)
            if relevant
            else float("nan"),
        }
        return {k: round(v, 4) for k, v in out.items() if not np.isnan(v)}

    def trace(self, row: int, at: dict, labels: dict[str, str]) -> DocTrace:
        x, pid = self.extractor, str(self.ids[row])
        text = [v if isinstance(v, str) and v else None for v in (x.brands[row], x.colors[row])]
        positions = {s: at[s].get(row, (None, None)) for s in STAGES}
        return DocTrace(
            product_id=pid,
            title=x.titles[row] if isinstance(x.titles[row], str) else "",
            brand=text[0],
            color=text[1],
            label=labels.get(pid),
            stages={
                s: StagePosition(rank=r, score=None if v is None else round(v, 4))
                for s, (r, v) in positions.items()
            },
        )
