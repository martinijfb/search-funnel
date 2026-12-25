"""Multi-field BM25 over the product catalog, scored at query time from raw term counts.

The index stores, per field, a CSC term-count matrix (docs x vocab) and doc lengths.
k1, b and field weights are applied at query time, so tuning never needs a re-index.

Two ways to combine fields:
- "sum":   sum_f w_f * BM25_f(q, d). Each field saturates on its own, so a term
           repeated in title + bullets + description is rewarded up to three times.
- "bm25f": weighted, length-normalized term counts are summed across fields *before*
           one saturation (Robertson & Zaragoza 2009). One IDF from the whole doc.

BM25 term weight (Lucene form, no (k1+1) factor; rankings are identical):
    idf(t) * tf / (tf + k1 * (1 - b + b * len / avg_len))
    idf(t) = log(1 + (N - df + 0.5) / (df + 0.5))

Build: uv run python -m searchfunnel.retrieval.bm25
"""

import json
import math
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import scipy.sparse as sp

from searchfunnel.paths import ARTIFACTS
from searchfunnel.retrieval.text import tokenize

FIELDS = ("title", "brand", "color", "bullets", "description")
INDEX_DIR = ARTIFACTS / "bm25"
CHUNK = 20_000


@dataclass
class BM25Config:
    method: Literal["sum", "bm25f"] = "bm25f"
    weights: dict[str, float] = field(default_factory=lambda: dict.fromkeys(FIELDS, 1.0))
    k1: float = 1.2
    b: dict[str, float] = field(default_factory=lambda: dict.fromkeys(FIELDS, 0.75))

    def to_dict(self) -> dict:
        return {"method": self.method, "weights": self.weights, "k1": self.k1, "b": self.b}


@dataclass
class FieldIndex:
    vocab: dict[str, int]
    tf: sp.csc_matrix  # docs x vocab, raw term counts
    doc_len: np.ndarray  # tokens per doc

    @property
    def avg_len(self) -> float:
        return float(self.doc_len.mean())

    def postings(self, term: str) -> tuple[np.ndarray, np.ndarray] | None:
        j = self.vocab.get(term)
        if j is None:
            return None
        s, e = self.tf.indptr[j], self.tf.indptr[j + 1]
        return self.tf.indices[s:e], self.tf.data[s:e]


def idf(n_docs: int, df: int) -> float:
    return math.log(1 + (n_docs - df + 0.5) / (df + 0.5))


class BM25Index:
    def __init__(self, doc_ids: np.ndarray, fields: dict[str, FieldIndex]):
        self.doc_ids = doc_ids
        self.fields = fields
        self.n_docs = len(doc_ids)
        self._norms: dict[tuple[str, float], np.ndarray] = {}

    # ---- scoring -------------------------------------------------------------------

    def _norm(self, name: str, b: float) -> np.ndarray:
        """1 - b + b * len / avg_len, cached per (field, b)."""
        key = (name, b)
        if key not in self._norms:
            f = self.fields[name]
            self._norms[key] = (1 - b + b * f.doc_len / f.avg_len).astype(np.float32)
        return self._norms[key]

    def field_scores(self, terms: list[str], name: str, k1: float, b: float) -> np.ndarray:
        """Plain BM25 on one field, for every doc (0 where no term matches)."""
        scores = np.zeros(self.n_docs, dtype=np.float32)
        norm = self._norm(name, b)
        for t in dict.fromkeys(terms):  # unique, order kept
            p = self.fields[name].postings(t)
            if p is None:
                continue
            idx, tf = p
            scores[idx] += idf(self.n_docs, len(idx)) * tf / (tf + k1 * norm[idx])
        return scores

    def _bm25f_scores(self, terms: list[str], cfg: BM25Config) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        acc = np.zeros(self.n_docs, dtype=np.float32)  # pseudo term frequency per doc
        for t in dict.fromkeys(terms):
            for name, w in cfg.weights.items():
                p = self.fields[name].postings(t) if w > 0 else None
                if p is not None:
                    idx, tf = p
                    acc[idx] += w * tf / self._norm(name, cfg.b[name])[idx]
            hit = np.flatnonzero(acc)
            if len(hit) == 0:
                continue
            ptf = acc[hit]
            scores[hit] += idf(self.n_docs, len(hit)) * ptf / (cfg.k1 + ptf)
            acc[hit] = 0
        return scores

    def scores(self, terms: list[str], cfg: BM25Config) -> np.ndarray:
        if cfg.method == "bm25f":
            return self._bm25f_scores(terms, cfg)
        total = np.zeros(self.n_docs, dtype=np.float32)
        for name, w in cfg.weights.items():
            if w > 0:
                total += w * self.field_scores(terms, name, cfg.k1, cfg.b[name])
        return total

    def search_rows(self, query: str, cfg: BM25Config, k: int = 1000):
        """(rows, scores) of the top k, unordered. Docs matching no query term never appear."""
        s = self.scores(tokenize(query), cfg)
        hit = np.flatnonzero(s)
        if len(hit) > k:
            hit = hit[np.argpartition(-s[hit], k)[:k]]
        return hit, s[hit]

    def search(self, query: str, cfg: BM25Config, k: int = 1000) -> dict[str, float]:
        """Top-k docs as {product_id: score}."""
        hit, s = self.search_rows(query, cfg, k)
        return dict(zip(self.doc_ids[hit].tolist(), s.astype(float).tolist(), strict=True))

    # ---- build / io ----------------------------------------------------------------

    @classmethod
    def build(cls, doc_ids: list[str], texts: dict[str, list[str | None]], workers: int = 8):
        fields = {}
        for name, col in texts.items():
            t0 = time.time()
            fields[name] = _build_field(col, workers)
            f = fields[name]
            print(f"  {name}: vocab {len(f.vocab):,}  nnz {f.tf.nnz:,}  ({time.time() - t0:.0f}s)")
        return cls(np.asarray(doc_ids), fields)

    def save(self, path: Path = INDEX_DIR) -> None:
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "doc_ids.npy", self.doc_ids.astype("U"))
        for name, f in self.fields.items():
            sp.save_npz(path / f"{name}.tf.npz", f.tf)
            np.save(path / f"{name}.len.npy", f.doc_len)
            (path / f"{name}.vocab.json").write_text(json.dumps(list(f.vocab)))

    @classmethod
    def load(cls, path: Path = INDEX_DIR, fields: tuple[str, ...] = FIELDS) -> "BM25Index":
        loaded = {}
        for name in fields:
            vocab = json.loads((path / f"{name}.vocab.json").read_text())
            loaded[name] = FieldIndex(
                vocab={t: i for i, t in enumerate(vocab)},
                tf=sp.load_npz(path / f"{name}.tf.npz").tocsc(),
                doc_len=np.load(path / f"{name}.len.npy"),
            )
        return cls(np.load(path / "doc_ids.npy"), loaded)


def _encode_chunk(texts: list[str | None]):
    """Tokenize a chunk into (local vocab, doc pointers, local term ids, counts, lengths)."""
    vocab: dict[str, int] = {}
    ptr, term_ids, counts, lengths = [0], [], [], []
    for text in texts:
        tokens = tokenize(text)
        lengths.append(len(tokens))
        for tok, n in Counter(tokens).items():
            term_ids.append(vocab.setdefault(tok, len(vocab)))
            counts.append(n)
        ptr.append(len(term_ids))
    return (
        list(vocab),
        np.asarray(ptr, dtype=np.int64),
        np.asarray(term_ids, dtype=np.int32),
        np.asarray(counts, dtype=np.float32),
        np.asarray(lengths, dtype=np.float32),
    )


def _build_field(texts: list[str | None], workers: int) -> FieldIndex:
    chunks = [texts[i : i + CHUNK] for i in range(0, len(texts), CHUNK)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_encode_chunk, chunks))
    else:
        parts = [_encode_chunk(c) for c in chunks]

    vocab: dict[str, int] = {}
    rows, cols, data, lengths = [], [], [], []
    offset = 0
    for local_vocab, ptr, term_ids, counts, lens in parts:
        remap = np.fromiter((vocab.setdefault(t, len(vocab)) for t in local_vocab), np.int32)
        rows.append(np.repeat(np.arange(offset, offset + len(lens), dtype=np.int32), np.diff(ptr)))
        cols.append(remap[term_ids] if len(term_ids) else term_ids)
        data.append(counts)
        lengths.append(lens)
        offset += len(lens)

    tf = sp.csr_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(offset, len(vocab)),
        dtype=np.float32,
    ).tocsc()
    return FieldIndex(vocab=vocab, tf=tf, doc_len=np.concatenate(lengths))


def main() -> None:
    from searchfunnel.data.esci import load_products

    products = load_products(["product_id", *FIELDS])
    print(f"indexing {len(products):,} products")
    t0 = time.time()
    index = BM25Index.build(products.product_id.tolist(), {f: products[f].tolist() for f in FIELDS})
    index.save()
    print(f"saved to {INDEX_DIR} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
