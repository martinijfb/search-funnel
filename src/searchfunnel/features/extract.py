"""Ranking features for (query, candidate) pairs. The only implementation: offline training
(features/build.py) and the online server both call `FeatureExtractor.extract`.

Rules that keep offline and online identical:
- A doc's features depend on the query and that doc only, never on the other candidates.
- Everything is computed from the BM25 index, the product table, the catalog embeddings and
  the two retriever ranks. No product-ID or judgement-derived features (they would leak:
  32,582 products are judged in both train and test).
- Missing is NaN (LightGBM learns a direction for it), not a made-up number.

No torch and no faiss here: the query embedding comes in as an array.
"""

from collections import Counter
from functools import lru_cache

import numpy as np

from searchfunnel.retrieval.bm25 import FIELDS, BM25Config, BM25Index, idf
from searchfunnel.retrieval.fusion import rrf_from_ranks
from searchfunnel.retrieval.text import tokenize

# name -> group. Groups are the unit of the ablation study. Order = column order.
FEATURE_GROUPS: dict[str, str] = {
    "bm25f": "bm25",
    **{f"bm25_{f}": "bm25" for f in FIELDS},
    "cosine": "dense",
    "bm25_rank": "ranks",
    "dense_rank": "ranks",
    "rrf": "ranks",
    "cov_title": "coverage",
    "cov_any": "coverage",
    "idf_cov_title": "coverage",
    "idf_cov_any": "coverage",
    "missing_idf_title": "coverage",
    "phrase_title": "phrase",
    "bigram_title": "phrase",
    "brand_match": "brand_color",
    "brand_conflict": "brand_color",
    "color_match": "brand_color",
    "color_conflict": "brand_color",
    "number_cov_title": "numbers",
    "q_len": "query",
    "q_idf_mean": "query",
    "q_idf_max": "query",
    "q_negation": "query",
    "q_has_brand": "query",
    "title_len": "doc",
    "bullets_len": "doc",
    "description_len": "doc",
}
FEATURES = list(FEATURE_GROUPS)
_COL = {name: i for i, name in enumerate(FEATURES)}

NEGATIONS = frozenset({"no", "not", "without", "non"})
MIN_BRAND_PRODUCTS = 20  # a brand must have this many products to be recognised in a query
MIN_COLOR_PRODUCTS = 1000
MAX_BRAND_TOKENS = 4
NOT_COLORS = frozenset({"color", "shown", "assort"})  # stems of filler values in the color field


def contains_seq(seq: list[str] | tuple, sub: list[str] | tuple) -> bool:
    n = len(sub)
    return n > 0 and any(tuple(seq[i : i + n]) == tuple(sub) for i in range(len(seq) - n + 1))


class FeatureExtractor:
    def __init__(
        self,
        index: BM25Index,
        titles,
        brands,
        colors,
        emb: np.ndarray,
        bm25_cfg: BM25Config,
        rrf_k: float,
        dense_weight: float,
        min_brand_products: int = MIN_BRAND_PRODUCTS,
        min_color_products: int = MIN_COLOR_PRODUCTS,
    ):
        """titles / brands / colors / emb share the row order of the index."""
        assert len(titles) == len(brands) == len(colors) == len(emb) == index.n_docs
        self.index, self.emb, self.cfg = index, emb, bm25_cfg
        self.titles, self.brands, self.colors = titles, brands, colors
        self.rrf_k, self.dense_weight = rrf_k, dense_weight
        self.tokens = lru_cache(maxsize=500_000)(lambda text: tuple(tokenize(text)))
        self.doc_freq = lru_cache(maxsize=200_000)(self._doc_freq)

        n_brand, n_color = Counter(), Counter()
        for text, n in Counter(b for b in brands if isinstance(b, str)).items():
            n_brand[tuple(tokenize(text))] += n
        for text, n in Counter(c for c in colors if isinstance(c, str)).items():
            toks = tokenize(text)
            if len(toks) == 1:
                n_color[toks[0]] += n
        self.known_colors = {
            c for c, n in n_color.items() if n >= min_color_products and c not in NOT_COLORS
        }
        # "Red" is also a brand name, but in a query it is nearly always the color
        self.known_brands = {
            b
            for b, n in n_brand.items()
            if b and n >= min_brand_products and not (len(b) == 1 and b[0] in self.known_colors)
        }

    # ---- lookups ---------------------------------------------------------------------

    def _doc_freq(self, term: str) -> int:
        """Docs containing the term in any BM25F field: the df that BM25F's IDF uses."""
        rows = [
            p[0]
            for f, w in self.cfg.weights.items()
            if w > 0 and (p := self.index.fields[f].postings(term)) is not None
        ]
        if len(rows) <= 1:
            return len(rows[0]) if rows else 0
        seen = np.zeros(self.index.n_docs, dtype=bool)  # much faster than sorting a union
        for r in rows:
            seen[r] = True
        return int(np.count_nonzero(seen))

    def _tf(self, field: str, term: str, rows: np.ndarray) -> tuple[np.ndarray, int]:
        """(term count in each candidate's field, the field's document frequency)."""
        p = self.index.fields[field].postings(term)
        if p is None:
            return np.zeros(len(rows), dtype=np.float32), 0
        idx, tf = p  # idx is sorted, so look the candidates up instead of scanning postings
        pos = np.minimum(np.searchsorted(idx, rows), len(idx) - 1)
        return np.where(idx[pos] == rows, tf[pos], 0).astype(np.float32), len(idx)

    def query_brands(self, q: tuple[str, ...]) -> set[tuple[str, ...]]:
        """Known brands named in the query; the longest match wins ("ray ban" over "ray")."""
        found, i = set(), 0
        while i < len(q):
            for n in range(min(MAX_BRAND_TOKENS, len(q) - i), 0, -1):
                if q[i : i + n] in self.known_brands:
                    found.add(q[i : i + n])
                    i += n - 1
                    break
            i += 1
        return found

    # ---- features --------------------------------------------------------------------

    def extract(
        self,
        query: str,
        q_emb: np.ndarray,
        rows: np.ndarray,
        bm25_rank: np.ndarray,
        dense_rank: np.ndarray,
    ) -> np.ndarray:
        """float32 matrix (len(rows), len(FEATURES)). Ranks are 1-based, NaN = not retrieved."""
        rows = np.asarray(rows)
        X = np.full((len(rows), len(FEATURES)), np.nan, dtype=np.float32)

        def put(name: str, values) -> None:
            X[:, _COL[name]] = values

        q = self.tokens(query)
        terms = list(dict.fromkeys(q))
        n_docs = self.index.n_docs
        idfs = np.array([idf(n_docs, self.doc_freq(t)) for t in terms], dtype=np.float32)

        # Term counts per field, then everything lexical is arithmetic on them.
        tf = {f: np.zeros((len(terms), len(rows)), dtype=np.float32) for f in FIELDS}
        ptf = np.zeros((len(terms), len(rows)), dtype=np.float32)
        for f in FIELDS:
            norm = self.index._norm(f, self.cfg.b[f])[rows]
            score = np.zeros(len(rows), dtype=np.float32)
            for i, t in enumerate(terms):
                tf[f][i], df = self._tf(f, t, rows)
                if df:
                    score += idf(n_docs, df) * tf[f][i] / (tf[f][i] + self.cfg.k1 * norm)
            put(f"bm25_{f}", score)
            ptf += self.cfg.weights[f] * tf[f] / norm
        put("bm25f", (idfs[:, None] * ptf / (self.cfg.k1 + ptf)).sum(0))

        put("cosine", np.asarray(self.emb[rows], dtype=np.float32) @ q_emb)
        put("bm25_rank", bm25_rank)
        put("dense_rank", dense_rank)
        put("rrf", rrf_from_ranks([bm25_rank, dense_rank], self.rrf_k, [1.0, self.dense_weight]))

        if terms:
            in_title = tf["title"] > 0
            in_any = np.any([tf[f] > 0 for f in FIELDS], axis=0)
            put("cov_title", in_title.mean(0))
            put("cov_any", in_any.mean(0))
            put("idf_cov_title", (idfs[:, None] * in_title).sum(0) / idfs.sum())
            put("idf_cov_any", (idfs[:, None] * in_any).sum(0) / idfs.sum())
            put("missing_idf_title", np.where(in_title, 0, idfs[:, None]).max(0))
            numeric = np.array([any(c.isdigit() for c in t) for t in terms])
            if numeric.any():
                put("number_cov_title", in_title[numeric].mean(0))
            put("q_idf_mean", idfs.mean())
            put("q_idf_max", idfs.max())

        q_brands = self.query_brands(q)
        q_colors = set(q) & self.known_colors
        bigrams = list(zip(q, q[1:], strict=False))
        for i, r in enumerate(rows):
            title = self.tokens(self.titles[r])
            X[i, _COL["phrase_title"]] = contains_seq(title, q)
            if bigrams:
                title_bigrams = set(zip(title, title[1:], strict=False))
                X[i, _COL["bigram_title"]] = sum(b in title_bigrams for b in bigrams) / len(bigrams)
            brand, color = self.brands[r], self.colors[r]
            if isinstance(brand, str) and (b := self.tokens(brand)):
                X[i, _COL["brand_match"]] = contains_seq(q, b)
                X[i, _COL["brand_conflict"]] = bool(q_brands) and b not in q_brands
            if q_colors and isinstance(color, str) and (c := set(self.tokens(color))):
                X[i, _COL["color_match"]] = bool(q_colors & c)
                X[i, _COL["color_conflict"]] = not q_colors & (c | set(title))

        put("q_len", len(q))
        put("q_negation", bool(NEGATIONS & set(q)))
        put("q_has_brand", bool(q_brands))
        for f in ("title", "bullets", "description"):
            put(f"{f}_len", self.index.fields[f].doc_len[rows])
        return X


def load_extractor(model_key: str) -> FeatureExtractor:
    """The extractor over the full catalog, with the tuned retrieval configs."""
    from searchfunnel.data.esci import load_products
    from searchfunnel.retrieval.dense import DENSE_DIR

    products = load_products(["product_id", "title", "brand", "color"])
    emb = np.load(DENSE_DIR / model_key / "emb.f16.npy", mmap_mode="r")
    extractor, cfg = make_extractor(BM25Index.load(), products, emb)
    assert cfg["model"] == model_key
    return extractor


def make_extractor(index: BM25Index, products, emb) -> tuple[FeatureExtractor, dict]:
    """Any catalog with the tuned configs. Also returns the hybrid config."""
    import json

    from searchfunnel.paths import CONFIGS

    assert (index.doc_ids == products.product_id.to_numpy().astype(str)).all()
    hybrid = json.loads((CONFIGS / "hybrid.json").read_text())
    extractor = FeatureExtractor(
        index,
        *(products[c].astype(object).to_numpy() for c in ("title", "brand", "color")),
        emb=emb,
        bm25_cfg=BM25Config(**json.loads((CONFIGS / "bm25.json").read_text())["bm25f"]),
        rrf_k=hybrid["rrf_k"],
        dense_weight=hybrid["dense_weight"],
    )
    return extractor, hybrid
