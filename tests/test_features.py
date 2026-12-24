import json

import numpy as np
import pytest

from searchfunnel.features.extract import FEATURE_GROUPS, FEATURES, FeatureExtractor, contains_seq
from searchfunnel.paths import CONFIGS, LTR
from searchfunnel.retrieval.bm25 import FIELDS, BM25Config, BM25Index
from searchfunnel.retrieval.text import tokenize

DOCS = [
    # title, brand, color, bullets, description
    ("Nike red running shoes size 10", "Nike", "Red", "light running shoes", None),
    ("Blue running shorts", "Adidas", "Blue", "breathable shorts", "shorts for running"),
    ("Under Armour shoes red", "Under Armour", None, None, "red shoes"),
    ("Trail shoes", None, "Red/Grey", "red and grey trail running shoes shoes", None),
    ("Garden hose", "Generic", "Green", None, "a hose"),
]
CFG = BM25Config(
    weights={"title": 1.0, "brand": 1.0, "color": 0.75, "bullets": 0.2, "description": 0.1},
    k1=0.5,
    b={"title": 0.9, "brand": 0.75, "color": 0.75, "bullets": 0.75, "description": 0.3},
)
EMB = np.random.default_rng(0).normal(size=(len(DOCS), 8)).astype(np.float32)
Q_EMB = np.ones(8, dtype=np.float32)


@pytest.fixture(scope="module")
def fx():
    columns = {f: [doc[i] for doc in DOCS] for i, f in enumerate(FIELDS)}
    index = BM25Index.build([f"p{i}" for i in range(len(DOCS))], columns, workers=1)
    return FeatureExtractor(
        index,
        columns["title"],
        columns["brand"],
        columns["color"],
        EMB,
        CFG,
        rrf_k=60,
        dense_weight=1.5,
        min_brand_products=1,
        min_color_products=1,
    )


def features(fx, query, rows=None):
    rows = np.arange(len(DOCS)) if rows is None else np.asarray(rows)
    ranks = rows + 1.0  # tied to the doc, so subsets keep the same inputs
    X = fx.extract(query, Q_EMB, rows, ranks, ranks)
    return {name: X[:, i] for i, name in enumerate(FEATURES)}


@pytest.mark.parametrize("query", ["red running shoes", "nike shoes 10", "zzz shoes", "the"])
def test_bm25_features_equal_the_index(fx, query):
    f, terms = features(fx, query), tokenize(query)
    for name in FIELDS:
        expected = fx.index.field_scores(terms, name, CFG.k1, CFG.b[name])
        np.testing.assert_allclose(f[f"bm25_{name}"], expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(f["bm25f"], fx.index.scores(terms, CFG), rtol=1e-5, atol=1e-6)


def test_features_do_not_depend_on_other_candidates(fx):
    full = fx.extract("red shoes", Q_EMB, np.arange(5), np.arange(1.0, 6), np.arange(1.0, 6))
    for rows in ([3, 0], [2], [4, 3, 2, 1, 0]):
        rows = np.array(rows)
        part = fx.extract("red shoes", Q_EMB, rows, rows + 1.0, rows + 1.0)
        np.testing.assert_array_equal(part, full[rows])


def test_known_values(fx):
    f = features(fx, "Nike red shoes 10")
    np.testing.assert_allclose(f["cov_title"], [1, 0, 0.5, 0.25, 0])
    np.testing.assert_allclose(f["number_cov_title"], [1, 0, 0, 0, 0])
    np.testing.assert_allclose(f["brand_match"], [1, 0, 0, np.nan, 0])
    np.testing.assert_allclose(f["brand_conflict"], [0, 1, 1, np.nan, 1])
    np.testing.assert_allclose(f["color_match"], [1, 0, np.nan, 1, 0])
    np.testing.assert_allclose(f["color_conflict"], [0, 1, np.nan, 0, 1])
    np.testing.assert_allclose(f["cosine"], EMB @ Q_EMB, rtol=1e-6)
    np.testing.assert_allclose(f["rrf"], [1 / (60 + r) + 1.5 / (60 + r) for r in range(1, 6)])


def test_phrase_and_missing(fx):
    f = features(fx, "running shoes")
    np.testing.assert_array_equal(f["phrase_title"], [1, 0, 0, 0, 0])
    np.testing.assert_array_equal(f["bigram_title"], [1, 0, 0, 0, 0])
    assert np.isnan(f["number_cov_title"]).all() and np.isnan(f["color_match"]).all()
    assert np.isnan(features(fx, "shoes")["bigram_title"]).all()


def test_longest_brand_wins(fx):
    assert fx.query_brands(tuple(tokenize("under armour shoes"))) == {
        tuple(tokenize("Under Armour"))
    }
    assert contains_seq(["a", "b", "c"], ["b", "c"]) and not contains_seq(["a"], [])


def test_every_feature_has_a_group():
    assert set(FEATURES) == set(FEATURE_GROUPS) and len(set(FEATURES)) == len(FEATURES)


@pytest.mark.skipif(not (LTR / "features_val.parquet").exists(), reason="needs built artifacts")
def test_offline_table_matches_a_fresh_extraction():
    """Offline/online parity on real queries: the training table vs a direct extract() call."""
    import pandas as pd

    from searchfunnel.data.esci import load_queries
    from searchfunnel.features.extract import load_extractor
    from searchfunnel.retrieval.dense import query_path

    model = json.loads((CONFIGS / "hybrid.json").read_text())["model"]
    ex, queries = load_extractor(model), load_queries("val")
    q_emb = np.load(query_path(model, "val"))
    table = pd.read_parquet(LTR / "features_val.parquet")
    for i in np.random.default_rng(0).choice(len(queries), 25, replace=False):
        t = table[table.query_id == queries.query_id[i]].sample(frac=0.3, random_state=0)
        X = ex.extract(
            queries["query"][i],
            q_emb[i],
            t.row.to_numpy(),
            t.bm25_rank.to_numpy(),
            t.dense_rank.to_numpy(),
        )
        np.testing.assert_allclose(X, t[FEATURES].to_numpy(), rtol=1e-5, atol=1e-6)
