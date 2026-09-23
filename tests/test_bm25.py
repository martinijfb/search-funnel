import math
import warnings

import numpy as np
import pytest

from searchfunnel.retrieval.bm25 import BM25Config, BM25Index
from searchfunnel.retrieval.text import tokenize

DOCS = {
    "p1": {"title": "red running shoes", "bullets": "lightweight shoes for running"},
    "p2": {"title": "blue running shorts", "bullets": "breathable shorts"},
    "p3": {"title": "red dress", "bullets": None},
    "p4": {"title": "trail shoes", "bullets": "red and grey trail running shoes shoes"},
}


def build(fields=("title", "bullets")):
    ids = list(DOCS)
    return BM25Index.build(ids, {f: [DOCS[d][f] for d in ids] for f in fields}, workers=1)


def test_tokenize():
    assert tokenize("<b>Running</b> Shoes, 10-in-1 café") == ["run", "shoe", "10", "1", "café"]
    assert tokenize("shoes for the kids without laces") == ["shoe", "kid", "without", "lace"]
    assert tokenize(None) == [] and tokenize(float("nan")) == []


def test_known_answer_single_field():
    index = build(("title",))
    k1, b = 1.2, 0.75
    s = index.field_scores(tokenize("red shoes"), "title", k1, b)
    # title lengths after tokenizing: p1=3 p2=3 p3=2 p4=2 -> avg 2.5; N=4
    idf_red = idf_shoe = math.log(1 + (4 - 2 + 0.5) / (2 + 0.5))  # each in 2 titles
    norm = {3: 1 - b + b * 3 / 2.5, 2: 1 - b + b * 2 / 2.5}
    p1 = idf_red / (1 + k1 * norm[3]) + idf_shoe / (1 + k1 * norm[3])
    p3 = idf_red / (1 + k1 * norm[2])
    assert s[0] == pytest.approx(p1)
    assert s[1] == 0
    assert s[2] == pytest.approx(p3)


def test_matches_bm25s_lucene():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import bm25s

    rng = np.random.default_rng(0)
    words = [f"w{i}" for i in range(60)]
    corpus = [" ".join(rng.choice(words, size=rng.integers(1, 25))) for _ in range(300)]
    index = BM25Index.build([str(i) for i in range(300)], {"title": corpus}, workers=1)
    ref = bm25s.BM25(method="lucene", k1=1.5, b=0.6)
    ref.index([tokenize(c) for c in corpus], show_progress=False)
    for q in ["w1 w2", "w3", "w10 w20 w30 w40"]:
        ours = index.field_scores(tokenize(q), "title", k1=1.5, b=0.6)
        theirs = ref.get_scores(tokenize(q))
        np.testing.assert_allclose(ours, theirs, rtol=1e-5, atol=1e-6)


def test_bm25f_with_one_field_equals_bm25():
    index = build()
    cfg = BM25Config(
        method="bm25f",
        weights={"title": 1.0, "bullets": 0.0},
        k1=1.2,
        b={"title": 0.75, "bullets": 0.75},
    )
    np.testing.assert_allclose(
        index.scores(tokenize("red running shoes"), cfg),
        index.field_scores(tokenize("red running shoes"), "title", 1.2, 0.75),
        rtol=1e-6,
    )


def test_sum_is_weighted_sum_of_fields():
    index = build()
    cfg = BM25Config(
        method="sum",
        weights={"title": 2.0, "bullets": 0.5},
        k1=1.2,
        b={"title": 0.5, "bullets": 0.9},
    )
    terms = tokenize("red running shoes")
    expected = 2.0 * index.field_scores(terms, "title", 1.2, 0.5) + 0.5 * index.field_scores(
        terms, "bullets", 1.2, 0.9
    )
    np.testing.assert_allclose(index.scores(terms, cfg), expected, rtol=1e-6)


def test_bm25f_known_answer():
    """Counts from all fields are merged before one saturation, with one doc-level IDF."""
    index = build()
    k1, b = 1.2, 0.75
    cfg = BM25Config("bm25f", {"title": 1.0, "bullets": 1.0}, k1, {"title": b, "bullets": b})
    s = index.scores(tokenize("shoes"), cfg)
    # title lens 3,3,2,2 (avg 2.5); bullets lens 3,2,0,6 (avg 2.75)
    # p4: "shoe" once in title (len 2), twice in bullets (len 6); df over docs = 2 (p1, p4)
    ptf = 1 / (1 - b + b * 2 / 2.5) + 2 / (1 - b + b * 6 / 2.75)
    expected = math.log(1 + (4 - 2 + 0.5) / (2 + 0.5)) * ptf / (k1 + ptf)
    assert s[3] == pytest.approx(expected, rel=1e-5)
    # sum mode saturates each field separately, so it scores p4 higher
    s_sum = index.scores(tokenize("shoes"), BM25Config("sum", cfg.weights, k1, cfg.b))
    assert s_sum[3] > s[3]


def test_search_returns_only_matching_docs_top_k():
    index = build()
    cfg = BM25Config(weights={"title": 1.0, "bullets": 1.0}, b={"title": 0.75, "bullets": 0.75})
    res = index.search("red", cfg, k=2)
    assert len(res) == 2 and set(res) <= {"p1", "p3", "p4"}
    assert index.search("zebra", cfg) == {}


def test_save_load_roundtrip(tmp_path):
    index = build()
    index.save(tmp_path)
    loaded = BM25Index.load(tmp_path, fields=("title", "bullets"))
    cfg = BM25Config(weights={"title": 1.0, "bullets": 0.5}, b={"title": 0.75, "bullets": 0.5})
    assert loaded.search("red running shoes", cfg) == pytest.approx(
        index.search("red running shoes", cfg)
    )
