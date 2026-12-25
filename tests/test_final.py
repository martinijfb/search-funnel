import json

import numpy as np
import pandas as pd
import pytest

from searchfunnel.eval.failures import CASES, draw
from searchfunnel.eval.final import FINAL_DIR, LOSSES, full_matches, ndcg_losses
from searchfunnel.eval.metrics import ndcg_at_k
from searchfunnel.eval.trec import read_run, write_run
from searchfunnel.paths import REPORTS
from searchfunnel.retrieval.bm25 import BM25Index

RELS = {"e1": 3.0, "e2": 3.0, "s1": 2.0, "i1": 0.0}


def test_losses_are_zero_for_a_perfect_ranking():
    docs = ["e1", "e2", "s1", "i1"]
    assert sum(ndcg_losses(RELS, docs, docs, docs).values()) == pytest.approx(0)


def test_each_mistake_lands_in_its_own_part():
    perfect = ["e1", "e2", "s1"]
    cases = {
        "retrieval": (["e1", "s1"], ["e1", "s1"], ["e1", "s1"]),  # e2 never retrieved
        "l1_cut": (perfect, ["e1", "s1"], ["e1", "s1"]),  # e2 left out of L1's top
        "l2_order": (perfect, perfect, ["s1", "e1", "e2"]),
        "unjudged": ([*perfect, "u"], [*perfect, "u"], ["u", *perfect]),
    }
    for part, lists in cases.items():
        lost = ndcg_losses(RELS, *lists)
        assert lost[part] > 0.01, part
        assert sum(v for k, v in lost.items() if k != part) == pytest.approx(0), part


def test_losses_add_up_and_are_never_negative():
    rng = np.random.default_rng(0)
    for _ in range(200):
        docs = [f"d{i}" for i in range(40)]
        judged = rng.choice(docs, 12, replace=False)
        rels = {d: float(g) for d, g in zip(judged, rng.integers(0, 4, 12), strict=True)}
        rels["never_retrieved"] = 3.0
        l1 = rng.permutation(docs[:30]).tolist()
        final = rng.permutation(l1[:15]).tolist() + l1[15:]
        lost = ndcg_losses(rels, docs[:30], l1[:15], final)
        assert tuple(lost) == LOSSES and min(lost.values()) >= -1e-12
        assert sum(lost.values()) == pytest.approx(1 - ndcg_at_k(final, rels, 10))


def test_full_matches_looks_across_fields():
    index = BM25Index.build(
        ["a", "b", "c"],
        {
            "title": ["red shoe", "red hat", "blue shoe"],
            "brand": ["acme", "shoe co", None],
            "color": [None, None, "red"],
            "bullets": [None] * 3,
            "description": [None] * 3,
        },
        workers=1,
    )
    assert full_matches(index, "red shoes") == 3  # title, title + brand, title + color
    assert full_matches(index, "acme shoe") == 1
    assert full_matches(index, "red zebra") == 0
    assert full_matches(index, "the") == 0  # only stopwords


def test_read_run_depth(tmp_path):
    write_run({"q": {"a": 3.0, "b": 2.0, "c": 1.0}}, tmp_path / "r.trec", tag="t")
    assert read_run(tmp_path / "r.trec", depth=2) == {"q": {"a": 3.0, "b": 2.0}}


def test_failure_draw_is_fixed_and_never_repeats_a_query():
    rng = np.random.default_rng(1)
    t = pd.DataFrame({"query_id": [str(i) for i in range(400)]})
    for part in LOSSES:
        t[f"lost|{part}"] = rng.random(400)
    t["bm25|ndcg@10"], t["final|ndcg@10"] = rng.random(400), rng.random(400)
    cases = draw(t)
    assert cases == draw(t.sample(frac=1, random_state=0))  # row order doesn't matter
    assert len({c["query_id"] for c in cases}) == len(cases) == sum(CASES.values())
    lost = t.set_index("query_id")
    for c in cases:
        if c["group"] != "regression":
            assert lost.loc[c["query_id"], f"lost|{c['group']}"] >= 0.5


@pytest.mark.skipif(
    not (FINAL_DIR / "per_query_test.parquet").exists(), reason="needs the final evaluation"
)
def test_the_written_failure_cases_are_the_ones_the_rule_draws():
    written = json.loads((REPORTS / "failure_cases.json").read_text())["cases"]
    drawn = draw(pd.read_parquet(FINAL_DIR / "per_query_test.parquet"))
    assert [(c["query_id"], c["group"]) for c in written] == [
        (c["query_id"], c["group"]) for c in drawn
    ]
