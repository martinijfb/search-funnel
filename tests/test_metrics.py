"""Known-answer tests: every expected value is worked out by hand in the comments."""

import math

import pytest

from searchfunnel.eval.metrics import evaluate, per_query
from searchfunnel.eval.trec import ranked

L2, L3 = math.log2(2), math.log2(3)  # discounts at ranks 1..3 are 1/log2(i+1)

# q1 judged: a=E(3) b=S(2) c=I(0) d=C(1) e=S(2). Relevant (gain >= 2): a, b, e.
# Run ranking: d a x b c e   (x is unjudged)
QRELS = {
    "q1": {"a": 3, "b": 2, "c": 0, "d": 1, "e": 2},
    "q2": {"f": 0, "g": 1},  # nothing with gain >= 2
    "q3": {"h": 3},  # missing from the run
}
RUN = {
    "q1": {"d": 6, "a": 5, "x": 4, "b": 3, "c": 2, "e": 1},
    "q2": {"g": 2, "f": 1},
}
METRICS = ["precision@3", "recall@3", "recall@6", "mrr@1", "mrr@10", "ndcg@3", "unjudged@3"]


@pytest.fixture
def df():
    return per_query(QRELS, RUN, METRICS)


def test_binary_metrics(df):
    q1 = df.loc["q1"]
    assert q1["precision@3"] == pytest.approx(1 / 3)  # top 3 = d a x -> only a
    assert q1["recall@3"] == pytest.approx(1 / 3)  # 1 of 3 relevant
    assert q1["recall@6"] == pytest.approx(1.0)  # a b e all retrieved
    assert q1["mrr@1"] == 0.0  # rank 1 is d (gain 1 < 2)
    assert q1["mrr@10"] == pytest.approx(1 / 2)  # first relevant a at rank 2
    assert q1["unjudged@3"] == pytest.approx(1 / 3)  # x


def test_ndcg_exponential(df):
    # top 3 gains 1, 3, 0 -> DCG = 1/1 + 7/log2(3) + 0
    # ideal gains 3, 2, 2 -> IDCG = 7/1 + 3/log2(3) + 3/2
    expected = (1 / L2 + 7 / L3) / (7 / L2 + 3 / L3 + 3 / 2)
    assert df.loc["q1", "ndcg@3"] == pytest.approx(expected)


def test_ndcg_linear():
    df = per_query(QRELS, RUN, ["ndcg@3"], gain="linear")
    expected = (1 + 3 / L3) / (3 + 2 / L3 + 2 / 2)
    assert df.loc["q1", "ndcg@3"] == pytest.approx(expected)


def test_judged_only_drops_unjudged_before_ranking():
    df = per_query(QRELS, RUN, ["ndcg@3", "unjudged@3"], judged_only=True)
    # condensed ranking: d a b c e -> top 3 gains 1, 3, 2
    expected = (1 + 7 / L3 + 3 / 2) / (7 + 3 / L3 + 3 / 2)
    assert df.loc["q1", "ndcg@3"] == pytest.approx(expected)
    # unjudged rate still describes what the system really showed
    assert df.loc["q1", "unjudged@3"] == pytest.approx(1 / 3)


def test_query_without_relevant_docs_is_nan_for_binary_metrics(df):
    q2 = df.loc["q2"]
    assert math.isnan(q2["precision@3"])
    assert math.isnan(q2["recall@3"])
    assert math.isnan(q2["mrr@10"])
    # NDCG is still defined: g has gain 1 and is ranked first -> perfect
    assert q2["ndcg@3"] == pytest.approx(1.0)


def test_query_missing_from_run_scores_zero(df):
    q3 = df.loc["q3"]
    assert q3["recall@3"] == 0.0
    assert q3["ndcg@3"] == 0.0
    assert math.isnan(q3["unjudged@3"])  # nothing was shown


def test_evaluate_skips_nan_and_counts_queries():
    res = evaluate(QRELS, RUN, ["recall@3", "ndcg@3"])
    assert res["recall@3"] == {"mean": pytest.approx((1 / 3 + 0) / 2), "n": 2}  # q1, q3
    assert res["ndcg@3"]["n"] == 3


def test_ties_break_on_doc_id():
    assert ranked({"b": 1.0, "a": 1.0, "c": 2.0}) == ["c", "a", "b"]


def test_unknown_metric_raises():
    with pytest.raises(ValueError):
        per_query(QRELS, RUN, ["map@10"])
