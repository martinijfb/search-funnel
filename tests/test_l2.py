import numpy as np
import pandas as pd
import pytest

from searchfunnel.data.esci import load_judgements, load_train_part
from searchfunnel.eval.trec import ranked
from searchfunnel.paths import LTR, PROCESSED
from searchfunnel.ranking.eval_l2 import rerank, task1
from searchfunnel.ranking.l1_lists import FOLDS, fold_of, top_lists
from searchfunnel.ranking.ltr import in_holdout

needs_data = pytest.mark.skipif(
    not (PROCESSED / "queries.parquet").exists() or not (LTR / "l1_top_encoder.parquet").exists(),
    reason="needs the prepared data and l1_lists",
)


def test_rerank_only_touches_the_top_k():
    l1 = {"q": {"a": 5.0, "b": 4.0, "c": 3.0, "d": 2.0, "e": 1.0}}
    ce = {"q": {"a": -3.0, "b": 0.0, "c": 9.0, "d": 100.0}}  # d is outside k=3
    assert ranked(rerank(l1, ce, 3)["q"]) == ["c", "b", "a", "d", "e"]
    assert ranked(rerank(l1, ce, 1)["q"]) == ["a", "b", "c", "d", "e"]


def test_rerank_fails_loudly_on_a_missing_score():
    with pytest.raises(KeyError):
        rerank({"q": {"a": 2.0, "b": 1.0}}, {"q": {"a": 1.0}}, 2)


def test_top_lists_order_ties_and_depth():
    t = pd.DataFrame(
        {
            "query_id": ["q1"] * 4 + ["q2"] * 2,
            "product_id": ["d", "b", "a", "c", "x", "y"],
            "row": range(6),
            "gain": [np.nan, 3, 0, 2, 1, np.nan],
        }
    )
    top = top_lists(t, np.array([1.0, 5.0, 5.0, 0.0, 1.0, 2.0]), depth=3)
    assert top[top.query_id == "q1"].product_id.tolist() == ["a", "b", "d"]
    assert top[top.query_id == "q2"].product_id.tolist() == ["y", "x"]
    assert top[top.query_id == "q1"].l1_rank.tolist() == [1, 2, 3]


def test_folds_are_balanced_and_independent_of_the_holdout():
    q = pd.Series([str(i) for i in range(20_000)])
    fold, held = fold_of(q), in_holdout(q)
    assert set(fold) == set(range(FOLDS))
    for f in range(FOLDS):
        assert abs((fold == f).mean() - 1 / FOLDS) < 0.02
        # were the hashes shared, a fold could hold all (or none) of the early-stopping queries
        assert abs(held[fold == f].mean() - held.mean()) < 0.02


@needs_data
def test_task1_is_one_for_the_label_order():
    j = load_judgements("val")
    j["score"] = j.esci_label.map({"E": 3.0, "S": 2.0, "C": 1.0, "I": 0.0})
    best = {q: dict(zip(g.product_id, g.score, strict=True)) for q, g in j.groupby("query_id")}
    assert task1(best, "val").dropna().to_numpy() == pytest.approx(1.0)
    worst = {q: {d: -s for d, s in docs.items()} for q, docs in best.items()}
    assert task1(worst, "val").mean() < 0.8


@needs_data
@pytest.mark.parametrize("recipe", ["bce", "bce-top50", "bce-mixed"])
def test_training_pairs_come_from_the_encoder_part_only(recipe):
    from searchfunnel.training.cross_encoder import UNJUDGED_PER_QUERY, training_pairs

    pairs = training_pairs(recipe, sample=300)
    assert set(pairs.query_id) <= set(load_train_part("encoder").query_id)
    assert not set(pairs.query_id) & set(load_train_part("ltr").query_id)
    judged = load_judgements("train").set_index(["query_id", "product_id"]).esci_label
    key = pd.MultiIndex.from_frame(pairs[["query_id", "product_id"]])
    label = judged.reindex(key)
    # judged pairs keep their own gain; every added pair is unjudged and has gain 0
    known = label.notna().to_numpy()
    expected = label[known].map({"E": 3, "S": 2, "C": 1, "I": 0}).to_numpy()
    assert (pairs.gain[known].to_numpy() == expected).all()
    assert (pairs.gain[~known] == 0).all()
    added = pairs[~known].groupby("query_id").size()
    assert added.empty if recipe == "bce" else added.max() <= UNJUDGED_PER_QUERY
    if recipe == "bce-top50":  # one source for every pair, so the source can't predict the label
        top = pd.read_parquet(LTR / "l1_top_encoder.parquet")
        top = top[top.l1_rank <= 50]
        assert key.isin(pd.MultiIndex.from_frame(top[["query_id", "product_id"]])).all()
