"""Cross-check our metrics against ranx and pytrec_eval (trec_eval) on random data."""

import warnings

import numpy as np
import pytest
import pytrec_eval

from searchfunnel.eval.metrics import evaluate

with warnings.catch_warnings():
    warnings.simplefilter("ignore", SyntaxWarning)  # ranx ships unescaped LaTeX strings
    import ranx


def random_data(n_queries=200, n_judged=30, n_retrieved=100, n_docs=300, seed=0):
    """Graded 0-3 qrels and a tie-free run with unjudged docs mixed in.

    Every query gets at least one doc with gain >= 2 so all metrics are defined for
    every query (the libraries handle "no relevant docs" differently from us).
    """
    rng = np.random.default_rng(seed)
    qrels, run = {}, {}
    for q in range(n_queries):
        qid = f"q{q}"
        judged = rng.choice(n_docs, size=n_judged, replace=False)
        gains = rng.choice([0, 1, 2, 3], size=n_judged, p=[0.4, 0.2, 0.2, 0.2])
        gains[0] = 3
        qrels[qid] = {f"d{d}": int(g) for d, g in zip(judged, gains, strict=True)}
        retrieved = rng.choice(n_docs, size=n_retrieved, replace=False)
        scores = rng.permutation(n_retrieved).astype(float)  # distinct -> no ties
        run[qid] = {f"d{d}": s for d, s in zip(retrieved, scores, strict=True)}
    return qrels, run


@pytest.fixture(scope="module")
def data():
    return random_data()


@pytest.mark.parametrize("k", [1, 5, 10, 50])
def test_against_ranx(data, k):
    qrels, run = data
    ours = evaluate(qrels, run, [f"precision@{k}", f"recall@{k}", f"mrr@{k}", f"ndcg@{k}"])
    ours_linear = evaluate(qrels, run, [f"ndcg@{k}"], gain="linear")
    theirs = ranx.evaluate(
        qrels,
        run,
        [f"precision@{k}-l2", f"recall@{k}-l2", f"mrr@{k}-l2", f"ndcg_burges@{k}", f"ndcg@{k}"],
    )
    assert ours[f"precision@{k}"]["mean"] == pytest.approx(theirs[f"precision@{k}-l2"])
    assert ours[f"recall@{k}"]["mean"] == pytest.approx(theirs[f"recall@{k}-l2"])
    assert ours[f"mrr@{k}"]["mean"] == pytest.approx(theirs[f"mrr@{k}-l2"])
    assert ours[f"ndcg@{k}"]["mean"] == pytest.approx(theirs[f"ndcg_burges@{k}"])
    assert ours_linear[f"ndcg@{k}"]["mean"] == pytest.approx(theirs[f"ndcg@{k}"])


@pytest.mark.parametrize("k", [5, 10, 30, 100])
def test_against_trec_eval(data, k):
    qrels, run = data
    binary = pytrec_eval.RelevanceEvaluator(qrels, {f"P_{k}", f"recall_{k}"}, relevance_level=2)
    graded = pytrec_eval.RelevanceEvaluator(
        qrels, {f"ndcg_cut_{k}", "recip_rank"}, relevance_level=2
    )
    per_q = binary.evaluate(run)
    per_q_graded = graded.evaluate(run)

    def mean(res, key):
        return np.mean([v[key] for v in res.values()])

    ours = evaluate(qrels, run, [f"precision@{k}", f"recall@{k}", "mrr@1000"])
    ours_linear = evaluate(qrels, run, [f"ndcg@{k}"], gain="linear")
    assert ours[f"precision@{k}"]["mean"] == pytest.approx(mean(per_q, f"P_{k}"))
    assert ours[f"recall@{k}"]["mean"] == pytest.approx(mean(per_q, f"recall_{k}"))
    # trec_eval's recip_rank has no cutoff; our run depth is 100, so mrr@1000 is uncut
    assert ours["mrr@1000"]["mean"] == pytest.approx(mean(per_q_graded, "recip_rank"))
    assert ours_linear[f"ndcg@{k}"]["mean"] == pytest.approx(mean(per_q_graded, f"ndcg_cut_{k}"))
