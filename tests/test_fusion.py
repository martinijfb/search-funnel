import pytest

from searchfunnel.retrieval.fusion import rrf, union

BM25 = {"q": {"a": 12.0, "b": 9.0, "c": 3.0}}  # ranks a=1 b=2 c=3
DENSE = {"q": {"c": 0.9, "d": 0.8, "a": 0.1}}  # ranks c=1 d=2 a=3


def test_rrf_known_answer():
    fused = rrf([BM25, DENSE], k=60)["q"]
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 63)
    assert fused["b"] == pytest.approx(1 / 62)
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert fused["d"] == pytest.approx(1 / 62)


def test_rrf_ignores_score_scale():
    scaled = {"q": {d: s * 1000 for d, s in BM25["q"].items()}}
    assert rrf([scaled, DENSE]) == rrf([BM25, DENSE])


def test_rrf_weights_and_depth():
    fused = rrf([BM25, DENSE], k=60, weights=[2.0, 1.0], depth=2)["q"]
    assert list(fused) == ["a", "c"]  # a: 2/61 + 1/63 beats c: 2/63 + 1/61
    assert fused["a"] == pytest.approx(2 / 61 + 1 / 63)


def test_union():
    u = union([BM25, DENSE], depth=2)["q"]
    assert set(u) == {"a", "b", "c", "d"}
