import base64
import json

import httpx
import numpy as np
import pytest

from searchfunnel.retrieval import openai_compare as oc


def client(answers):
    """A client whose requests are answered by `answers`, in order."""
    left = iter(answers)
    return httpx.Client(transport=httpx.MockTransport(lambda req: next(left)(req)))


def vectors(req):
    texts = json.loads(req.content)["input"]
    rows = [
        {
            "index": i,
            "embedding": base64.b64encode(np.array([len(t), 1], "<f4").tobytes()).decode(),
        }
        for i, t in enumerate(texts)
    ]
    return httpx.Response(200, json={"data": rows[::-1], "usage": {"total_tokens": 7}})


def test_embed_keeps_the_input_order_and_normalizes():
    emb, tokens = oc.embed(client([vectors]), ["a", "bbb"])
    want = np.array([[1, 1], [3, 1]]) / np.sqrt([[2], [10]])
    np.testing.assert_allclose(emb, want, rtol=1e-6)
    assert tokens == 7


def test_embed_waits_when_rate_limited(monkeypatch):
    waits = []
    monkeypatch.setattr(oc.time, "sleep", waits.append)
    limited = lambda req: httpx.Response(429, headers={"retry-after": "3"}, text="slow down")  # noqa: E731
    emb, _ = oc.embed(client([limited, limited, vectors]), ["a"])
    assert waits == [3.0, 3.0] and emb.shape == (1, 2)


@pytest.mark.parametrize(
    ("status", "text", "message"),
    [(429, "insufficient_quota", "no credit"), (401, "bad key", "401")],
)
def test_embed_stops_on_errors_that_waiting_cannot_fix(status, text, message):
    with pytest.raises(RuntimeError, match=message):
        oc.embed(client([lambda req: httpx.Response(status, text=text)]), ["a"])


def test_exact_search_matches_brute_force_across_chunks():
    rng = np.random.default_rng(0)
    docs, q = rng.normal(size=(250, 8)).astype(np.float32), rng.normal(size=(5, 8))
    s, r = oc.exact_search(docs, q, k=20, chunk=64)
    want = np.argsort(-(q @ docs.T), axis=1)[:, :20]
    np.testing.assert_array_equal(r, want)
    np.testing.assert_allclose(s, np.take_along_axis(q @ docs.T, want, 1), rtol=1e-4)
