"""Compare the bi-encoders with OpenAI's text-embedding-3-small as retrievers.

Every model embeds the same product text (`doc_text`) and is searched exactly, so the numbers
differ only by the embeddings, not by an approximate index. Hybrids with BM25F get their RRF
settings from val, per model; test only reads them.

`encode` and `queries` call the OpenAI API and need OPENAI_API_KEY in the environment. The whole
catalog is ~95M tokens (about $2). Finished parts are kept, so a stopped run resumes.

  uv run python -m searchfunnel.retrieval.openai_compare encode
  uv run python -m searchfunnel.retrieval.openai_compare queries val|test
  uv run python -m searchfunnel.retrieval.openai_compare eval val|test   # val first
  uv run python -m searchfunnel.retrieval.openai_compare report
"""

import base64
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pandas as pd

from searchfunnel.data.esci import load_products, load_qrels, load_queries
from searchfunnel.eval.metrics import per_query
from searchfunnel.eval.report import save_metrics
from searchfunnel.eval.significance import paired_bootstrap
from searchfunnel.eval.trec import read_run
from searchfunnel.paths import METRICS, REPORTS, RUNS
from searchfunnel.retrieval.dense import DENSE_DIR, DEPTH, doc_texts, query_path

KEY, MODEL = "openai-3-small", "text-embedding-3-small"
USD_PER_M_TOKENS = 0.02
OURS = "bge-small-ft60"
SYSTEMS = (KEY, "bge-small", OURS)
URL = "https://api.openai.com/v1/embeddings"
# Two workers already reach a limit of 1M tokens a minute; more only compete for it
BATCH, CHUNK, WORKERS, RETRIES = 1000, 50_000, 2, 40
SEARCH_THREADS = 8
TESTED = ("recall@500", "ndcg@10", "ndcg@10_judged")


def embed(client: httpx.Client, texts: list[str]) -> tuple[np.ndarray, int]:
    """Unit vectors in the order of `texts`, and the tokens billed. Waits when rate limited."""
    for attempt in range(RETRIES):
        try:
            body = {"model": MODEL, "input": texts, "encoding_format": "base64"}
            r = client.post(URL, json=body)
        except httpx.TransportError as e:
            why = repr(e)
            time.sleep(min(2**attempt, 30))
            continue
        if r.status_code == 429 and "insufficient_quota" in r.text:
            raise RuntimeError("the OpenAI account has no credit left")
        if r.status_code == 429 or r.status_code >= 500:
            why = f"{r.status_code}: {r.text[:300]}"
            asked = float(r.headers.get("retry-after") or 0)
            time.sleep(max(asked, min(2**attempt, 30)))
            continue
        if r.status_code != 200:
            raise RuntimeError(f"OpenAI answered {r.status_code}: {r.text[:300]}")
        data = r.json()
        rows = sorted(data["data"], key=lambda d: d["index"])
        assert len(rows) == len(texts)
        emb = np.stack([np.frombuffer(base64.b64decode(d["embedding"]), "<f4") for d in rows])
        return emb / np.linalg.norm(emb, axis=1, keepdims=True), data["usage"]["total_tokens"]
    raise RuntimeError(f"no answer from OpenAI after {RETRIES} tries, last: {why}")


def api_client() -> httpx.Client:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        sys.exit("set OPENAI_API_KEY first")
    return httpx.Client(headers={"Authorization": f"Bearer {key}"}, timeout=120)


def cmd_encode() -> None:
    texts = doc_texts(load_products(["product_id", "title", "brand", "color", "bullets"]))
    out = DENSE_DIR / KEY
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with api_client() as client, ThreadPoolExecutor(WORKERS) as pool:
        for start in range(0, len(texts), CHUNK):
            part, usage = parts / f"{start:08d}.npy", parts / f"{start:08d}.tokens"
            if not usage.exists():  # written last, so a part without it is unfinished
                rows = texts[start : start + CHUNK]
                batches = [rows[i : i + BATCH] for i in range(0, len(rows), BATCH)]
                done = list(pool.map(lambda b: embed(client, b), batches))
                np.save(part, np.concatenate([e for e, _ in done]).astype(np.float16))
                usage.write_text(str(sum(n for _, n in done)))
            print(f"  {min(start + CHUNK, len(texts)):,}/{len(texts):,} ({time.time() - t0:.0f}s)")
    tokens = sum(int(p.read_text()) for p in parts.glob("*.tokens"))
    emb = np.concatenate([np.load(p) for p in sorted(parts.glob("*.npy"))])
    assert len(emb) == len(texts)
    np.save(out / "emb.f16.npy", emb)
    usd = tokens / 1e6 * USD_PER_M_TOKENS
    (out / "usage.json").write_text(json.dumps({"tokens": tokens, "usd": usd}))
    for p in parts.iterdir():
        p.unlink()
    parts.rmdir()
    print(f"{emb.shape}, {tokens / 1e6:.1f}M tokens, ${usd:.2f}")


def cmd_queries(split: str, n_latency: int = 100) -> None:
    texts = load_queries(split)["query"].tolist()
    path = query_path(KEY, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    with api_client() as client:
        embs = [embed(client, texts[i : i + BATCH])[0] for i in range(0, len(texts), BATCH)]
        np.save(path, np.concatenate(embs))
        ms = []
        for q in texts[:n_latency]:
            t0 = time.perf_counter()
            embed(client, [q])
            ms.append((time.perf_counter() - t0) * 1000)
    stats = {f"encode_p{p}": float(np.percentile(ms, p)) for p in (50, 95)}
    path.with_name(f"queries_{split}.latency.json").write_text(json.dumps(stats))
    print(f"{split}: {len(texts):,} queries, one at a time {stats}")


def exact_search(emb, q_emb: np.ndarray, k: int = DEPTH, chunk: int = 25_000):
    """(scores, rows) of the k best by inner product, reading `emb` (a memmap) in chunks."""
    q = np.asarray(q_emb, dtype=np.float32)
    best_s = np.empty((len(q), 0), np.float32)
    best_r = np.empty((len(q), 0), np.int64)
    with ThreadPoolExecutor(SEARCH_THREADS) as pool:
        for start in range(0, len(emb), chunk):
            s = q @ np.asarray(emb[start : start + chunk], dtype=np.float32).T
            r = np.arange(start, start + s.shape[1])
            if s.shape[1] > k:
                blocks = np.array_split(s, SEARCH_THREADS)
                top = np.concatenate(
                    list(pool.map(lambda b: np.argpartition(-b, k - 1)[:, :k], blocks))
                )
                s, r = np.take_along_axis(s, top, 1), r[top]
            s = np.hstack([best_s, s])
            r = np.hstack([best_r, np.broadcast_to(r, (len(q), s.shape[1] - best_s.shape[1]))])
            top = np.argsort(-s, axis=1, kind="stable")[:, :k]
            best_s, best_r = np.take_along_axis(s, top, 1), np.take_along_axis(r, top, 1)
    return best_s, best_r


def scores(qrels, run, depth: int = 500) -> pd.DataFrame:
    """Per-query metrics of the top 500, the funnel's candidate depth (as in `eval/final.py`)."""
    run = {q: dict(sorted(docs.items(), key=lambda d: -d[1])[:depth]) for q, docs in run.items()}
    df = per_query(qrels, run, ["recall@100", "recall@500", "ndcg@10", "unjudged@10"])
    df["ndcg@10_judged"] = per_query(qrels, run, ["ndcg@10"], judged_only=True)["ndcg@10"]
    return df


def tune_rrf(qrels, bm25, run) -> dict:
    from searchfunnel.retrieval.eval_dense import RRF_K_GRID, RRF_W_GRID
    from searchfunnel.retrieval.fusion import rrf

    def recall(kw):
        fused = rrf([bm25, run], k=kw[0], weights=[1.0, kw[1]], depth=500)
        return per_query(qrels, fused, ["recall@500"])["recall@500"].mean()

    k, w = max(((k, w) for k in RRF_K_GRID for w in RRF_W_GRID), key=recall)
    return {"rrf_k": k, "dense_weight": w}


def cmd_eval(split: str) -> None:
    from searchfunnel.retrieval.fusion import rrf

    qids, qrels = load_queries(split).query_id.tolist(), load_qrels(split)
    doc_ids = load_products(["product_id"]).product_id.to_numpy()
    bm25 = read_run(RUNS / f"bm25__bm25f_tuned__{split}.trec")
    table, configs = {"bm25": scores(qrels, bm25)}, {}
    for key in SYSTEMS:
        emb = np.load(DENSE_DIR / key / "emb.f16.npy", mmap_mode="r")
        s, r = exact_search(emb, np.load(query_path(key, split)))
        run = {
            q: dict(zip(doc_ids[rows], map(float, sc), strict=True))
            for q, rows, sc in zip(qids, r, s, strict=True)
        }
        if split == "val":
            configs[key] = tune_rrf(qrels, bm25, run)
        else:
            tuned = json.loads((METRICS / "openai_comparison_val.json").read_text())
            configs[key] = tuned["config"]["hybrid"][key]
        c = configs[key]
        hybrid = rrf([bm25, run], k=c["rrf_k"], weights=[1.0, c["dense_weight"]], depth=DEPTH)
        table[key], table[f"hybrid_{key}"] = scores(qrels, run), scores(qrels, hybrid)
        print(key, table[key].mean().round(4).to_dict(), "hybrid", c, flush=True)

    def test(a: str, b: str, metric: str) -> dict:
        t = paired_bootstrap(table[a][metric], table[b][metric])
        return {"a": a, "b": b, "metric": metric, **vars(t)}

    pairs = [(KEY, OURS), (KEY, "bge-small"), (f"hybrid_{KEY}", f"hybrid_{OURS}")]
    usage, latency = (
        json.loads((DENSE_DIR / KEY / name).read_text())
        for name in ("usage.json", f"queries_{split}.latency.json")
    )
    results = {
        "systems": {name: df.mean().to_dict() for name, df in table.items()},
        "tests": [test(a, b, m) for a, b in pairs for m in TESTED],
        "openai": {**usage, **latency},
    }
    config = {"model": MODEL, "search": "exact", "relevant": "E or S", "gains": "3/2/1/0"}
    save_metrics(f"openai_comparison_{split}", split, {**config, "hybrid": configs}, results)


NAMES = {
    "bm25": "BM25F",
    KEY: f"OpenAI {MODEL} (1536d)",
    "bge-small": "bge-small, off the shelf (384d)",
    OURS: "**bge-small, fine-tuned (384d)**",
    f"hybrid_{KEY}": "BM25F + OpenAI",
    "hybrid_bge-small": "BM25F + bge-small",
    f"hybrid_{OURS}": "**BM25F + fine-tuned bge-small**",
}


def cmd_report() -> None:
    lines = [
        "# OpenAI embeddings against the fine-tuned bi-encoder",
        "",
        "Same product text for every model and exact search over all 1,215,854 products. "
        "Relevant = Exact or Substitute, gains 3/2/1/0. RRF settings are tuned on val, per model. "
        "The text is title, brand, color and the first 40 bullet words, which suits the small "
        "model; OpenAI's could read more. It was not trained on this data, the fine-tuned one was. "
        "Built by `retrieval/openai_compare.py`.",
    ]
    for split in ("test", "val"):
        res = json.loads((METRICS / f"openai_comparison_{split}.json").read_text())["results"]
        t = pd.DataFrame(res["systems"]).T.loc[list(NAMES)].rename(index=NAMES)
        lines += ["", f"## {split}", "", t.to_markdown(floatfmt=".3f"), "", "Paired bootstrap:", ""]
        for x in res["tests"]:
            a, b = (NAMES[x[s]].strip("*") for s in "ab")
            lines.append(
                f"- {x['metric']}: {b} minus {a} = {x['delta']:+.4f} "
                f"[{x['ci_low']:+.4f}, {x['ci_high']:+.4f}], p={x['p_value']:.4f}"
            )
    use = res["openai"]
    lines += [
        "",
        f"Embedding the catalog took {use['tokens'] / 1e6:.0f}M tokens (${use['usd']:.2f}). One "
        f"query over the API: {use['encode_p50']:.0f} ms p50, {use['encode_p95']:.0f} ms p95, "
        "network included.",
        "",
    ]
    (REPORTS / "openai_comparison.md").write_text("\n".join(lines))


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    commands = {"encode": cmd_encode, "queries": cmd_queries, "eval": cmd_eval}
    {**commands, "report": cmd_report}[cmd](*rest)
