"""Cross-encoder scoring (the L2 stage: 50 -> 10). Torch process: no faiss, no LightGBM.

A cross-encoder reads the query and the product together, so every pair costs a forward
pass. That is why it only sees L1's best candidates.

Models are keys in MODELS (off the shelf) or folders in artifacts/models/ (fine-tuned).
Scores are raw logits: only their order within a query matters.

Run: uv run python -m searchfunnel.ranking.cross_encoder score <model> <split> [depth]
Writes artifacts/ce/<model>/scores_<split>.parquet: query_id, product_id, score. The pairs
are L1's top `depth` plus, on val, every judged product (the ESCI Task 1 setting).

     uv run python -m searchfunnel.ranking.cross_encoder latency <model> [<model> ...]
Times one query at a time at several depths, on the GPU and the CPU. Run it alone.
"""

import sys
import time

import numpy as np
import pandas as pd

from searchfunnel.data.esci import (
    TRAIN_PARTS,
    load_judgements,
    load_products,
    load_queries,
)
from searchfunnel.eval.report import save_metrics
from searchfunnel.paths import ARTIFACTS, LTR
from searchfunnel.retrieval.dense import device, doc_texts

CE_DIR = ARTIFACTS / "ce"
MAX_LENGTH = 192
LATENCY_DEPTHS = (10, 25, 50, 100)
N_WARMUP, N_TIMED = 5, 100
SECONDS_PER_CELL, MIN_TIMED = 5, 10  # stop a slow cell early, but never below MIN_TIMED
MODELS = {
    "ce-minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "ce-bge-base": "BAAI/bge-reranker-base",
}


def model_path(key: str) -> str:
    """Local folder of a model. Off-the-shelf ones are downloaded once, then read from disk:
    loading by hub id calls the network every time, and a stalled connection hangs forever."""
    if key not in MODELS:
        return str(ARTIFACTS / "models" / key)
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    files = ["*.json", "*.txt", "*.model", "model.safetensors"]
    try:
        return snapshot_download(MODELS[key], allow_patterns=files, local_files_only=True)
    except LocalEntryNotFoundError:
        return snapshot_download(MODELS[key], allow_patterns=files)


def load_model(key: str, half: bool = True, on: str | None = None):
    import torch
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(
        model_path(key),
        max_length=MAX_LENGTH,
        device=on or device(),
        activation_fn=torch.nn.Identity(),
    )
    if half and model.device.type == "mps":
        model.half()
    model.eval()
    return model


def score_pairs(model, queries: list[str], docs: list[str], batch_size: int = 128) -> np.ndarray:
    pairs = list(zip(queries, docs, strict=True))
    scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
    return np.asarray(scores, dtype=np.float32).reshape(-1)


def pairs_for(split: str, depth: int) -> pd.DataFrame:
    top = pd.read_parquet(LTR / f"l1_top_{split}.parquet")
    pairs = top.loc[top.l1_rank <= depth, ["query_id", "product_id"]]
    if split not in TRAIN_PARTS:
        judged = load_judgements(split)[["query_id", "product_id"]]
        pairs = pd.concat([pairs, judged]).drop_duplicates()
    return pairs.reset_index(drop=True)


def product_texts(product_ids: pd.Series) -> pd.Series:
    """{product_id: text}, the same text the bi-encoder embeds."""
    p = load_products(["product_id", "title", "brand", "color", "bullets"])
    p = p[p.product_id.isin(set(product_ids))]
    return pd.Series(doc_texts(p), index=p.product_id.to_numpy())


def query_texts() -> pd.Series:
    return load_queries().set_index("query_id")["query"]


def cmd_score(key: str, split: str, depth: str = "100") -> None:
    pairs = pairs_for(split, int(depth))
    texts, queries = product_texts(pairs.product_id), query_texts()
    model = load_model(key)
    t0 = time.time()
    pairs["score"] = score_pairs(
        model, queries[pairs.query_id].tolist(), texts[pairs.product_id].tolist()
    )
    assert pairs.score.notna().all()
    out = CE_DIR / key / f"scores_{split}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(out, index=False)
    s = time.time() - t0
    print(f"{key} {split}: {len(pairs):,} pairs in {s:.0f}s ({len(pairs) / s:,.0f}/s) -> {out}")


def cmd_latency(*models: str) -> None:
    """Per-query ms (tokenize + forward) for L1's top K, one query at a time."""
    top = pd.read_parquet(LTR / "l1_top_val.parquet")
    picks = np.random.default_rng(0).permutation(top.query_id.unique())[: N_WARMUP + N_TIMED]
    top = top[top.query_id.isin(picks)]
    texts, queries = product_texts(top.product_id), query_texts()
    lists = {q: texts[g.product_id].tolist() for q, g in top.groupby("query_id")}
    rows = []
    for key in models:
        for on in dict.fromkeys((device(), "cpu")):
            model = load_model(key, on=on)
            for k in LATENCY_DEPTHS:
                ms, start = [], time.perf_counter()
                for i, q in enumerate(picks):
                    t0 = time.perf_counter()
                    score_pairs(model, [queries[q]] * k, lists[q][:k], batch_size=k)
                    if i >= N_WARMUP:
                        ms.append((time.perf_counter() - t0) * 1000)
                    if time.perf_counter() - start > SECONDS_PER_CELL and len(ms) >= MIN_TIMED:
                        break
                p50, p95 = np.percentile(ms, [50, 95])
                rows.append({"model": key, "device": on, "k": k, "p50": p50, "p95": p95})
                rows[-1]["n"] = len(ms)
                print({k: round(v, 1) if isinstance(v, float) else v for k, v in rows[-1].items()})
    save_metrics("l2_latency_val", "val", {"stage": "l2", "models": models}, {"rows": rows})


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    {"score": cmd_score, "latency": cmd_latency}[cmd](*rest)
