"""Dense (embedding) retrieval: encode the catalog with a bi-encoder, search with FAISS.

Embeddings are L2-normalized, so inner product = cosine similarity.
Per model, artifacts/dense/<key>/ holds emb.f16.npy (catalog embeddings, same row
order as data/processed/products.parquet) and hnsw.faiss.

**A process must never load both torch and faiss.** Each bundles its own libomp on macOS
and together they segfault (a thread race: it crashed some runs and not others). So the
steps are separate commands, and each imports only what it needs:

  uv run python -m searchfunnel.retrieval.dense encode  <key> [model_path]   # torch
  uv run python -m searchfunnel.retrieval.dense queries <key> <split> [path]  # torch
  uv run python -m searchfunnel.retrieval.dense index   <key>                # faiss
"""

import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from searchfunnel.paths import ARTIFACTS

# torch and faiss are imported inside the functions that need them (see module docstring).

DENSE_DIR = ARTIFACTS / "dense"
BULLET_WORDS = 40
DEPTH = 1000  # products each retriever returns
EF_SEARCH = 1000  # >= DEPTH; at 256, only 72% of the top 1000 matched exact search


@dataclass(frozen=True)
class ModelSpec:
    hf_id: str
    query_prefix: str = ""
    doc_prefix: str = ""
    max_seq_length: int = 128


MODELS = {
    "minilm": ModelSpec("sentence-transformers/all-MiniLM-L6-v2"),
    "bge-small": ModelSpec(
        "BAAI/bge-small-en-v1.5",
        query_prefix="Represent this sentence for searching relevant passages: ",
    ),
}


def device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def doc_text(title, brand, color, bullets, with_bullets: bool = True) -> str:
    """The text a product is embedded as. Shared by indexing, training and serving."""
    parts = [title]
    if isinstance(brand, str) and brand:
        parts.append(f"Brand: {brand}")
    if isinstance(color, str) and color:
        parts.append(f"Color: {color}")
    if with_bullets and isinstance(bullets, str) and bullets:
        parts.append(" ".join(bullets.split()[:BULLET_WORDS]))
    return ". ".join(parts)


def doc_texts(products: pd.DataFrame, with_bullets: bool = True) -> list[str]:
    return [
        doc_text(r.title, r.brand, r.color, r.bullets, with_bullets)
        for r in products.itertuples(index=False)
    ]


def load_model(key_or_path: str, attn_implementation: str | None = None):
    """attn_implementation="eager" for training: MPS's fused attention rejects dropout."""
    from sentence_transformers import SentenceTransformer

    spec = MODELS.get(key_or_path)
    kwargs = {"attn_implementation": attn_implementation} if attn_implementation else {}
    model = SentenceTransformer(
        spec.hf_id if spec else key_or_path, device=device(), model_kwargs=kwargs
    )
    model.max_seq_length = spec.max_seq_length if spec else 128
    return model


def spec_for(key: str) -> ModelSpec:
    """Fine-tuned models reuse their base model's prefixes (e.g. 'bge-small-ft60')."""
    return MODELS.get(key) or MODELS[re.sub(r"-ft\d*$", "", key)]


def encode(model, texts: list[str], prefix: str = "", batch_size: int = 256) -> np.ndarray:
    return model.encode(
        [prefix + t for t in texts],
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)


def encode_catalog(model, texts: list[str], out: Path, prefix: str = "", chunk: int = 50_000):
    """Encode in chunks saved to disk, so an interrupted run resumes where it stopped."""
    parts_dir = out / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for start in range(0, len(texts), chunk):
        part = parts_dir / f"{start:08d}.npy"
        if not part.exists():
            emb = encode(model, texts[start : start + chunk], prefix, batch_size=128)
            np.save(part, emb.astype(np.float16))
        done = min(start + chunk, len(texts))
        print(f"  {done:,}/{len(texts):,} ({time.time() - t0:.0f}s)", flush=True)
    emb = np.concatenate([np.load(p) for p in sorted(parts_dir.glob("*.npy"))])
    assert len(emb) == len(texts)
    np.save(out / "emb.f16.npy", emb)
    for p in parts_dir.glob("*.npy"):
        p.unlink()
    parts_dir.rmdir()
    return emb


def build_hnsw(emb: np.ndarray, m: int = 32, ef_construction: int = 200):
    import faiss

    index = faiss.IndexHNSWFlat(emb.shape[1], m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.add(np.ascontiguousarray(emb, dtype=np.float32))
    return index


def build_flat(emb: np.ndarray):
    import faiss

    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(np.ascontiguousarray(emb, dtype=np.float32))
    return index


def search(
    index, doc_ids: np.ndarray, qids: list[str], q_emb: np.ndarray, k: int
) -> dict[str, dict[str, float]]:
    scores, rows = index.search(np.ascontiguousarray(q_emb, dtype=np.float32), k)
    return {
        qid: {doc_ids[r]: float(s) for r, s in zip(row, score, strict=True) if r >= 0}
        for qid, row, score in zip(qids, rows, scores, strict=True)
    }


def query_path(key: str, split: str) -> Path:
    return DENSE_DIR / key / f"queries_{split}.npy"


def cmd_encode(key: str, model_path: str | None = None) -> None:
    from searchfunnel.data.esci import load_products

    products = load_products(["product_id", "title", "brand", "color", "bullets"])
    texts = doc_texts(products)
    model = load_model(model_path or key)
    if device() == "mps":
        model.half()  # ~20% faster; cosine to the float32 embeddings is > 0.99999
    print(f"encoding {len(texts):,} products with {key} on {device()}")
    encode_catalog(model, texts, DENSE_DIR / key, prefix=spec_for(key).doc_prefix)


def cmd_queries(key: str, split: str, model_path: str | None = None, n_latency: int = 200):
    """Encode a split's queries (row order = load_queries(split)) and time single queries."""
    from searchfunnel.data.esci import load_queries

    texts = load_queries(split)["query"].tolist()
    model = load_model(model_path or key)
    prefix = spec_for(key).query_prefix
    query_path(key, split).parent.mkdir(parents=True, exist_ok=True)
    np.save(query_path(key, split), encode(model, texts, prefix))
    ms = []
    for q in texts[:n_latency]:
        t0 = time.perf_counter()
        encode(model, [q], prefix, batch_size=1)
        ms.append((time.perf_counter() - t0) * 1000)
    stats = {"encode_p50": float(np.percentile(ms, 50)), "encode_p95": float(np.percentile(ms, 95))}
    (DENSE_DIR / key / f"queries_{split}.latency.json").write_text(json.dumps(stats))
    print(f"{split}: {len(texts):,} queries -> {query_path(key, split)} {stats}")


def cmd_index(key: str) -> None:
    import faiss

    out = DENSE_DIR / key
    emb = np.load(out / "emb.f16.npy").astype(np.float32)
    t0 = time.time()
    faiss.write_index(build_hnsw(emb), str(out / "hnsw.faiss"))
    print(f"HNSW built in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    {"encode": cmd_encode, "queries": cmd_queries, "index": cmd_index}[cmd](*rest)
