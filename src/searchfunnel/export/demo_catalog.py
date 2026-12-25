"""The smaller catalog behind `make demo`: every product judged for a test query, plus random
ones up to 200,000. Results on it differ from the full catalog, which is what the tables use.

Two steps, so that only text, embeddings and models have to be downloaded:
  uv run python -m searchfunnel.export.demo_catalog select   # from the full catalog
  uv run --no-default-groups python -m searchfunnel.export.demo_catalog index   # BM25 + HNSW
scripts/publish_artifacts.py uploads what `select` wrote; scripts/fetch_artifacts.py gets it back.
Writes artifacts/demo/: products.parquet, dense/emb.f16.npy, models/, then bm25/ and
dense/hnsw.faiss.
"""

import shutil
import sys
import time

import numpy as np
import pandas as pd

from searchfunnel.retrieval.bm25 import FIELDS, BM25Index
from searchfunnel.retrieval.dense import build_hnsw
from searchfunnel.serve.catalog import DEMO, DEMO_DIR, FULL

SIZE, SEED = 200_000, 0
MODEL_FILES = ("encoder.onnx", "encoder.tokenizer.json", "cross_encoder.onnx")
MODEL_FILES += ("cross_encoder.tokenizer.json", "l1.onnx", "l2.onnx")
DOWNLOADS = ("products.parquet", "dense/emb.f16.npy", *(f"models/{n}" for n in MODEL_FILES))


def pick_rows(judged: np.ndarray, size: int, seed: int) -> np.ndarray:
    """Row numbers: every judged product, then random others, in catalog order."""
    others = np.random.default_rng(seed).permutation(np.flatnonzero(~judged))
    keep = np.concatenate([np.flatnonzero(judged), others[: max(0, size - judged.sum())]])
    return np.sort(keep)


def cmd_select() -> None:
    from searchfunnel.data.esci import load_judgements

    products = pd.read_parquet(FULL.products)
    judged = products.product_id.isin(set(load_judgements("test").product_id)).to_numpy()
    rows = pick_rows(judged, SIZE, SEED)
    for folder in (DEMO.dense, DEMO.models):
        folder.mkdir(parents=True, exist_ok=True)
    products.iloc[rows].to_parquet(DEMO.products, compression="zstd", index=False)
    emb = np.load(FULL.dense / "emb.f16.npy", mmap_mode="r")
    np.save(DEMO.dense / "emb.f16.npy", np.asarray(emb[rows]))
    for name in MODEL_FILES:
        shutil.copy(FULL.models / name, DEMO.models / name)
    size = sum((DEMO_DIR / f).stat().st_size for f in DOWNLOADS) / 1e6
    print(f"{len(rows):,} products ({judged.sum():,} judged for test queries), {size:.0f} MB")


def cmd_index() -> None:
    import faiss

    target = DEMO.dense / "hnsw.faiss"  # written last, so it says whether both are done
    sources = [DEMO.products, DEMO.dense / "emb.f16.npy"]
    if target.exists() and target.stat().st_mtime > max(s.stat().st_mtime for s in sources):
        print("indexes are up to date")
        return
    t0 = time.time()
    products = pd.read_parquet(DEMO.products)
    texts = {
        f: products[f].astype(object).where(products[f].notna(), None).tolist() for f in FIELDS
    }
    BM25Index.build(products.product_id.tolist(), texts).save(DEMO.bm25)
    emb = np.load(DEMO.dense / "emb.f16.npy").astype(np.float32)
    part = target.with_suffix(".part")
    faiss.write_index(build_hnsw(emb), str(part))
    part.replace(target)
    print(f"indexed {len(products):,} products in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    {"select": cmd_select, "index": cmd_index}[sys.argv[1]]()
