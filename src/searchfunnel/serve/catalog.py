"""Where the files of the two catalogs are: the full one and the demo's. Imports no faiss."""

import json
from dataclasses import dataclass
from pathlib import Path

from searchfunnel.paths import ARTIFACTS, CONFIGS, PROCESSED
from searchfunnel.paths import DEMO as DEMO_DIR
from searchfunnel.retrieval.bm25 import INDEX_DIR
from searchfunnel.retrieval.dense import DENSE_DIR


@dataclass(frozen=True)
class Catalog:
    """All rows are in the order of `products`."""

    products: Path
    bm25: Path
    dense: Path  # emb.f16.npy and hnsw.faiss
    models: Path


FULL = Catalog(
    PROCESSED / "products.parquet",
    INDEX_DIR,
    DENSE_DIR / json.loads((CONFIGS / "hybrid.json").read_text())["model"],
    ARTIFACTS / "serve" / "models",
)
DEMO = Catalog(
    DEMO_DIR / "products.parquet", DEMO_DIR / "bm25", DEMO_DIR / "dense", DEMO_DIR / "models"
)
