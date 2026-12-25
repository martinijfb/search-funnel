"""Prepare ESCI (US English, Task 1 query set) and load the processed tables.

Prepare once:  uv run python -m searchfunnel.data.esci
Outputs in data/processed/:
  queries.parquet     query_id, query, split (train/val/test), source
  judgements.parquet  query_id, product_id, esci_label, split
  products.parquet    the US catalog: product_id, title, description, bullets, brand, color
  qrels/{split}.qrels TREC qrels with the default gains
  stats.json          counts, checked when the split changes
"""

import hashlib
import json
import re

import pandas as pd

from searchfunnel.eval.trec import Qrels, qrels_from_rows, write_qrels
from searchfunnel.paths import PROCESSED, RAW

# Default gains for NDCG / LambdaMART. The ESCI paper uses PAPER_GAINS instead.
GAINS = {"E": 3, "S": 2, "C": 1, "I": 0}
PAPER_GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}

VAL_FRACTION = 0.1
SEED = 42
SPLITS = ("train", "val", "test")

# Train queries are divided again: the encoders (bi- and cross-encoder) fine-tune on one part
# and the LTR models train on the other. An encoder scores the queries it was fine-tuned on
# too well (see reports/phase3_leakage.md), so LTR must learn from queries it never saw.
ENCODER_PERCENT = 60
TRAIN_PARTS = ("encoder", "ltr")

PRODUCT_COLUMNS = {
    "product_id": "product_id",
    "product_title": "title",
    "product_description": "description",
    "product_bullet_point": "bullets",
    "product_brand": "brand",
    "product_color": "color",
}


def normalize_query(q: str) -> str:
    """Lowercase, trim and collapse whitespace. Used to catch near-duplicate queries."""
    return re.sub(r"\s+", " ", q.lower()).strip()


def add_val_split(queries: pd.DataFrame) -> pd.DataFrame:
    """Carve a validation split out of train, grouping by normalized query text.

    Grouping by text (not only query_id) means "iphone case" and "iPhone case " can't
    land on opposite sides of the train/val boundary.
    """
    from sklearn.model_selection import GroupShuffleSplit

    train = queries[queries.split == "train"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=VAL_FRACTION, random_state=SEED)
    _, val_idx = next(splitter.split(train, groups=train["query"].map(normalize_query)))
    queries = queries.copy()
    queries.loc[train.index[val_idx], "split"] = "val"
    return queries


def check_splits(queries: pd.DataFrame) -> dict:
    """Assert no query leaks across our splits. Returns leakage stats for the write-up."""
    ids = {s: set(queries.query_id[queries.split == s]) for s in SPLITS}
    texts = {s: set(queries["query"][queries.split == s].map(normalize_query)) for s in SPLITS}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1 :]:
            assert not ids[a] & ids[b], f"query_id overlap between {a} and {b}"
    # We control train/val, so near-duplicates there are a bug.
    assert not texts["train"] & texts["val"], "normalized query overlap between train and val"
    # The official test split is fixed; report (don't fix) near-duplicates against it.
    return {
        "normalized_query_overlap_train_test": len(texts["train"] & texts["test"]),
        "normalized_query_overlap_val_test": len(texts["val"] & texts["test"]),
    }


def prepare() -> dict:
    PROCESSED.mkdir(parents=True, exist_ok=True)

    ex = pd.read_parquet(RAW / "shopping_queries_dataset_examples.parquet")
    ex = ex[(ex.product_locale == "us") & (ex.small_version == 1)]
    ex = ex.assign(query_id=ex.query_id.astype(str))

    sources = pd.read_csv(RAW / "shopping_queries_dataset_sources.csv")
    sources = sources.assign(query_id=sources.query_id.astype(str))

    queries = ex[["query_id", "query", "split"]].drop_duplicates("query_id")
    assert queries.query_id.is_unique
    queries = add_val_split(queries.reset_index(drop=True))
    queries = queries.merge(sources, on="query_id", how="left")
    leakage = check_splits(queries)
    queries.to_parquet(PROCESSED / "queries.parquet", index=False)

    judgements = ex[["query_id", "product_id", "esci_label"]].merge(
        queries[["query_id", "split"]], on="query_id"
    )
    assert not judgements.duplicated(["query_id", "product_id"]).any()
    judgements.to_parquet(PROCESSED / "judgements.parquet", index=False)

    products = pd.read_parquet(
        RAW / "shopping_queries_dataset_products.parquet",
        columns=list(PRODUCT_COLUMNS),
        filters=[("product_locale", "=", "us")],
    ).rename(columns=PRODUCT_COLUMNS)
    assert products.product_id.is_unique
    assert judgements.product_id.isin(products.product_id).all(), "judged product not in catalog"
    products.to_parquet(PROCESSED / "products.parquet", index=False)

    for split in SPLITS:
        write_qrels(
            load_qrels(split, judgements=judgements), PROCESSED / "qrels" / f"{split}.qrels"
        )

    stats = {
        "catalog_products": len(products),
        "judgements": len(judgements),
        "queries": queries.split.value_counts().reindex(SPLITS).to_dict(),
        "label_share": judgements.esci_label.value_counts(normalize=True).round(4).to_dict(),
        "products_judged_in_train_and_test": len(
            set(judgements.product_id[judgements.split == "train"])
            & set(judgements.product_id[judgements.split == "test"])
        ),
        **leakage,
    }
    (PROCESSED / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def load_queries(split: str | None = None) -> pd.DataFrame:
    q = pd.read_parquet(PROCESSED / "queries.parquet")
    return q if split is None else q[q.split == split].reset_index(drop=True)


def train_part(query: str) -> str:
    """ "encoder" or "ltr". Hashes the normalized text, so row order and seeds don't matter."""
    h = int(hashlib.sha1(normalize_query(query).encode()).hexdigest()[:8], 16)
    return "encoder" if h % 100 < ENCODER_PERCENT else "ltr"


def load_train_part(part: str) -> pd.DataFrame:
    assert part in TRAIN_PARTS
    q = load_queries("train")
    return q[q["query"].map(train_part) == part].reset_index(drop=True)


def load_judgements(split: str | None = None) -> pd.DataFrame:
    j = pd.read_parquet(PROCESSED / "judgements.parquet")
    return j if split is None else j[j.split == split].reset_index(drop=True)


def load_products(columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "products.parquet", columns=columns)


def load_qrels(
    split: str, gains: dict[str, float] = GAINS, judgements: pd.DataFrame | None = None
) -> Qrels:
    j = load_judgements(split) if judgements is None else judgements[judgements.split == split]
    return qrels_from_rows(zip(j.query_id, j.product_id, j.esci_label.map(gains), strict=True))


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2))
