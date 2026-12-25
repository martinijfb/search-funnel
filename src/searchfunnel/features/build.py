"""Feature tables for LTR: extract features for every candidate and attach the label.

`gain` is the ESCI gain (E/S/C/I = 3/2/1/0) or NaN when the product is unjudged for the
query. What to do with unjudged candidates is a training decision (ranking/train_ltr.py),
so the table keeps them visible instead of silently writing 0.

Run: uv run python -m searchfunnel.features.build val ltr
Writes artifacts/ltr/features_<split>.parquet, sorted by query then retrieval rank.
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from searchfunnel.data.esci import (
    GAINS,
    TRAIN_PARTS,
    load_judgements,
    load_products,
    load_queries,
)
from searchfunnel.features.extract import FEATURES, FeatureExtractor, load_extractor
from searchfunnel.paths import CONFIGS, LTR
from searchfunnel.retrieval.dense import query_path

WORKERS = 4  # each holds its own index and product table (~1.5 GB)
CHUNK = 50  # queries per task

_extractor: FeatureExtractor


def _init(model: str) -> None:
    global _extractor
    _extractor = load_extractor(model)


def _extract_chunk(chunk: list[tuple]) -> tuple[np.ndarray, list[float]]:
    out, ms = [], []
    for args in chunk:
        t0 = time.perf_counter()
        out.append(_extractor.extract(*args))
        ms.append((time.perf_counter() - t0) * 1000)
    return np.concatenate(out), ms


def build(split: str, pool: ProcessPoolExecutor, model: str) -> None:
    source = "train" if split in TRAIN_PARTS else split
    queries = load_queries(source)
    q_emb = np.load(query_path(model, source))
    assert len(q_emb) == len(queries)
    text = dict(zip(queries.query_id, queries["query"], strict=True))
    emb_row = dict(zip(queries.query_id, range(len(queries)), strict=True))

    cands = pd.read_parquet(LTR / f"candidates_{split}.parquet")
    cands = cands.sort_values(["query_id", "rank"], ignore_index=True)
    jobs = [
        (
            text[qid],
            q_emb[emb_row[qid]],
            g.row.to_numpy(),
            g.bm25_rank.to_numpy(),
            g.dense_rank.to_numpy(),
        )
        for qid, g in cands.groupby("query_id", sort=False)
    ]
    chunks = [jobs[i : i + CHUNK] for i in range(0, len(jobs), CHUNK)]
    parts, ms = zip(*pool.map(_extract_chunk, chunks), strict=True)
    X = pd.DataFrame(np.concatenate(parts), columns=FEATURES)
    # The two ranks are features as well as candidate metadata; keep one copy.
    table = pd.concat([cands[["query_id", "row", "rank"]], X], axis=1)

    ids = load_products(["product_id"]).product_id
    judged = load_judgements(source)
    table["product_id"] = ids.to_numpy()[table.row]
    table = table.merge(
        judged.assign(gain=judged.esci_label.map(GAINS).astype("float32"))[
            ["query_id", "product_id", "gain"]
        ],
        on=["query_id", "product_id"],
        how="left",
        validate="one_to_one",
    )
    table.to_parquet(LTR / f"features_{split}.parquet", index=False)
    lat = np.concatenate([np.asarray(m) for m in ms])
    print(
        f"{split}: {len(table):,} rows, {len(jobs):,} queries, "
        f"judged {table.gain.notna().mean():.3f}, extract per query "
        f"p50 {np.percentile(lat, 50):.1f} ms p95 {np.percentile(lat, 95):.1f} ms",
        flush=True,
    )


def main(splits: list[str]) -> None:
    model = json.loads((CONFIGS / "hybrid.json").read_text())["model"]
    with ProcessPoolExecutor(WORKERS, initializer=_init, initargs=(model,)) as pool:
        for split in splits:
            build(split, pool, model)


if __name__ == "__main__":
    main(sys.argv[1:] or ["val", "ltr"])
