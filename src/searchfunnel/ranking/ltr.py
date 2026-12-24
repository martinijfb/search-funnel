"""LightGBM rankers over the candidate lists (the L1 stage: 500 -> 50).

- pointwise: regression on the gain. Ignores that documents compete within a query.
- lambdamart: LGBMRanker with lambdarank, which weights each pair by the NDCG it would change.

Unjudged candidates (most of every list) need a decision, so it is an explicit option:
- "judged": train on judged candidates only. Clean labels, but the model never sees the
  ordinary junk that fills the list, because judged products are mostly relevant.
- "zero":   train on every candidate with unjudged = gain 0. Realistic lists, noisy labels:
  some unjudged products are relevant.

Training rows come from the "ltr" part of train. Early stopping uses a hash-based 15%
hold-out of those queries, so val stays a clean comparison set.
"""

import hashlib
from typing import Literal

import lightgbm as lgb
import numpy as np
import pandas as pd

from searchfunnel.eval.trec import Run
from searchfunnel.features.extract import FEATURES
from searchfunnel.paths import LTR

Unjudged = Literal["judged", "zero"]
SEED = 42
HOLDOUT_PERCENT = 15
MAX_ROUNDS = 1500
PATIENCE = 75
PARAMS = {
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "seed": SEED,
    "deterministic": True,
    "force_row_wise": True,
    "verbosity": -1,
}
LAMBDARANK = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [10],
    "label_gain": [0, 1, 3, 7],  # 2^g - 1, the gain eval/metrics.py uses
    "lambdarank_truncation_level": 50,
}


def load_table(split: str) -> pd.DataFrame:
    return pd.read_parquet(LTR / f"features_{split}.parquet")


def in_holdout(query_ids: pd.Series) -> np.ndarray:
    unique = query_ids.unique()
    held = {
        q
        for q in unique
        if int(hashlib.sha1(q.encode()).hexdigest()[:8], 16) % 100 < HOLDOUT_PERCENT
    }
    return query_ids.isin(held).to_numpy()


def to_dataset(t: pd.DataFrame, features: list[str], unjudged: Unjudged, reference=None):
    t = t[t.gain.notna()] if unjudged == "judged" else t.fillna({"gain": 0})
    t = t.sort_values(["query_id", "rank"])
    return lgb.Dataset(
        t[features],
        label=t.gain,
        group=t.groupby("query_id", sort=False).size().to_numpy(),
        reference=reference,
        free_raw_data=False,
    )


def train(
    table: pd.DataFrame,
    objective: Literal["pointwise", "lambdamart"] = "lambdamart",
    unjudged: Unjudged = "zero",
    features: list[str] = FEATURES,
    params: dict | None = None,
    num_threads: int = 0,
) -> lgb.Booster:
    held = in_holdout(table.query_id)
    fit = to_dataset(table[~held], features, unjudged)
    stop = to_dataset(table[held], features, unjudged, reference=fit)
    task = {"objective": "regression"} if objective == "pointwise" else LAMBDARANK
    return lgb.train(
        {**PARAMS, **task, "num_threads": num_threads, **(params or {})},
        fit,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[stop],
        callbacks=[lgb.early_stopping(PATIENCE, verbose=False)],
    )


def rank(model: lgb.Booster, table: pd.DataFrame) -> Run:
    """Re-score every candidate. {query_id: {product_id: score}}"""
    scores = model.predict(table[model.feature_name()])
    return {
        q: dict(zip(g.product_id, g.score.astype(float), strict=True))
        for q, g in table[["query_id", "product_id"]].assign(score=scores).groupby("query_id")
    }
