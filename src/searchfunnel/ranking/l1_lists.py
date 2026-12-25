"""The top of L1's ranking per query: the cross-encoder's input (torch-free, LightGBM process).

- val, test, encoder: scored by the chosen L1 model, which never saw these queries.
- ltr: L1 was trained on these queries, so its own ranking of them is too good. A model
  trained on those lists would see an L1 that is better than the real one. They are
  cross-fitted instead: 5 folds, each scored by a model trained on the other four.

Run: uv run python -m searchfunnel.ranking.l1_lists val ltr encoder
Writes artifacts/ltr/l1_top_<split>.parquet: query_id, product_id, row, l1_rank, l1_score,
gain (NaN = unjudged).
"""

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd

from searchfunnel.paths import CONFIGS, LTR
from searchfunnel.ranking.ltr import load_table, train
from searchfunnel.ranking.train_ltr import SYSTEMS

DEPTH = 100
FOLDS = 5
THREADS = 2  # per fold; all folds run at once


def fold_of(query_ids: pd.Series) -> np.ndarray:
    """0..FOLDS-1 by query hash. Other digits than `in_holdout`, so the two are independent."""
    unique = query_ids.unique()
    fold = {q: int(hashlib.sha1(q.encode()).hexdigest()[8:16], 16) % FOLDS for q in unique}
    return query_ids.map(fold).to_numpy()


def _score_fold(args: tuple[str, int]) -> tuple[int, np.ndarray]:
    system, fold = args
    t = load_table("ltr")
    held = fold_of(t.query_id) == fold
    model = train(t[~held], *SYSTEMS[system], num_threads=THREADS)
    return fold, model.predict(t.loc[held, model.feature_name()], num_threads=THREADS)


def l1_scores(split: str, system: str, table: pd.DataFrame) -> np.ndarray:
    if split != "ltr":
        model = lgb.Booster(model_file=LTR / f"{system}.txt")
        return model.predict(table[model.feature_name()])
    folds, out = fold_of(table.query_id), np.full(len(table), np.nan)
    with ProcessPoolExecutor(FOLDS) as pool:
        for fold, scores in pool.map(_score_fold, [(system, f) for f in range(FOLDS)]):
            out[folds == fold] = scores
    assert not np.isnan(out).any()
    return out


def top_lists(table: pd.DataFrame, scores: np.ndarray, depth: int = DEPTH) -> pd.DataFrame:
    """Best `depth` candidates per query; ties break on product id, as in `trec.ranked`."""
    t = table[["query_id", "product_id", "row", "gain"]].assign(l1_score=scores)
    t = t.sort_values(["query_id", "l1_score", "product_id"], ascending=[True, False, True])
    t["l1_rank"] = t.groupby("query_id").cumcount() + 1
    return t[t.l1_rank <= depth].reset_index(drop=True)


def main(splits: list[str]) -> None:
    system = json.loads((CONFIGS / "l1.json").read_text())["system"]
    for split in splits:
        table = load_table(split)
        top = top_lists(table, l1_scores(split, system, table))
        top.to_parquet(LTR / f"l1_top_{split}.parquet", index=False)
        in50 = top[top.l1_rank <= 50]
        relevant = (in50.gain >= 2).sum() / (table.gain >= 2).sum()
        print(
            f"{split}: {top.query_id.nunique():,} queries, judged in top 50 "
            f"{in50.gain.notna().mean():.3f}, retrieved relevant kept in top 50 {relevant:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1:] or ["val", "ltr", "encoder"])
