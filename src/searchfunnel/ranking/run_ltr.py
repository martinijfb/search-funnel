"""Apply the saved rankers to a split and write their runs. Nothing is trained or tuned here.

LightGBM process: the cross-encoder scores are read from disk.

Run: uv run python -m searchfunnel.ranking.run_ltr l1 test   # needs features_<split>
     uv run python -m searchfunnel.ranking.run_ltr l2 test   # needs l1_lists and CE scores
"""

import json
import sys

import lightgbm as lgb

from searchfunnel.eval.trec import write_run
from searchfunnel.paths import CONFIGS, LTR, RUNS
from searchfunnel.ranking.eval_l2 import K, ce_scores, l1_run, rerank, with_ce
from searchfunnel.ranking.ltr import load_table, rank

L1_SYSTEMS = ("pointwise_zero", "lambdamart_zero")
CROSS_ENCODERS = ("ce-minilm", "ce-minilm-lambda")  # off the shelf, fine-tuned


def run_l1(split: str) -> None:
    table = load_table(split)
    for name in L1_SYSTEMS:
        run = rank(lgb.Booster(model_file=LTR / f"{name}.txt"), table)
        write_run(run, RUNS / f"l1__{name}__{split}.trec", tag=name)
        print(f"{name} {split}: {len(run):,} queries", flush=True)


def run_l2(split: str) -> None:
    cfg = json.loads((CONFIGS / "l2.json").read_text())
    assert cfg["input_depth"] == K
    l1 = l1_run(split)
    systems = {m: ce_scores(m, split) for m in CROSS_ENCODERS}
    booster = lgb.Booster(model_file=LTR / f"l2_{cfg['ranker']}.txt")
    systems[cfg["ranker"]] = rank(booster, with_ce(split, cfg["cross_encoder"]))
    for name, scores in systems.items():
        write_run(rerank(l1, scores, K), RUNS / f"l2__{name}__{split}.trec", tag=name)
        print(f"{name} {split}: {len(l1):,} queries", flush=True)


if __name__ == "__main__":
    stage, *splits = sys.argv[1:]
    for s in splits:
        {"l1": run_l1, "l2": run_l2}[stage](s)
