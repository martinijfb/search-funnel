"""Evaluate the L2 stage (50 -> 10) on val: cross-encoders as the final ranker, and the
cross-encoder score as one more LightGBM feature. LightGBM process: torch-free, it only reads
the scores that ranking/cross_encoder.py saved.

Every system re-orders L1's top K and keeps L1's order below K, so runs stay comparable at
full depth. `task1` is the ESCI paper's setting instead: rank each query's judged products
only (NDCG over the whole list, paper gains 1/0.1/0.01/0). No retrieval, so it isolates how
well a model orders Exact > Substitute > Complement > Irrelevant.

Run: uv run python -m searchfunnel.ranking.eval_l2 compare <model> [<model> ...]
     uv run python -m searchfunnel.ranking.eval_l2 depth <model>
     uv run python -m searchfunnel.ranking.eval_l2 feature <model>
     uv run python -m searchfunnel.ranking.eval_l2 task1 <split> <model> [<model> ...]
"""

import json
import sys

import pandas as pd

from searchfunnel.data.esci import PAPER_GAINS, load_qrels
from searchfunnel.eval.metrics import evaluate, per_query
from searchfunnel.eval.report import save_metrics
from searchfunnel.eval.significance import paired_bootstrap
from searchfunnel.eval.trec import Run, ranked, read_run, write_run
from searchfunnel.features.extract import FEATURES
from searchfunnel.paths import ARTIFACTS, CONFIGS, LTR, RUNS
from searchfunnel.ranking.ltr import load_table, train

CE_DIR = ARTIFACTS / "ce"
METRICS = ["ndcg@10", "mrr@10", "unjudged@10"]
TESTED = ["ndcg@10", "ndcg@10_judged", "mrr@10_exact"]
DEPTHS = (10, 25, 50, 100)
K = 50


def l1_run(split: str) -> Run:
    """L1's full ranking (500 deep), from its run file."""

    system = json.loads((CONFIGS / "l1.json").read_text())["system"]
    return read_run(RUNS / f"l1__{system}__{split}.trec")


def rerank(l1: Run, scores: Run, k: int) -> Run:
    """Order each query's top k by `scores`, then the rest as L1 had them.

    Output scores are -rank, so the two parts can never interleave.
    """
    out = {}
    for q, docs in l1.items():
        order = ranked(docs)
        s = scores[q]
        head = sorted(order[:k], key=lambda d: (-s[d], d))
        out[q] = {d: -float(i) for i, d in enumerate(head + order[k:], start=1)}
    return out


def ce_scores(model: str, split: str) -> Run:
    t = pd.read_parquet(CE_DIR / model / f"scores_{split}.parquet")
    return {
        q: dict(zip(g.product_id, g.score.astype(float), strict=True))
        for q, g in t.groupby("query_id")
    }


def summarize(qrels, run: Run) -> dict:
    res = evaluate(qrels, run, METRICS)
    res["ndcg@10_judged"] = evaluate(qrels, run, ["ndcg@10"], judged_only=True)["ndcg@10"]
    res["mrr@10_exact"] = evaluate(qrels, run, ["mrr@10"], min_rel=3)["mrr@10"]
    return res


def query_scores(qrels, run: Run) -> pd.DataFrame:
    df = per_query(qrels, run, ["ndcg@10"])
    df["ndcg@10_judged"] = per_query(qrels, run, ["ndcg@10"], judged_only=True)["ndcg@10"]
    df["mrr@10_exact"] = per_query(qrels, run, ["mrr@10"], min_rel=3)["mrr@10"]
    return df


def task1(scores: Run, split: str) -> pd.Series:
    """Per-query NDCG over the judged list with the paper's gains."""
    paper = load_qrels(split, PAPER_GAINS)
    return per_query(paper, scores, ["ndcg@1000"], gain="linear", judged_only=True)["ndcg@1000"]


def tests(frames: dict[str, pd.DataFrame], pairs: list[tuple[str, str]]) -> list[dict]:
    return [
        {"a": a, "b": b, "metric": m, **vars(paired_bootstrap(frames[a][m], frames[b][m]))}
        for a, b in pairs
        for m in frames[a].columns.intersection(frames[b].columns)
    ]


def show(rows: dict, results: list[dict]) -> None:
    table = pd.DataFrame({n: {m: r["mean"] for m, r in x.items()} for n, x in rows.items()}).T
    print(table.round(4).to_markdown())
    cols = ["a", "b", "metric", "delta", "ci_low", "ci_high", "p_value"]
    print(pd.DataFrame(results)[cols].round(4).to_markdown(index=False), flush=True)


def cmd_compare(*models: str) -> None:
    """Each model as the final stage at K, against L1 and against the model before it."""
    qrels, l1 = load_qrels("val"), l1_run("val")
    rows, frames = {"l1": summarize(qrels, l1)}, {"l1": query_scores(qrels, l1)}
    for m in models:
        scores = ce_scores(m, "val")
        run = rerank(l1, scores, K)
        write_run(run, RUNS / f"l2__{m}__val.trec", tag=m)
        rows[m], frames[m] = summarize(qrels, run), query_scores(qrels, run)
        t1 = task1(scores, "val")
        rows[m]["task1_ndcg"] = {"mean": float(t1.mean()), "n": int(t1.notna().sum())}
        frames[m]["task1_ndcg"] = t1
        save_metrics(f"l2_{m}_val", "val", {"stage": "l2", "model": m, "depth": K}, rows[m])
    # The ceiling at this depth: L1's top K in perfect label order (unjudged = 0)
    perfect = {q: {d: qrels[q].get(d, 0) for d in docs} for q, docs in l1.items()}
    rows["oracle"] = summarize(qrels, rerank(l1, perfect, K))
    pairs = [("l1", m) for m in models] + list(zip(models, models[1:], strict=False))
    results = tests(frames, pairs)
    show(rows, results)
    save_metrics(
        "l2_comparison_val", "val", {"stage": "l2", "depth": K}, {"systems": rows, "tests": results}
    )


def cmd_depth(model: str) -> None:
    """Quality against how many candidates the cross-encoder reads."""
    qrels, l1, scores = load_qrels("val"), l1_run("val"), ce_scores(model, "val")
    rows, frames = {"0": summarize(qrels, l1)}, {"0": query_scores(qrels, l1)}
    for k in DEPTHS:
        run = rerank(l1, scores, k)
        rows[str(k)], frames[str(k)] = summarize(qrels, run), query_scores(qrels, run)
    results = tests(frames, list(zip(rows, list(rows)[1:], strict=False)))
    show(rows, results)
    save_metrics(
        "l2_depth_val",
        "val",
        {"stage": "l2", "model": model, "depths": DEPTHS},
        {"depths": rows, "tests": results},
    )


def with_ce(split: str, model: str) -> pd.DataFrame:
    """L1 features of L1's top K, plus the cross-encoder score."""
    key = ["query_id", "product_id"]
    top = pd.read_parquet(LTR / f"l1_top_{split}.parquet", columns=[*key, "l1_rank"])
    ce = pd.read_parquet(CE_DIR / model / f"scores_{split}.parquet")
    t = load_table(split).merge(top[top.l1_rank <= K], on=key, validate="one_to_one")
    t = t.merge(ce.rename(columns={"score": "ce_score"}), on=key, how="left")
    assert t.ce_score.notna().all()
    return t


def cmd_feature(model: str) -> None:
    """LightGBM on the L1 features + the cross-encoder score, over L1's top K."""
    qrels, l1 = load_qrels("val"), l1_run("val")
    ltr, val = with_ce("ltr", model), with_ce("val", model)
    ce_only = rerank(l1, ce_scores(model, "val"), K)
    rows = {"l1": summarize(qrels, l1), "ce_only": summarize(qrels, ce_only)}
    frames = {"l1": query_scores(qrels, l1), "ce_only": query_scores(qrels, ce_only)}
    importance, depths = {}, {}
    for unjudged in ("judged", "zero"):
        name = f"lgbm_ce_{unjudged}"
        booster = train(ltr, "lambdamart", unjudged, [*FEATURES, "ce_score"])
        booster.save_model(LTR / f"l2_{name}.txt")
        val["pred"] = booster.predict(val[booster.feature_name()])
        scores = {
            q: dict(zip(g.product_id, g.pred, strict=True)) for q, g in val.groupby("query_id")
        }
        run = rerank(l1, scores, K)
        write_run(run, RUNS / f"l2__{name}__val.trec", tag=name)
        rows[name], frames[name] = summarize(qrels, run), query_scores(qrels, run)
        runs = {f"{name}@{k}": rerank(l1, scores, k) for k in DEPTHS if k <= K}
        depth_frames = {n: query_scores(qrels, r) for n, r in runs.items()}
        depths[name] = {
            "systems": {n: summarize(qrels, r) for n, r in runs.items()},
            "tests": tests(depth_frames, list(zip(runs, list(runs)[1:], strict=False))),
        }
        gain = pd.Series(booster.feature_importance("gain"), booster.feature_name())
        importance[name] = (gain / gain.sum()).nlargest(8).round(4).to_dict()
        print(name, booster.best_iteration, "trees; gain share", importance[name], flush=True)
    results = tests(
        frames,
        [("l1", n) for n in list(rows)[1:]]
        + [("ce_only", n) for n in importance]
        + [tuple(importance)],
    )
    show(rows, results)
    save_metrics(
        "l2_feature_val",
        "val",
        {"stage": "l2", "model": model, "depth": K},
        {"systems": rows, "tests": results, "gain_share": importance, "depths": depths},
    )


def cmd_task1(split: str, *models: str) -> None:
    """ESCI Task 1 alone, comparable with published numbers. Each model against the one before."""
    frames = {m: task1(ce_scores(m, split), split).to_frame("task1_ndcg") for m in models}
    rows = {
        m: {"task1_ndcg": {"mean": float(f.task1_ndcg.mean()), "n": int(f.task1_ndcg.count())}}
        for m, f in frames.items()
    }
    results = tests(frames, list(zip(models, models[1:], strict=False)))
    show(rows, results)
    config = {"gains": PAPER_GAINS, "cutoff": "whole judged list"}
    save_metrics(f"task1_{split}", split, config, {"systems": rows, "tests": results})


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    {"compare": cmd_compare, "depth": cmd_depth, "feature": cmd_feature, "task1": cmd_task1}[cmd](
        *rest
    )
