"""Train the L1 rankers and compare them on val with the hybrid order they start from.

Run: uv run python -m searchfunnel.ranking.train_ltr
Writes artifacts/ltr/<system>.txt (models), runs/l1__<system>__val.trec, metrics JSON.
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from searchfunnel.data.esci import GAINS, load_qrels
from searchfunnel.eval.metrics import evaluate, per_query
from searchfunnel.eval.report import save_metrics
from searchfunnel.eval.significance import paired_bootstrap
from searchfunnel.eval.trec import write_run
from searchfunnel.paths import LTR, RUNS
from searchfunnel.ranking.ltr import PARAMS, SEED, load_table, rank, train

METRICS = ["ndcg@10", "ndcg@50", "mrr@10", "recall@50", "unjudged@10"]
SYSTEMS = {
    f"{objective}_{unjudged}": (objective, unjudged)
    for objective in ("pointwise", "lambdamart")
    for unjudged in ("judged", "zero")
}


def summarize(qrels, run) -> dict:
    res = evaluate(qrels, run, METRICS)
    res["ndcg@10_judged"] = evaluate(qrels, run, ["ndcg@10"], judged_only=True)["ndcg@10"]
    res["mrr@10_exact"] = evaluate(qrels, run, ["mrr@10"], min_rel=3)["mrr@10"]
    return res


def query_scores(qrels, run) -> pd.DataFrame:
    df = per_query(qrels, run, ["recall@50", "ndcg@10"])
    df["ndcg@10_judged"] = per_query(qrels, run, ["ndcg@10"], judged_only=True)["ndcg@10"]
    return df


def run_system(name: str) -> tuple[dict, pd.DataFrame]:
    objective, unjudged = SYSTEMS[name]
    ltr, val, qrels = load_table("ltr"), load_table("val"), load_qrels("val")
    t0 = time.time()
    threads = max(1, os.cpu_count() // len(SYSTEMS))
    model = train(ltr, objective, unjudged, num_threads=threads)
    model.save_model(LTR / f"{name}.txt")
    print(f"{name}: {model.best_iteration} trees, {time.time() - t0:.0f}s", flush=True)
    run = rank(model, val)
    write_run(run, RUNS / f"l1__{name}__val.trec", tag=name)
    res = summarize(qrels, run)
    config = {"stage": "l1", "objective": objective, "unjudged": unjudged, "seed": SEED}
    config |= {"trees": model.best_iteration, "gains": GAINS, "params": PARAMS}
    save_metrics(f"l1_{name}_val", "val", config, res)
    return res, query_scores(qrels, run)


def main() -> None:
    val, qrels = load_table("val"), load_qrels("val")
    hybrid = {
        q: dict(zip(g.product_id, -g["rank"].astype(float), strict=True))
        for q, g in val.groupby("query_id")
    }
    rows, frames = {"hybrid": summarize(qrels, hybrid)}, {"hybrid": query_scores(qrels, hybrid)}
    with ProcessPoolExecutor(len(SYSTEMS)) as pool:
        for name, (res, scores) in zip(SYSTEMS, pool.map(run_system, SYSTEMS), strict=True):
            rows[name], frames[name] = res, scores

    table = pd.DataFrame({n: {m: r["mean"] for m, r in x.items()} for n, x in rows.items()}).T
    print(table.round(4).to_markdown())
    pairs = [("hybrid", name) for name in SYSTEMS] + [("pointwise_zero", "lambdamart_zero")]
    tests = [
        {"a": a, "b": b, "metric": m, **vars(paired_bootstrap(frames[a][m], frames[b][m]))}
        for a, b in pairs
        for m in frames[a]
    ]
    print(pd.DataFrame(tests).round(4).to_markdown(index=False))
    save_metrics(
        "l1_comparison_val", "val", {"stage": "l1", "depth": 500}, {"systems": rows, "tests": tests}
    )


if __name__ == "__main__":
    main()
