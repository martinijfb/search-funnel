"""Measure L1 latency and write reports/phase3_ltr.md from the saved metrics.

Run after train_ltr and ablate, with nothing else running (it times single queries):
  uv run python -m searchfunnel.ranking.report_ltr
"""

import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from searchfunnel.data.esci import load_queries
from searchfunnel.eval.report import save_metrics
from searchfunnel.features.extract import FEATURE_GROUPS, FEATURES, load_extractor
from searchfunnel.paths import CONFIGS, LTR, METRICS, REPORTS
from searchfunnel.ranking.ltr import load_table
from searchfunnel.retrieval.dense import query_path

N_WARMUP, N_TIMED = 50, 300


def results(name: str) -> dict:
    return json.loads((METRICS / f"{name}.json").read_text())["results"]


def measure_latency(system: str) -> dict:
    """Per-query ms for feature extraction and scoring, 500 candidates, one thread."""
    model_key = json.loads((CONFIGS / "hybrid.json").read_text())["model"]
    extractor = load_extractor(model_key)
    extractor.emb = np.array(extractor.emb)  # the server keeps embeddings in memory
    model = lgb.Booster(model_file=LTR / f"{system}.txt")
    queries, q_emb = load_queries("val"), np.load(query_path(model_key, "val"))
    lists = dict(list(load_table("val").groupby("query_id")))
    picks = np.random.default_rng(0).choice(len(queries), N_WARMUP + N_TIMED, replace=False)
    ms = []
    for i in picks:
        c = lists[queries.query_id[i]]
        args = (c.row.to_numpy(), c.bm25_rank.to_numpy(), c.dense_rank.to_numpy())
        t0 = time.perf_counter()
        X = extractor.extract(queries["query"][i], q_emb[i], *args)
        t1 = time.perf_counter()
        model.predict(X, num_threads=1)
        ms.append((t1 - t0, time.perf_counter() - t1))
    t = np.array(ms[N_WARMUP:]) * 1000
    parts = {"features": t[:, 0], "scoring": t[:, 1], "total": t.sum(1)}
    return {
        k: {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}
        for k, v in parts.items()
    }


def fmt(r: dict) -> str:
    return f"{r['delta']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] p={r['p_value']:.4f}"


def main() -> None:
    system = json.loads((CONFIGS / "l1.json").read_text())["system"]
    latency = measure_latency(system)
    save_metrics(
        "l1_latency_val", "val", {"system": system, "candidates": 500, "threads": 1}, latency
    )
    comparison, ablation = results("l1_comparison_val"), results("l1_ablation_val")

    systems = pd.DataFrame(
        {n: {m: r["mean"] for m, r in x.items()} for n, x in comparison["systems"].items()}
    ).T
    tests = pd.DataFrame(
        [
            {"comparison": f"{r['b']} vs {r['a']}", "metric": r["metric"], "text": fmt(r)}
            for r in comparison["tests"]
        ]
    ).pivot(index="comparison", columns="metric", values="text")
    drop = pd.DataFrame(ablation["drop"])
    drop["text"] = drop.apply(lambda r: f"{r.delta:+.4f} (p={r.p_value:.3f})", axis=1)
    drop = drop.pivot(index="dropped", columns="metric", values="text")
    shap = pd.Series(ablation["mean_abs_shap"])
    shap = (shap / shap.sum()).rename("share of mean abs SHAP").head(12)

    groups = "; ".join(
        f"**{g}** " + ", ".join(f for f in FEATURES if FEATURE_GROUPS[f] == g)
        for g in dict.fromkeys(FEATURE_GROUPS.values())
    )
    text = f"""# Phase 3: features and learning to rank (L1, 500 -> 50)

Split: val (2,089 queries). Gains E/S/C/I = 3/2/1/0; relevant = Exact or Substitute. Every
system re-orders the same 500 hybrid candidates (BM25F + `bge-small-ft60`, RRF), so all rows
have the same Recall@500. `ndcg@10` counts unjudged products as irrelevant; `ndcg@10_judged`
drops them first. Trained on the 7,429 "ltr" train queries (see phase3_leakage.md).

## Systems

{systems.round(4).to_markdown()}

`_judged` trains on judged candidates only; `_zero` trains on all candidates with unjudged = 0.

## Significance (paired bootstrap)

{tests.to_markdown()}

## Reading this

- **Unjudged candidates matter more than the loss function.** Only about 3% of candidates are
  judged. Trained on those alone, both models lose relevant products from the top 50: they
  never saw the ordinary junk that fills a real list.
- **Chosen L1: `{system}`.** Best Recall@50, which is this stage's job.
- **Limit of the result.** On judged products only, NDCG@10 barely moves. L1 is good at
  separating plausible products from junk, not at ordering Exact above Substitute above
  Irrelevant. That is left to the cross-encoder. Part of the `ndcg@10` gain may also be the
  model learning which products tend to get judged, since unjudged counts as 0 in both
  training and that metric.

## Ablation: drop one feature group and retrain (change vs the full {len(FEATURES)}-feature model)

{drop.to_markdown()}

{len(drop) * drop.shape[1]} tests without multiple-comparison correction, so read p-values near
0.05 as noise. Groups overlap a lot (BM25 scores, ranks and coverage share information), so a
small drop means "replaceable", not "useless".

Groups: {groups}

## Top features by SHAP

{shap.round(3).to_markdown()}

## Latency (one query, 500 candidates, one thread, embeddings in memory)

{pd.DataFrame(latency).T.round(1).to_markdown()}

ms, on the development Mac. Retrieval time is separate (phase1 and phase2 reports).
"""
    (REPORTS / "phase3_ltr.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
