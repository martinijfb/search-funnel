"""Write reports/phase4_cross_encoder.md from the saved L2 metrics. No models are loaded.

Run after eval_l2 (compare, depth, feature) and cross_encoder latency:
  uv run python -m searchfunnel.ranking.report_l2
"""

import json

import pandas as pd

from searchfunnel.paths import CONFIGS, METRICS, REPORTS


def load(name: str) -> dict:
    return json.loads((METRICS / f"{name}.json").read_text())


def fmt(r: dict) -> str:
    return f"{r['delta']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] p={r['p_value']:.4f}"


def means(systems: dict) -> str:
    table = pd.DataFrame({n: {m: r["mean"] for m, r in x.items()} for n, x in systems.items()}).T
    return table.round(4).to_markdown()


def deltas(tests: list[dict]) -> str:
    rows = [
        {"comparison": f"{r['b']} vs {r['a']}", "metric": r["metric"], "text": fmt(r)}
        for r in tests
    ]
    order = list(dict.fromkeys(r["comparison"] for r in rows))
    table = pd.DataFrame(rows).pivot(index="comparison", columns="metric", values="text")
    return table.loc[order].fillna("").to_markdown()


def latency_table(rows: list[dict]) -> str:
    t = pd.DataFrame(rows)
    t["ms"] = t.apply(lambda r: f"{r.p50:.0f} / {r.p95:.0f}", axis=1)
    t = t.pivot(index=["model", "device"], columns="k", values="ms").reset_index()
    return t.to_markdown(index=False)


def blind_check() -> str:
    """Summary of the hand-labelled sample of unjudged products."""
    t = pd.read_csv(REPORTS / "phase4_unjudged_check.csv", dtype=str)
    good = t.llm_label.isin(["E", "S"])
    rows = [
        {"group": g, "products": len(x), "relevant (E or S)": f"{good[x.index].mean():.0%}"}
        for g, x in t.groupby("source")
        if not g.startswith("control")
    ]
    c = t[t.human_label.notna()]
    agree = (c.human_label.isin(["E", "S"]) == good[c.index]).sum()
    table = pd.DataFrame(rows).to_markdown(index=False)
    note = f"On {len(c)} human-labelled controls the labels agree on {agree} (relevant or not)."
    return f"{table}\n\n{note}"


def main() -> None:
    comparison, depth = load("l2_comparison_val"), load("l2_depth_val")
    feature, latency = load("l2_feature_val"), load("l2_latency_val")
    model = depth["config"]["model"]
    chosen = json.loads((CONFIGS / "l2.json").read_text())["ranker"]
    share = pd.DataFrame(feature["results"]["gain_share"]).round(3).fillna("").to_markdown()
    text = f"""# Phase 4: cross-encoder reranking (L2, 50 -> 10)

Split: val (2,089 queries). Gains E/S/C/I = 3/2/1/0. Every system re-orders L1's top
{comparison["config"]["depth"]} and keeps L1's order below that. `ndcg@10` counts unjudged
products as irrelevant; `ndcg@10_judged` drops them first; `mrr@10_exact` looks for the first
Exact product.
`task1_ndcg` is the ESCI paper's setting: rank only the judged products (paper gains
1/0.1/0.01/0, whole list), with no retrieval involved. `oracle` is the best possible order of
the same 50 products. Fine-tuned models saw only the "encoder" 60% of train queries.

## Reading this

- **Chosen L2: `{chosen}`**, LightGBM with the cross-encoder score as an extra feature. It is
  the only system significantly better than L1 on all three tested metrics. The cross-encoder
  alone orders judged products better still, so on `ndcg@10_judged` alone it would have been the
  pick. Only the `ce-minilm-lambda` score was tried as a feature.
- **25 candidates are nearly as good as 50** for `{chosen}`, at half the cross-encoder's cost. 50
  stays the setting for the results tables; 25 is the better choice for a live demo on a CPU.
- **Off the shelf, neither reranker beats L1.** They were trained on web passages. The larger
  one is about 6x slower and no better, so it was not fine-tuned.
- **Fine-tuning helps ordering.** `ce-minilm-lambda` (listwise LambdaLoss) was chosen on
  `ndcg@10_judged`, a rule set before its result was known. Its lead over pointwise `bce` is
  within noise on that metric.
- **The two NDCGs disagree about the cross-encoder** because it moves more unjudged products
  into the top 10, and `ndcg@10` scores those as irrelevant. See the blind check below. The same
  effect can flatter `{chosen}`: it trains with unjudged = 0, so part of its `ndcg@10` gain may be
  learning which products tend to get judged.
- **Six cross-encoders and two LightGBM variants were compared on val**, so the winner's margin
  is slightly optimistic. The test split has not been used; Phase 5 reports it.

### What didn't work: zeros from a different source than the positives (`ce-minilm-bce-mixed`)

It trains on every judged pair plus unjudged products from L1's top 50 as gain 0. Judged products
come from anywhere, the zeros only from L1's best 50, so in that data being a strong match
predicts label 0: mean gain is 1.02 inside L1's top 50 and 1.86 outside, while judged pairs alone
give 2.34 and 1.86. `ce-minilm-bce-top50` takes every pair from L1's top 50 and recovers.

### Are the unjudged products it promotes any good?

Unjudged products that `ce-minilm-bce` pulled into the top 10 or pushed out of it, one per query,
shuffled with human-labelled controls and labelled without seeing the source:

{blind_check()}

The labels come from an LLM (Claude) reading title, brand, color and the first bullet words, not
from a person. With 45 per group the 95% interval on the difference is about +/-20 points. It
suggests most of the `ndcg@10` drop is missing labels, and cannot rule out a real difference.
All labels: `phase4_unjudged_check.csv`.

## Models as the final stage

{means(comparison["results"]["systems"])}

{deltas(comparison["results"]["tests"])}

Paired bootstrap, 95% intervals. No correction for the number of tests.

## How many candidates to re-rank (`{model}`; 0 = L1 only)

{means(depth["results"]["depths"])}

Each depth against the one before it:

{deltas(depth["results"]["tests"])}

## Final stage, or a feature for LightGBM?

`ce_only` sorts by the score of `{feature["config"]["model"]}`. `lgbm_ce_*` is LambdaMART on the
30 L1 features plus that score, trained on the ltr queries, with unjudged products dropped
(`judged`) or counted as gain 0 (`zero`).

{means(feature["results"]["systems"])}

{deltas(feature["results"]["tests"])}

`{chosen}` when it re-orders only L1's top K:

{means(feature["results"]["depths"][chosen]["systems"])}

{deltas(feature["results"]["depths"][chosen]["tests"])}

Share of split gain (top features):

{share}

## Latency: one query, p50 / p95 ms, by number of candidates

{latency_table(latency["results"]["rows"])}

Tokenizing plus the forward pass, on the development Mac (M4 Pro). `mps` is its GPU in half
precision; `cpu` is 32-bit PyTorch, not an optimised runtime.
"""
    (REPORTS / "phase4_cross_encoder.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
