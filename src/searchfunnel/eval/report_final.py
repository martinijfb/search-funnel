"""Write reports/phase5_final.md from the saved metrics. No models are loaded.

Run after final (val and test), eval_l2 task1 (test) and latency:
  uv run python -m searchfunnel.eval.report_final
"""

import json

import pandas as pd

from searchfunnel.eval.final import LADDER, PRIMARY
from searchfunnel.paths import REPORTS
from searchfunnel.ranking.report_l2 import fmt, load

LABELS = {
    "bm25": "BM25F",
    "dense": "Dense (fine-tuned bge-small)",
    "hybrid": "Hybrid (RRF of the two)",
    "pointwise": "+ LightGBM, pointwise",
    "lambdamart": "+ LightGBM, LambdaMART (L1)",
    "final": "+ cross-encoder score (L2)",
    "dense_base": "Dense, off the shelf",
    "ce_base": "L1 + cross-encoder alone, off the shelf",
    "ce_only": "L1 + cross-encoder alone, fine-tuned",
}
COLUMNS = {
    "recall@500": "Recall@500",
    "recall@50": "Recall@50",
    "ndcg@10": "NDCG@10",
    "ndcg@10_judged": "NDCG@10 judged",
    "mrr@10": "MRR@10",
    "mrr@10_exact": "MRR@10 Exact",
    "unjudged@10": "unjudged in top 10",
}
LOSS_LABELS = {
    "retrieval": "Retrieval: relevant products not among the 500 candidates",
    "l1_cut": "L1's cut: retrieved, but not in its top 50",
    "l2_order": "Final order: judged products of the top 50 in the wrong order",
    "unjudged": "Unjudged products in the top 10, counted as irrelevant",
}
GROUPS = {
    "words": "Words in the query",
    "full_matches": "Catalog products containing every query word",
    "source": "How ESCI sampled the query",
}


def md(rows: list[dict]) -> str:
    return pd.DataFrame(rows).to_markdown(index=False, disable_numparse=True)


def find(tests: list[dict], a: str, b: str, metric: str) -> dict:
    return next(t for t in tests if (t["a"], t["b"], t["metric"]) == (a, b, metric))


def p_text(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def results_table(res: dict, latency: dict) -> str:
    rows = []
    for i, s in enumerate(LADDER):
        row = {"system": LABELS[s]}
        row |= {label: f"{res['systems'][s][m]['mean']:.3f}" for m, label in COLUMNS.items()}
        for on, name in (("mps", "GPU"), ("cpu", "CPU")):
            row[f"p95 ms, {name}"] = f"{latency['systems'][on][s]['p95']:.0f}"
        row["step vs the row above"] = "–"
        if i:
            a, metric = LADDER[i - 1], PRIMARY[LADDER[i - 1], s]
            t = find(res["tests"], a, s, metric)
            row["step vs the row above"] = (
                f"{COLUMNS[metric]} {t['delta']:+.3f} (p {p_text(t['p_value'])})"
            )
        rows.append(row)
    return md(rows)


def val_test_table(val: dict, test: dict) -> str:
    rows = []
    for (a, b), m in [*PRIMARY.items(), (("bm25", "final"), "ndcg@10")]:
        x, y = find(val["tests"], a, b, m), find(test["tests"], a, b, m)
        rows.append({"step": f"{LABELS[b]} vs {LABELS[a]}", "metric": COLUMNS[m]})
        rows[-1] |= {"val": fmt(x), "test": fmt(y)}
    return md(rows)


def tests_table(tests: list[dict], pairs: list[tuple[str, str]]) -> str:
    rows = []
    for a, b in pairs:
        row = {"comparison": f"{LABELS[b]} vs {LABELS[a]}"}
        for t in tests:
            if (t["a"], t["b"]) == (a, b):
                row[COLUMNS[t["metric"]]] = fmt(t)
        rows.append(row)
    return pd.DataFrame(rows).fillna("same").to_markdown(index=False)


def loss_table(val: dict, test: dict) -> str:
    return md(
        [
            {
                "where": label,
                "val": f"{val['ndcg@10_lost'][k]:.3f}",
                "test": f"{test['ndcg@10_lost'][k]:.3f}",
                "share of the loss, test": f"{test['ndcg@10_lost'][k] / total(test):.0%}",
            }
            for k, label in LOSS_LABELS.items()
        ]
    )


def total(res: dict) -> float:
    return sum(res["ndcg@10_lost"].values())


def breakdown_table(res: dict, group: str) -> str:
    rows = []
    for r in res["breakdowns"]:
        if r["group"] != group:
            continue
        row = {GROUPS[group]: r["value"], "queries": f"{r['n']:,}"}
        row["Recall@500"] = f"{r['recall@500']:.3f}"
        for s in ("bm25", "hybrid", "lambdamart", "final"):
            row[f"NDCG@10 {s}"] = f"{r[f'ndcg@10 {s}']:.3f}"
        row["judged-only, bm25"] = f"{r['judged bm25']:.3f}"
        row["judged-only, final"] = f"{r['judged final']:.3f}"
        row["unjudged in top 10"] = f"{r['unjudged@10']:.0%}"
        for a, label in (("bm25", "BM25F"), ("lambdamart", "L1")):
            t = r[f"final vs {a}"]
            row[f"final vs {label}"] = (
                f"{t['delta']:+.3f} [{t['ci_low']:+.3f}, {t['ci_high']:+.3f}]"
            )
        rows.append(row)
    return md(rows)


def latency_table(latency: dict) -> str:
    names = {
        "bm25": "BM25F, top 1000",
        "encode": "Encode the query",
        "ann": "HNSW search, top 1000",
        "fuse": "RRF, keep 500",
        "features": "30 features for 500 products",
        "l1": "LambdaMART on 500",
        "ce50": "Cross-encoder on 50",
        "ce25": "Cross-encoder on 25",
        "l2": "Final LightGBM on 50",
    }
    rows = []
    for key, label in names.items():
        row = {"stage": label}
        for on, name in (("mps", "GPU"), ("cpu", "CPU")):
            s = latency["stages"].get(f"{key}_{on}") or latency["stages"][key]
            row[name] = f"{s['p50']:.1f} / {s['p95']:.1f}"
        rows.append(row)
    for key, label in (
        ("final", "**Whole funnel**"),
        ("final@25", "**Whole funnel, 25 re-ranked**"),
    ):
        row = {"stage": label}
        for on, name in (("mps", "GPU"), ("cpu", "CPU")):
            s = latency["systems"][on][key]
            row[name] = f"**{s['p50']:.0f} / {s['p95']:.0f}**"
        rows.append(row)
    return md(rows)


def failure_section() -> str:
    data = json.loads((REPORTS / "failure_cases.json").read_text())
    assert data["split"] == "test"
    return "\n\n".join(
        f"**{i}. `{c['query']}`** ({c['group']}) NDCG@10 {c['ndcg@10_bm25']:.2f} with BM25F, "
        f"{c['ndcg@10_final']:.2f} final. *{c['reason']}.* {c['explanation']}"
        for i, c in enumerate(data["cases"], start=1)
    )


def cause_counts() -> dict:
    cases = json.loads((REPORTS / "failure_cases.json").read_text())["cases"]
    return pd.Series([c["cause"] for c in cases]).value_counts().to_dict()


def main() -> None:
    val, res = load("final_val")["results"], load("final_test")["results"]
    latency, task1 = load("final_latency_val")["results"], load("task1_test")["results"]

    def m(system: str, metric: str = "ndcg@10") -> float:
        return res["systems"][system][metric]["mean"]

    def d(a: str, b: str, metric: str = "ndcg@10") -> str:
        t = find(res["tests"], a, b, metric)
        return f"{t['delta']:+.3f} (p {p_text(t['p_value'])})"

    def group(name: str, value: str) -> dict:
        return next(r for r in res["breakdowns"] if (r["group"], r["value"]) == (name, value))

    lost = res["ndcg@10_lost"]
    n = sum(r["n"] for r in res["breakdowns"] if r["group"] == "words")
    before_l2 = (lost["retrieval"] + lost["l1_cut"]) / total(res)
    t1 = {k: v["task1_ndcg"]["mean"] for k, v in task1["systems"].items()}
    broad, none = group("full_matches", "1000+"), group("full_matches", "0")
    gains = [r["final vs bm25"]["delta"] for r in res["breakdowns"] if r["value"] != "nlqec"]
    short, nl = group("words", "1-2"), group("source", "nlqec")
    neg, other = group("source", "negations"), group("source", "other")
    depth_tests = load("l2_feature_val")["results"]["depths"]["lgbm_ce_zero"]["tests"]
    k25 = find(depth_tests, "lgbm_ce_zero@25", "lgbm_ce_zero@50", "ndcg@10")
    cpu, causes = latency["systems"]["cpu"], cause_counts()
    side = [("bm25", "final"), ("dense_base", "dense"), ("ce_base", "ce_only")]
    side += [("lambdamart", "ce_only"), ("ce_only", "final")]

    text = f"""# Phase 5: final results on the test split

Split: the official ESCI test split, US English, Task 1 ({n:,} queries), searched against the
full catalog of 1,215,854 products. Gains E/S/C/I = 3/2/1/0; relevant = Exact or Substitute.
`NDCG@10` counts unjudged products as irrelevant; `NDCG@10 judged` drops them first; `MRR@10
Exact` looks for the first Exact product.

**Test was used once.** Models, settings, metrics, comparisons, query groups and the rule that
draws the failure cases were fixed on validation. The code was checked there first (it reproduces
the Phase 3 and 4 numbers), and no model or setting was changed after the test run.
Added to this report after seeing the test results: the judged-only and unjudged columns by query
group, and the share of queries that got better or worse.

## Results

{results_table(res, latency)}

Every row re-ranks or combines the rows above it, except Dense, which stands alone. Latency is
the sum of the stages for one query (see Latency). Significance: paired bootstrap over queries.

- **Every step improves the metric it is meant to improve.** From BM25F to the full funnel,
  Recall@500 goes from {m("bm25", "recall@500"):.3f} to {m("final", "recall@500"):.3f} and NDCG@10
  from {m("bm25"):.3f} to {m("final"):.3f} ({m("final") / m("bm25") - 1:+.0%}).
- **Dense retrieval alone is a mixed picture.** It finds more relevant products than BM25F, but
  its NDCG@10 is lower, {d("bm25", "dense")}, while judged-only NDCG@10 is higher,
  {d("bm25", "dense", "ndcg@10_judged")}. It returns more products that nobody labelled.
- **Compared with BM25F query by query,** the funnel is better on
  {res["final_vs_bm25"]["better"]:.0%} of queries, worse on {res["final_vs_bm25"]["worse"]:.0%} and
  equal on the rest.

## Did validation predict test?

{val_test_table(val, res)}

Yes: every step keeps its sign and roughly its size. The largest shrinkage is in a secondary
metric, the last step's MRR@10 Exact gain:
{find(val["tests"], "lambdamart", "final", "mrr@10_exact")["delta"]:+.3f} on val,
{find(res["tests"], "lambdamart", "final", "mrr@10_exact")["delta"]:+.3f} on test. That is what
picking the best of several systems on val tends to do, though chance could explain it too.

## What the trained models bought

- **Bi-encoder:** fine-tuning adds {d("dense_base", "dense", "recall@500")} dense Recall@500.
- **Cross-encoder:** fine-tuning adds {d("ce_base", "ce_only", "ndcg@10_judged")} judged-only
  NDCG@10, but costs {d("ce_base", "ce_only")} NDCG@10.
- **The cross-encoder is only useful as a feature.** Sorting by its score alone is worse than L1
  on NDCG@10, {d("lambdamart", "ce_only")}, and on MRR@10 Exact,
  {d("lambdamart", "ce_only", "mrr@10_exact")}. It is still the best at ordering judged products.
- **ESCI Task 1** (rank only the judged products, paper gains 1/0.1/0.01/0, whole list): NDCG
  {t1["ce-minilm"]:.3f} off the shelf, {t1["ce-minilm-lambda"]:.3f} fine-tuned. The ESCI paper
  reports 0.857 for its fine-tuned US cross-encoder. That is a reference point, not a contest: the
  paper used its public test part and product titles only.

## Where NDCG@10 is lost

A perfect ranking scores 1. The funnel loses {total(res):.3f}, which splits exactly into:

{loss_table(val, res)}

- **{before_l2:.0%} of the loss happens before the final ranker.** Better candidates and a better
  500 -> 50 cut have more room than a better reranker, which can recover at most
  {lost["l2_order"]:.3f} from judged products.
- **Missing labels are the largest single part.** {m("final", "unjudged@10"):.0%} of the products in
  the top 10 have no label. Some are bad results and some are good ones. The earlier parts are
  affected too: a labelled product can lose its place to an unjudged one that is just as good.

## By type of query

Compare gains between groups, not levels: the groups differ in how many products were judged
(for example {neg["judged_per_query"]:.0f} per negation query against
{other["judged_per_query"]:.0f} for "other").

{breakdown_table(res, "words")}

{breakdown_table(res, "full_matches")}

{breakdown_table(res, "source")}

- **Very broad queries score lowest, partly for lack of labels.** When 1,000 or more products
  contain every word, NDCG@10 is {broad["ndcg@10 final"]:.3f}, but
  {broad["unjudged@10"]:.0%} of the top 10 is unjudged. The cross-encoder step adds nothing there
  ({broad["final vs lambdamart"]["delta"]:+.3f}).
- **On judged products the weakest groups are** queries that no product matches in full
  ({none["judged final"]:.3f}), negations ({neg["judged final"]:.3f}) and very broad queries
  ({broad["judged final"]:.3f}), leaving out `nlqec`.
- **The gain over BM25F is spread evenly:** {min(gains):+.3f} to {max(gains):+.3f} in every group
  except the {nl["n"]} `nlqec` queries.
- **One- and two-word queries:** the two metrics disagree about the hybrid. It is below BM25F on
  NDCG@10 ({short["ndcg@10 hybrid"]:.3f} vs {short["ndcg@10 bm25"]:.3f}) and well above it on judged
  products ({short["judged hybrid"]:.3f} vs {short["judged bm25"]:.3f}).
- **Long natural-language requests (`nlqec`) barely work:** Recall@500 {nl["recall@500"]:.2f}. There
  are only {nl["n"]} of them, so this is a hint, not a measurement.
- **Negations:** the final order loses {neg["lost"]["l2_order"]:.3f} NDCG@10 against
  {other["lost"]["l2_order"]:.3f} for "other". More judged products per query explain part of that,
  but in four of the six negation queries drawn below, the exclusion is ignored.

Two planned breakdowns could not be done as named. **Head vs tail:** ESCI has no query
frequencies, so the number of products matching every word stands in for it. **Hard subset:** Task 1
already is ESCI's hard part, because its authors filtered out the easy queries. The table by
sampling method replaces it.

## 15 failure cases

Drawn at random with a fixed seed from the queries that lose at least 0.5 NDCG@10 in one place, or
at least 0.3 against BM25F ("regression"). Not cherry-picked. The reasons were written by an AI
model from the result lists, not by a human annotator.

The ranking is at fault in {causes["system"]}, the labels in {causes["labels"]}, and both in
{causes["both"]}. The most common system error is **ignoring an exclusion** ("without", "not").

{failure_section()}

## Latency: one query, p50 / p95 ms

{latency_table(latency)}

200 validation queries on the development Mac (M4 Pro). BM25F, HNSW, features and LightGBM use one
thread; PyTorch uses its default. "GPU" and "CPU" say where the two neural models run. The stages
are timed in separate processes and added up per query, so this is the cost of the work, not a
measured round trip. Re-ranking 25 products instead of 50 cuts the CPU p95 from
{cpu["final"]["p95"]:.0f} to {cpu["final@25"]["p95"]:.0f} ms; on validation that cost
{k25["delta"]:.4f} NDCG@10 (p {k25["p_value"]:.2f}, phase 4 report).

## All test comparisons

{tests_table(res["tests"], [*PRIMARY, *side])}

95% intervals, no correction for the number of tests. With 10,000 resamples the smallest possible
p-value is 0.0001.
"""
    (REPORTS / "phase5_final.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
