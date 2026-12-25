"""The JSON the static website reads. No result on the site is typed in by hand.

  uv run python -m searchfunnel.export.site_data queries   # runs the engine, full catalog
  uv run python -m searchfunnel.export.site_data tables    # from reports/metrics/*.json
Writes web/public/data/queries/<query_id>.json (serve/schema.py), web/data/*.json and the results
table in README.md.

Queries: the 15 written-up failure cases plus a random sample of test queries, spread over how
common the query's words are and how ESCI sampled it. Not picked by how well they did.
"""

import json
import re
import sys

import numpy as np
import pandas as pd

from searchfunnel.data.esci import load_judgements, load_queries
from searchfunnel.paths import ARTIFACTS, CONFIGS, METRICS, REPORTS, ROOT

PER_QUERY = ARTIFACTS / "final" / "per_query_test.parquet"
QUERIES_OUT = ROOT / "web" / "public" / "data" / "queries"
TABLES_OUT = ROOT / "web" / "data"
SEED = 7
PER_BUCKET = 30  # random queries per "full_matches" bucket
EXTRA = {"negations": 20, "parse_pattern": 10}  # and per sampling method
# Left out of a public page, whatever their scores: queries for adult, drug, weapon or medical
# products or with swearing, found by reading the sample...
EXCLUDED = frozenset(
    {"2374", "5048", "21661", "30353", "33133", "37600", "56951", "73010", "85839", "104886"}
)
# ...and queries that return a product whose title has one of these words
EXPLICIT = re.compile(
    r"\b(fuck\w*|shit\w*|bitch\w*|dildo\w*|didlo\w*|vibrator\w*|vibrartor\w*|penis\w*|cock|anal"
    r"|erotic\w*|orgasm\w*|orgasam\w*|porn\w*|sex (toy|set|doll)s?)\b",
    re.IGNORECASE,
)


def failure_cases() -> list[dict]:
    return json.loads((REPORTS / "failure_cases.json").read_text())["cases"]


def pick_queries(
    per_query: pd.DataFrame, failures: list[str], excluded: set[str] | frozenset[str] = EXCLUDED
) -> list[str]:
    rng = np.random.default_rng(SEED)
    picked = list(failures)
    pools = [
        (per_query["group|full_matches"] == b, PER_BUCKET)
        for b in ("0", "1-9", "10-99", "100-999", "1000+")
    ] + [(per_query["group|source"] == s, n) for s, n in EXTRA.items()]
    for mask, n in pools:
        # Shuffle first, filter after: excluding a query only pulls in the next one
        pool = rng.permutation(sorted(per_query.query_id[mask])).tolist()
        picked += [q for q in pool if q not in excluded and q not in picked][:n]
    return picked


def cmd_queries() -> None:
    from searchfunnel.serve.catalog import FULL
    from searchfunnel.serve.engine import L1_KEEP, SearchEngine

    per_query = pd.read_parquet(PER_QUERY)
    cases = {c["query_id"]: c for c in failure_cases()}
    text = load_queries("test").set_index("query_id")["query"]
    labels = {
        q: dict(zip(g.product_id, g.esci_label, strict=True))
        for q, g in load_judgements("test").groupby("query_id")
    }
    engine = SearchEngine(FULL)
    for q in text.iloc[:10]:
        engine.search(q)  # warm up, so the first saved latencies are ordinary ones
    responses, excluded = {}, set(EXCLUDED)
    while missing := [
        q for q in pick_queries(per_query, list(cases), excluded) if q not in responses
    ]:
        for q in missing:
            res = engine.search(
                text[q], rerank=L1_KEEP, labels=labels[q], query_id=q, source="static"
            )
            responses[q] = res
            if q not in cases and any(EXPLICIT.search(d.title) for d in res.docs):
                excluded.add(q)
    qids = pick_queries(per_query, list(cases), excluded)
    print(f"swapped for their product titles: {[text[q] for q in excluded - EXCLUDED]}")
    QUERIES_OUT.mkdir(parents=True, exist_ok=True)
    for old in QUERIES_OUT.glob("*.json"):
        old.unlink()
    groups = per_query.set_index("query_id")
    index = []
    for q in qids:
        res = responses[q]
        (QUERIES_OUT / f"{q}.json").write_text(res.model_dump_json(exclude_none=False))
        ndcg = {s.name: (s.metrics or {}).get("ndcg@10") for s in res.stages}
        index.append(
            {
                "id": q,
                "query": text[q],
                "words": groups.loc[q, "group|words"],
                "fullMatches": groups.loc[q, "group|full_matches"],
                "source": groups.loc[q, "group|source"],
                "ndcg": ndcg,
                "failure": cases[q]["reason"] if q in cases else None,
            }
        )
    TABLES_OUT.mkdir(parents=True, exist_ok=True)
    (TABLES_OUT / "queries.json").write_text(json.dumps(index, ensure_ascii=False, indent=1))
    size = sum(f.stat().st_size for f in QUERIES_OUT.glob("*.json")) / 1e6
    print(f"{len(index)} queries, {size:.1f} MB")


def metrics(name: str) -> dict:
    return json.loads((METRICS / f"{name}.json").read_text())["results"]


def unjudged_check() -> dict[str, dict[str, float]]:
    """Share of relevant products among the unjudged ones the cross-encoder moved (LLM labels)."""
    check = pd.read_csv(REPORTS / "phase4_unjudged_check.csv")
    check = check[check.human_label.isna()]
    relevant = check.llm_label.isin(["E", "S"]).groupby(check.source)
    return {k: {"n": int(v.size), "relevant": float(v.mean())} for k, v in relevant}


def readme_table(test: dict, latency: dict) -> str:
    names = {
        "bm25": "BM25F",
        "dense": "Dense (fine-tuned bge-small)",
        "hybrid": "Hybrid (both, fused)",
        "pointwise": "+ LightGBM, pointwise",
        "lambdamart": "+ LightGBM, LambdaMART (L1)",
        "final": "+ cross-encoder score (L2)",
    }
    columns = {
        "Recall@500": "recall@500",
        "NDCG@10": "ndcg@10",
        "NDCG@10, judged only": "ndcg@10_judged",
        "MRR@10, Exact": "mrr@10_exact",
    }
    lines = [
        f"| System | {' | '.join(columns)} | p95 ms, CPU |",
        "|:--|" + "--:|" * (len(columns) + 1),
    ]
    for key, name in names.items():
        values = [f"{test['systems'][key][m]['mean']:.3f}" for m in columns.values()]
        ms = f"{latency['systems']['cpu'][key]['p95']:.0f}"
        lines.append(f"| {name} | {' | '.join(values)} | {ms} |")
    return "\n".join(lines)


def update_readme(table: str) -> None:
    readme = ROOT / "README.md"
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    before, rest = readme.read_text().split(start)
    readme.write_text(f"{before}{start}\n{table}\n{end}{rest.split(end)[1]}")


def cmd_tables() -> None:
    stats = json.loads((ROOT / "data" / "processed" / "stats.json").read_text())
    feature = metrics("l2_feature_val")
    ranker = json.loads((CONFIGS / "l2.json").read_text())["ranker"]
    out = {
        "catalog": stats["catalog_products"],
        "judgements": stats["judgements"],
        "queries": stats["queries"],
        "test": metrics("final_test"),
        "val": metrics("final_val"),
        "task1": metrics("task1_test"),
        "latency": metrics("final_latency_val"),
        "depth": {
            "cross_encoder": metrics("l2_depth_val")["depths"],
            "final": {"0": feature["systems"]["l1"]}
            | {k.split("@")[1]: v for k, v in feature["depths"][ranker]["systems"].items()},
        },
        "ablation": metrics("l1_ablation_val"),
        "crossEncoders": metrics("l2_comparison_val")["systems"],
        "l1Training": metrics("l1_comparison_val")["systems"],
        "leakage": metrics("leakage_check"),
        "recall500": {
            "titleOnly": metrics("bm25_title_default_val")["recall@500"]["mean"],
            "bm25f": metrics("bm25_bm25f_tuned_val")["recall@500"]["mean"],
            "hybridAllTrain": metrics("hybrid_bge-small-ft_val")["recall@500"]["mean"],
            "hybridEncoderPart": metrics("hybrid_bge-small-ft60_val")["recall@500"]["mean"],
        },
        "openai": metrics("openai_comparison_test"),
        "unjudgedCheck": unjudged_check(),
        "failures": failure_cases(),
    }
    TABLES_OUT.mkdir(parents=True, exist_ok=True)
    (TABLES_OUT / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    update_readme(readme_table(out["test"], out["latency"]))
    print(f"results.json: {(TABLES_OUT / 'results.json').stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    {"queries": cmd_queries, "tables": cmd_tables}[sys.argv[1]]()
