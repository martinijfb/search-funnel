"""Write a mock SearchResponse from a real val query so the web app has data before the
pipeline exists. Scores are fake; titles and labels are real. Replaced by export/ later.

Run: uv run python scripts/make_mock_response.py
"""

import numpy as np

from searchfunnel.data.esci import GAINS, load_judgements, load_products, load_qrels, load_queries
from searchfunnel.eval.metrics import per_query
from searchfunnel.paths import ROOT
from searchfunnel.serve.schema import DocTrace, SearchResponse, Stage, StagePosition

rng = np.random.default_rng(0)
queries = load_queries("val")
query = queries[queries["query"].str.split().str.len() >= 3].iloc[0]
judged = load_judgements("val").query("query_id == @query.query_id")
products = load_products(["product_id", "title", "brand", "color"]).set_index("product_id")
docs = judged.join(products, on="product_id")
docs = docs.astype(object).where(docs.notna(), None)  # NaN -> null in JSON

# Fake funnel: noisy scores that get closer to the true gain at each stage.
gain = docs.esci_label.map(GAINS).to_numpy(float)
stage_scores = {
    s: gain + rng.normal(0, noise, len(docs))
    for s, noise in [("hybrid", 2.0), ("l1", 1.2), ("l2", 0.6)]
}
keep = {"hybrid": len(docs), "l1": min(12, len(docs)), "l2": min(10, len(docs))}

positions = {}
alive = np.arange(len(docs))
for stage, scores in stage_scores.items():
    order = alive[np.argsort(-scores[alive])][: keep[stage]]
    for rank, i in enumerate(order, 1):
        positions.setdefault(i, {})[stage] = StagePosition(
            rank=rank, score=round(float(scores[i]), 4)
        )
    alive = order

traces = [
    DocTrace(
        product_id=row.product_id,
        title=row.title,
        brand=row.brand,
        color=row.color,
        label=row.esci_label,
        stages={
            s: positions.get(i, {}).get(s, StagePosition(rank=None, score=None))
            for s in stage_scores
        },
    )
    for i, row in enumerate(docs.itertuples())
]
final = {t.product_id: -t.stages["l2"].rank for t in traces if t.stages["l2"].rank}
metrics = per_query(load_qrels("val"), {query.query_id: final}, ["ndcg@10", "mrr@10"])

response = SearchResponse(
    query=query["query"],
    query_id=query.query_id,
    source="static",
    stages=[
        Stage(
            name="hybrid",
            label="BM25 + dense (RRF) [mock]",
            input_count=1_215_854,
            output_count=keep["hybrid"],
            latency_ms=38.0,
        ),
        Stage(
            name="l1",
            label="LightGBM LambdaMART [mock]",
            input_count=keep["hybrid"],
            output_count=keep["l1"],
            latency_ms=6.5,
        ),
        Stage(
            name="l2",
            label="Cross-encoder [mock]",
            input_count=keep["l1"],
            output_count=keep["l2"],
            latency_ms=120.0,
        ),
    ],
    docs=traces,
    total_latency_ms=164.5,
    metrics=metrics.loc[query.query_id].round(4).to_dict(),
)
out = ROOT / "web" / "public" / "data" / "queries" / "mock.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(response.model_dump_json(indent=2))
print(f"wrote {out}: {response.query!r}, {len(traces)} docs, metrics {response.metrics}")
