"""The search debug response: the contract between the Python pipeline and the web app.

The same shape is produced by the live API (`/search?debug=true`) and by the static
export the Vercel site reads. `scripts/export_schema.py` turns it into JSON Schema,
and the web app generates `web/lib/schema.ts` from that. Change it here only.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

StageName = Literal["bm25", "dense", "hybrid", "l1", "l2"]
EsciLabel = Literal["E", "S", "C", "I"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Stage(Strict):
    name: StageName
    label: str = Field(description="Human-readable name, e.g. 'LightGBM (LambdaMART)'")
    input_count: int
    output_count: int
    latency_ms: float
    metrics: dict[str, float] | None = Field(
        default=None,
        description="Quality of this stage's list when the query is judged: ndcg@10 (unjudged = "
        "irrelevant), ndcg@10_judged, and relevant_kept, the share of relevant products (E or S) "
        "still in the output",
    )


class StagePosition(Strict):
    rank: int | None = Field(
        description="1-based rank at this stage; null if the doc was cut before it"
    )
    score: float | None


class DocTrace(Strict):
    product_id: str
    title: str
    brand: str | None = None
    color: str | None = None
    label: EsciLabel | None = Field(default=None, description="Human judgement; null = unjudged")
    stages: dict[StageName, StagePosition]


class SearchResponse(Strict):
    query: str
    query_id: str | None = Field(default=None, description="ESCI query id when the query is judged")
    source: Literal["static", "live"]
    stages: list[Stage]
    docs: list[DocTrace] = Field(
        description="Every doc L1 kept, in final order, then the relevant products that were lost"
    )
    total_latency_ms: float
    relevant_count: int | None = Field(
        default=None, description="Judged relevant products (E or S) in the catalog"
    )
