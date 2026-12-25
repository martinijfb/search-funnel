"""Live search API. One endpoint returns the whole funnel for a query (serve/schema.py).

Run: uv run --no-default-groups uvicorn searchfunnel.serve.app:app
SEARCH_CATALOG=demo (default, `make demo-data` first) or full (1.2M products, ~7 GB of memory).
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from searchfunnel.serve.catalog import DEMO, FULL
from searchfunnel.serve.engine import L1_KEEP, SearchEngine
from searchfunnel.serve.schema import SearchResponse

LIVE_RERANK = 25  # nearly as good as 50 at half the cross-encoder's cost (phase 4 report)
WARMUP = ("usb c hub", "red running shoes for women")


@asynccontextmanager
async def lifespan(app: FastAPI):
    name = os.environ.get("SEARCH_CATALOG", "demo")
    app.state.name = name
    app.state.engine = SearchEngine({"demo": DEMO, "full": FULL}[name])
    for q in WARMUP:
        app.state.engine.search(q)
    yield


app = FastAPI(title="Search Funnel", lifespan=lifespan)
app.add_middleware(  # the web app runs on another port
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["GET"],
)


@app.get("/health")
def health(request: Request) -> dict:
    engine = request.app.state.engine
    return {"status": "ok", "catalog": request.app.state.name, "products": len(engine.ids)}


@app.get("/search")
def search(
    request: Request,
    q: str = Query(min_length=1, max_length=300),
    rerank: int = Query(LIVE_RERANK, ge=1, le=L1_KEEP),
) -> SearchResponse:
    return request.app.state.engine.search(q.strip(), rerank=rerank)
