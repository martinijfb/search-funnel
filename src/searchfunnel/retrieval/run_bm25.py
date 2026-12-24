"""Write tuned-BM25F runs (depth 1000) for any split, using configs/bm25.json.

Run: uv run python -m searchfunnel.retrieval.run_bm25 train [test]
"""

import json
import sys

from searchfunnel.data.esci import load_queries
from searchfunnel.eval.trec import write_run
from searchfunnel.paths import RUNS
from searchfunnel.retrieval.bm25 import BM25Config, BM25Index
from searchfunnel.retrieval.tune_bm25 import CONFIG_PATH, DEPTH, run_queries


def main(splits: list[str]) -> None:
    index = BM25Index.load()
    cfg = BM25Config(**json.loads(CONFIG_PATH.read_text())["bm25f"])
    for split in splits:
        queries = load_queries(split)
        run, ms = run_queries(index, queries, cfg, DEPTH)
        write_run(run, RUNS / f"bm25__bm25f_tuned__{split}.trec", tag="bm25_bm25f_tuned")
        print(f"{split}: {len(run):,} queries, p50 {sorted(ms)[len(ms) // 2]:.1f} ms")


if __name__ == "__main__":
    main(sys.argv[1:])
