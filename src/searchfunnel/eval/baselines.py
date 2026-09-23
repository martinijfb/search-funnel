"""Sanity baselines that rerank each query's judged products: random order and oracle.

They are not retrieval systems (they only see judged products). They bound what any
reranker of the judged list can score, and they exercise the harness end to end:
qrels -> run file -> metrics -> significance -> metrics JSON.

Run: uv run python -m searchfunnel.eval.baselines
"""

import numpy as np

from searchfunnel.data.esci import GAINS, load_qrels
from searchfunnel.eval.metrics import evaluate, per_query
from searchfunnel.eval.report import save_metrics
from searchfunnel.eval.significance import paired_bootstrap
from searchfunnel.eval.trec import Qrels, Run, read_run, write_run
from searchfunnel.paths import RUNS

METRICS = ["ndcg@10", "mrr@10", "precision@10", "recall@10"]
SPLIT = "val"


def random_run(qrels: Qrels, seed: int = 0) -> Run:
    rng = np.random.default_rng(seed)
    return {
        q: {d: float(s) for d, s in zip(r, rng.random(len(r)), strict=True)}
        for q, r in qrels.items()
    }


def oracle_run(qrels: Qrels) -> Run:
    return {q: {d: float(g) for d, g in r.items()} for q, r in qrels.items()}


def main() -> None:
    qrels = load_qrels(SPLIT)
    frames = {}
    for name, run in [("random", random_run(qrels)), ("oracle", oracle_run(qrels))]:
        path = RUNS / f"baseline__{name}__{SPLIT}.trec"
        write_run(run, path, tag=name)
        run = read_run(path)  # evaluate what's on disk, so the IO path is tested too
        results = evaluate(qrels, run, METRICS)
        save_metrics(f"baseline_{name}_{SPLIT}", SPLIT, {"system": name, "gains": GAINS}, results)
        frames[name] = per_query(qrels, run, METRICS)
        print(name, {m: round(r["mean"], 4) for m, r in results.items()})

    res = paired_bootstrap(frames["random"]["ndcg@10"], frames["oracle"]["ndcg@10"])
    ci = f"[{res.ci_low:.4f}, {res.ci_high:.4f}]"
    print(f"oracle - random NDCG@10: {res.delta:+.4f} {ci} p={res.p_value:.4f} n={res.n}")


if __name__ == "__main__":
    main()
