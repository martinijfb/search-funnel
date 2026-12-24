"""Which feature groups matter: drop one group, retrain, compare on val. Plus SHAP.

Run: uv run python -m searchfunnel.ranking.ablate <system>   e.g. lambdamart_zero
Writes reports/metrics/l1_ablation_val.json and prints the tables for the report.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from searchfunnel.data.esci import load_qrels
from searchfunnel.eval.report import save_metrics
from searchfunnel.eval.significance import paired_bootstrap
from searchfunnel.features.extract import FEATURE_GROUPS, FEATURES
from searchfunnel.ranking.ltr import load_table, rank, train
from searchfunnel.ranking.train_ltr import SYSTEMS, query_scores

JOBS = 4


def run_without(args: tuple[str, str | None]) -> tuple[str, pd.DataFrame, pd.Series | None]:
    system, group = args
    features = [f for f in FEATURES if FEATURE_GROUPS[f] != group]
    val = load_table("val")
    model = train(
        load_table("ltr"), *SYSTEMS[system], features, num_threads=max(1, os.cpu_count() // JOBS)
    )
    shap = None
    if group is None:
        sample = val.sample(50_000, random_state=0)
        contrib = model.predict(sample[features], pred_contrib=True)[:, :-1]
        shap = pd.Series(np.abs(contrib).mean(0), index=features).sort_values(ascending=False)
    return group or "none", query_scores(load_qrels("val"), rank(model, val)), shap


def main(system: str) -> None:
    groups = [None, *dict.fromkeys(FEATURE_GROUPS.values())]
    with ProcessPoolExecutor(JOBS) as pool:
        results = list(pool.map(run_without, [(system, g) for g in groups]))
    full, shap = results[0][1], results[0][2]
    rows = []
    for name, scores, _ in results[1:]:
        for metric in scores:
            r = paired_bootstrap(full[metric], scores[metric])
            rows.append({"dropped": name, "metric": metric, **vars(r)})
    table = pd.DataFrame(rows)
    save_metrics(
        "l1_ablation_val",
        "val",
        {"stage": "l1", "system": system},
        {"full": full.mean().to_dict(), "drop": rows, "mean_abs_shap": shap.to_dict()},
    )
    print("full model", full.mean().round(4).to_dict())
    print(table.pivot(index="dropped", columns="metric", values="delta").round(4).to_markdown())
    print(table.pivot(index="dropped", columns="metric", values="p_value").round(4).to_markdown())
    print((shap / shap.sum()).round(3).to_markdown())


if __name__ == "__main__":
    main(*sys.argv[1:])
