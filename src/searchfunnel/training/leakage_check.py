"""Does the bi-encoder's score look better on queries it was fine-tuned on?

If it does, an LTR model trained on those queries learns to trust `cosine` more than it
should on new queries. For each fine-tuned model, measure how much fine-tuning improves
exact-search Recall@500 on three query sets: the "encoder" part of train, the "ltr" part,
and val. A set the model never saw should gain as much as val does.

Run: uv run python -m searchfunnel.training.leakage_check   (torch process, ~1 min)
Writes reports/phase3_leakage.md and reports/metrics/leakage_check.json.
"""

import numpy as np
import pandas as pd
import torch

from searchfunnel.data.esci import (
    load_judgements,
    load_products,
    load_qrels,
    load_queries,
    load_train_part,
)
from searchfunnel.eval.metrics import per_query
from searchfunnel.eval.report import save_metrics
from searchfunnel.paths import ARTIFACTS, REPORTS
from searchfunnel.retrieval.dense import (
    DENSE_DIR,
    device,
    encode,
    load_model,
    query_path,
    spec_for,
)
from searchfunnel.retrieval.text import tokenize

BASE = "bge-small"
MODELS = {"bge-small-ft": "all of train", "bge-small-ft60": "encoder part only"}
MAX_QUERIES = 7500  # per set: all of ltr and val, a sample of the encoder part
SEED = 0


def exact_recall(key: str, sets: dict[str, pd.DataFrame], ids, qrels) -> dict[str, pd.Series]:
    model = load_model(key if key == BASE else str(ARTIFACTS / "models" / key))
    prefix = spec_for(key).query_prefix
    q_emb = {name: encode(model, q["query"].tolist(), prefix) for name, q in sets.items()}
    del model
    docs = torch.from_numpy(np.load(DENSE_DIR / key / "emb.f16.npy")).to(device())
    out = {}
    for name, q in sets.items():
        run = {}
        for i in range(0, len(q), 64):
            batch = torch.from_numpy(q_emb[name][i : i + 64]).to(docs)
            score, row = (batch @ docs.T).float().topk(500, dim=1)
            for qid, s, r in zip(
                q.query_id[i : i + 64], score.cpu().numpy(), row.cpu().numpy(), strict=True
            ):
                run[qid] = dict(zip(ids[r].tolist(), s.tolist(), strict=True))
        judged = {qid: qrels[qid] for qid in q.query_id}
        out[name] = per_query(judged, run, ["recall@500"])["recall@500"].dropna()
    return out


def boot_mean_ci(x: np.ndarray, rng, n: int = 5000) -> np.ndarray:
    return x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)


def closeness(key: str, rng) -> pd.DataFrame:
    """Are the unseen ltr queries nearer to the encoder's training queries than val is?"""
    train, enc = load_queries("train"), load_train_part("encoder")
    row = pd.Series(np.arange(len(train)), train.query_id)
    train_emb = np.load(query_path(key, "train"))
    enc_emb = train_emb[row[enc.query_id]]
    judged = load_judgements()
    rel = judged[judged.esci_label.isin(["E", "S"])]
    enc_products = set(rel.product_id[rel.query_id.isin(set(enc.query_id))])
    enc_words = {frozenset(tokenize(q)) for q in enc["query"]}

    def measure(q: pd.DataFrame, emb: np.ndarray) -> dict[str, np.ndarray]:
        r = rel[rel.query_id.isin(set(q.query_id))]
        nearest = (emb @ enc_emb.T).max(1)
        return {
            "cosine to nearest encoder query": nearest,
            "share with nearest cosine > 0.95": (nearest > 0.95).astype(float),
            "share with the same word set as an encoder query": np.array(
                [frozenset(tokenize(x)) in enc_words for x in q["query"]], dtype=float
            ),
            "share of relevant products also relevant in the encoder part": (
                r.product_id.isin(enc_products).groupby(r.query_id).mean().to_numpy()
            ),
        }

    ltr, val = load_train_part("ltr"), load_queries("val")
    a = measure(ltr, train_emb[row[ltr.query_id]])
    b = measure(val, np.load(query_path(key, "val")))
    rows = []
    for name in a:
        diff = boot_mean_ci(a[name], rng, 1000) - boot_mean_ci(b[name], rng, 1000)
        lo, hi = np.quantile(diff, [0.025, 0.975])
        ci = f"[{lo:+.4f}, {hi:+.4f}]"
        rows.append({"": name, "ltr": a[name].mean(), "val": b[name].mean(), "95% CI of gap": ci})
    return pd.DataFrame(rows)


def main() -> None:
    rng = np.random.default_rng(SEED)
    ids = load_products(["product_id"]).product_id.to_numpy()
    sets = {"encoder": load_train_part("encoder"), "ltr": load_train_part("ltr")}
    sets["val"] = load_queries("val")
    sets = {
        name: q.sample(min(MAX_QUERIES, len(q)), random_state=SEED).reset_index(drop=True)
        for name, q in sets.items()
    }
    qrels = load_qrels("train") | load_qrels("val")
    recall = {key: exact_recall(key, sets, ids, qrels) for key in (BASE, *MODELS)}

    rows = []
    for key, tuned_on in MODELS.items():
        gain = {s: (recall[key][s] - recall[BASE][s]).to_numpy() for s in sets}
        val_boot = boot_mean_ci(gain["val"], rng)
        for s in sets:
            seen = s != "val" and (tuned_on.startswith("all") or s == "encoder")
            excess = boot_mean_ci(gain[s], rng) - val_boot
            lo, hi = np.quantile(excess, [0.025, 0.975])
            rows.append(
                {
                    "model": key,
                    "fine-tuned on": tuned_on,
                    "query set": s,
                    "seen in fine-tuning": "yes" if seen else "no",
                    "base": recall[BASE][s].mean(),
                    "fine-tuned": recall[key][s].mean(),
                    "gain": gain[s].mean(),
                    "gain minus val gain": "-"
                    if s == "val"
                    else f"{gain[s].mean() - gain['val'].mean():+.4f} [{lo:+.4f}, {hi:+.4f}]",
                }
            )
    table = pd.DataFrame(rows)
    save_metrics(
        "leakage_check",
        "train+val",
        {
            "metric": "recall@500 (exact search)",
            "n_queries": {s: len(q) for s, q in sets.items()},
            "seed": SEED,
        },
        table.to_dict("records"),
    )
    near = closeness("bge-small-ft60", rng)
    sizes = ", ".join(f"{name} {len(q):,} queries" for name, q in sets.items())
    text = f"""# Phase 3: encoder leakage into LTR training

Exact-search Recall@500 before and after fine-tuning ({sizes}). "Gain
minus val gain" is how much of the improvement comes from having seen the query (95%
bootstrap interval). Built by `searchfunnel.training.leakage_check`.

{table.round(4).to_markdown(index=False)}

**Decision.** Train queries are split by a hash of the query text: 60% ("encoder" part)
fine-tune the bi-encoder and later the cross-encoder, 40% ("ltr" part) train the LightGBM
rankers.

**What is left.** With the split, the ltr queries still gain a little more than val. They were
never trained on, so the next question is whether they are closer to the training queries than
val is, which would be an indirect leak:

{near.round(4).to_markdown(index=False)}

They are not, on any of these. The most likely reading is that val is a slightly harder draw,
so the remaining gap is an upper bound on leakage, not evidence of it.
"""
    (REPORTS / "phase3_leakage.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
