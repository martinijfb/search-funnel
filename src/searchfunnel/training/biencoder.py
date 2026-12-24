"""Fine-tune the bi-encoder (bge-small) on ESCI train queries.

Loss: MultipleNegativesRankingLoss (InfoNCE). For each (query, positive, hard negative)
triplet, the positive has to beat the hard negative *and* every other doc in the batch.
The "Cached" variant (GradCache, Gao et al. 2021) gives the in-batch negatives of a
128-triplet batch with the memory of MINI_BATCH: plain MNRL at 128 needed >10.6 GB on MPS.

Training data (train split only; val is for model selection, test is untouched):
- positives: Exact and Substitute products (E first), at most MAX_POS per query
- hard negatives, per query, in order of preference:
  1. judged Irrelevant / Complement products (labelled, so certainly not relevant)
  2. BM25-mined: unjudged products at BM25 ranks MINE_FROM..MINE_TO. Unjudged is not the
     same as irrelevant, so drop any candidate the *base* model scores above
     FN_MARGIN x sim(query, positive): it may be an unlabelled relevant product
     (false negative), and training against it would teach the wrong thing.

Run: uv run python -m searchfunnel.training.biencoder [encoder|all]
- encoder (default): the 60% "encoder" part of train -> artifacts/models/bge-small-ft60.
  This is the model the funnel uses; the other 40% stays unseen for LTR training.
- all: every train query -> artifacts/models/bge-small-ft (the Phase 2 result).
"""

import random
import sys
import time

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
from searchfunnel.eval.trec import ranked, read_run
from searchfunnel.paths import ARTIFACTS, RUNS
from searchfunnel.retrieval.dense import DENSE_DIR, MODELS, doc_texts, encode, load_model

BASE = "bge-small"
OUT_KEY = {"encoder": f"{BASE}-ft60", "all": f"{BASE}-ft"}
SEED = 42
MAX_POS = 4
MINE_FROM, MINE_TO = 20, 200
FN_MARGIN = 0.95
BATCH = 128
MINI_BATCH = 32
EPOCHS = 1
LR = 3e-5


def build_triplets(part: str) -> pd.DataFrame:
    rng = random.Random(SEED)
    spec = MODELS[BASE]
    queries = load_queries("train") if part == "all" else load_train_part(part)
    queries = queries.set_index("query_id")["query"]
    judgements = load_judgements("train")
    judgements = judgements[judgements.query_id.isin(queries.index)]
    products = load_products(["product_id", "title", "brand", "color", "bullets"])
    row_of = pd.Series(np.arange(len(products)), index=products.product_id)
    texts = doc_texts(products)

    # Base-model embeddings of the catalog (already computed for Phase 2) for FN filtering
    cat_emb = np.load(DENSE_DIR / BASE / "emb.f16.npy")
    model = load_model(BASE)
    q_emb = dict(
        zip(queries.index, encode(model, queries.tolist(), spec.query_prefix), strict=True)
    )

    bm25 = read_run(RUNS / "bm25__bm25f_tuned__train.trec")
    order = {"E": 0, "S": 1}
    rows, stats = [], {"judged_neg": 0, "mined_neg": 0, "no_neg": 0, "mined_dropped_fn": 0}
    for qid, group in judgements.groupby("query_id"):
        pos = group[group.esci_label.isin(["E", "S"])]
        pos = pos.sort_values("esci_label", key=lambda s: s.map(order)).head(MAX_POS)
        if pos.empty:
            continue
        judged = set(group.product_id)
        judged_neg = group.product_id[group.esci_label.isin(["I", "C"])].tolist()
        qe = q_emb[qid]

        mined = [d for d in ranked(bm25.get(qid, {}))[MINE_FROM:MINE_TO] if d not in judged]
        for p in pos.product_id:
            pos_sim = float(cat_emb[row_of[p]].astype(np.float32) @ qe)
            if judged_neg:
                neg = rng.choice(judged_neg)
                stats["judged_neg"] += 1
            else:
                ok = [
                    d
                    for d in rng.sample(mined, min(10, len(mined)))
                    if float(cat_emb[row_of[d]].astype(np.float32) @ qe) < FN_MARGIN * pos_sim
                ]
                stats["mined_dropped_fn"] += min(10, len(mined)) - len(ok)
                if not ok:
                    stats["no_neg"] += 1
                    continue
                neg = ok[0]
                stats["mined_neg"] += 1
            rows.append(
                {
                    "anchor": spec.query_prefix + queries[qid],
                    "positive": texts[row_of[p]],
                    "negative": texts[row_of[neg]],
                }
            )
    print(f"triplets {len(rows):,} from {judgements.query_id.nunique():,} queries; {stats}")
    return pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)


def dev_evaluator(n_queries: int = 500, n_distractors: int = 50_000):
    """Quick Recall@100 on a val subset + distractors, to watch training. Not the final eval."""
    from sentence_transformers.sentence_transformer.evaluation import (
        InformationRetrievalEvaluator,
    )

    spec = MODELS[BASE]
    queries = load_queries("val").sample(n_queries, random_state=SEED)
    qrels = load_qrels("val")
    products = load_products(["product_id", "title", "brand", "color", "bullets"])
    judged = {d for q in queries.query_id for d in qrels[q]}
    corpus = pd.concat(
        [
            products[products.product_id.isin(judged)],
            products[~products.product_id.isin(judged)].sample(n_distractors, random_state=SEED),
        ]
    )
    return InformationRetrievalEvaluator(
        queries=dict(zip(queries.query_id, spec.query_prefix + queries["query"], strict=True)),
        corpus=dict(zip(corpus.product_id, doc_texts(corpus), strict=True)),
        relevant_docs={q: {d for d, g in qrels[q].items() if g >= 2} for q in queries.query_id},
        accuracy_at_k=[10],
        precision_recall_at_k=[100],
        mrr_at_k=[10],
        ndcg_at_k=[10],
        map_at_k=[100],
        batch_size=256,
        show_progress_bar=False,
        name="val-dev",
    )


def main(part: str = "encoder") -> None:
    out_key = OUT_KEY[part]
    from transformers import TrainerCallback

    class FreeMPSCache(TrainerCallback):
        """Release cached MPS blocks after each eval (encoding 90k docs leaves a big cache)."""

        def on_evaluate(self, args, state, control, **kwargs):
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.sentence_transformer import losses
    from sentence_transformers.sentence_transformer.training_args import BatchSamplers

    triplets = build_triplets(part)
    model = load_model(BASE, attn_implementation="eager")
    evaluator = dev_evaluator()
    before = evaluator(model)
    torch.mps.empty_cache()
    print(
        "dev before:",
        {k: round(v, 4) for k, v in before.items() if "recall@100" in k or "ndcg" in k},
    )

    args = SentenceTransformerTrainingArguments(
        output_dir=str(ARTIFACTS / "checkpoints" / out_key),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH,
        learning_rate=LR,
        warmup_steps=0.1,  # float = fraction of total steps
        # a duplicate text in a batch would act as a false in-batch negative
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy="steps",
        eval_steps=200,  # each one encodes ~60k docs; only a monitor, nothing is selected on it
        logging_steps=25,
        save_strategy="no",
        seed=SEED,
        report_to="none",
        dataloader_drop_last=True,
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_pandas(triplets),
        loss=losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=MINI_BATCH),
        evaluator=evaluator,
        callbacks=[FreeMPSCache()],
    )
    t0 = time.time()
    trainer.train()
    print(f"trained in {(time.time() - t0) / 60:.1f} min")
    after = evaluator(model)
    print(
        "dev after:", {k: round(v, 4) for k, v in after.items() if "recall@100" in k or "ndcg" in k}
    )
    out = ARTIFACTS / "models" / out_key
    model.save(str(out))
    print(f"saved {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
