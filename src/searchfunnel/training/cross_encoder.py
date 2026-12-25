"""Fine-tune a cross-encoder on ESCI graded labels.

Queries: the 60% "encoder" part of train, so its scores stay honest on the ltr part (where
they become a LightGBM feature) and on val.

Recipes (the point is to compare them):
- bce:       pointwise on judged pairs. Target = (2^gain - 1) / 7, the DCG gain scaled to
             0..1, so the sigmoid of the score estimates expected gain, and sorting by
             expected gain is what maximises expected DCG.
- lambda:    listwise LambdaLoss (NDCG-Loss2++) on the same judged pairs, one list per query.
- bce-top50: only products from L1's top 50, the lists L2 really sees: the judged ones plus
             UNJUDGED_PER_QUERY unjudged ones as gain 0 (some of which are relevant).
- bce-mixed: a recipe that failed, kept for the write-up. All judged pairs plus the unjudged
             ones above. Judged products come from anywhere and the added zeros only from
             L1's best 50, so being a strong match predicts label 0 and the signal inverts.

Run: uv run python -m searchfunnel.training.cross_encoder <base key> <recipe> [epochs]
Writes artifacts/models/<base key>-<recipe>, e.g. ce-minilm-bce.
"""

import sys
import time

import numpy as np
import pandas as pd
import torch

from searchfunnel.data.esci import GAINS, load_judgements, load_train_part
from searchfunnel.paths import ARTIFACTS, LTR
from searchfunnel.ranking.cross_encoder import MAX_LENGTH, model_path, product_texts
from searchfunnel.retrieval.dense import device

RECIPES = ("bce", "lambda", "bce-top50", "bce-mixed")
SEED = 42
LR = 2e-5
PAIRS_PER_BATCH = 64
# Lists have one fixed size. PyTorch caches a compiled graph per tensor shape on MPS, and lists
# of 8 to 40 products at every text length made thousands: 6.4 GB of cache, out of memory.
LIST_SIZE = 16  # the median query has 16 judged products; longer ones are cut into several lists
LISTS_PER_BATCH = PAIRS_PER_BATCH // LIST_SIZE
UNJUDGED_PER_QUERY = 10
MAX_GAIN = 2 ** max(GAINS.values()) - 1


def training_pairs(recipe: str, sample: int | None = None) -> pd.DataFrame:
    """query_id, query, product_id, gain. `sample` keeps only that many queries (tests)."""
    queries = load_train_part("encoder")
    if sample:
        queries = queries.sample(sample, random_state=SEED)
    judged = load_judgements("train")
    judged = judged[judged.query_id.isin(queries.query_id)]
    pairs = judged[["query_id", "product_id"]].assign(gain=judged.esci_label.map(GAINS))
    if recipe in ("bce-top50", "bce-mixed"):
        top = pd.read_parquet(LTR / "l1_top_encoder.parquet")
        top = top[top.query_id.isin(queries.query_id) & (top.l1_rank <= 50)]
        if recipe == "bce-top50":
            pairs = top.loc[top.gain.notna(), ["query_id", "product_id", "gain"]]
        unjudged = top[top.gain.isna()].sample(frac=1, random_state=SEED)
        extra = unjudged.groupby("query_id").head(UNJUDGED_PER_QUERY)
        pairs = pd.concat([pairs, extra[["query_id", "product_id"]].assign(gain=0)])
        pairs["gain"] = pairs.gain.astype(int)
    assert not pairs.duplicated(["query_id", "product_id"]).any()
    pairs = pairs.merge(queries[["query_id", "query"]], on="query_id")
    return pairs.sample(frac=1, random_state=SEED).reset_index(drop=True)


def to_dataset(pairs: pd.DataFrame, recipe: str):
    from datasets import Dataset

    texts = product_texts(pairs.product_id)
    pairs = pairs.assign(doc=texts[pairs.product_id].to_numpy())
    if recipe != "lambda":
        label = (np.exp2(pairs.gain) - 1) / MAX_GAIN
        return Dataset.from_dict(
            {"query": pairs["query"], "doc": pairs.doc, "label": label.astype("float32")}
        )
    part = pairs.groupby("query_id").cumcount() // LIST_SIZE
    lists = pairs.groupby(["query_id", part])
    lists = lists.agg(query=("query", "first"), docs=("doc", list), labels=("gain", list))
    lists = lists[lists.docs.str.len() == LIST_SIZE]
    print(
        f"{len(lists):,} lists, {len(lists) * LIST_SIZE / len(pairs):.1%} of the pairs", flush=True
    )
    return Dataset.from_pandas(lists.sample(frac=1, random_state=SEED), preserve_index=False)


def load_trainable(key: str):
    from sentence_transformers import CrossEncoder

    # MPS's fused attention rejects attention dropout. Hidden dropout stays on.
    return CrossEncoder(
        model_path(key),
        max_length=MAX_LENGTH,
        device=device(),
        activation_fn=torch.nn.Identity(),
        config_kwargs={"attention_probs_dropout_prob": 0.0},
    )


def main(base: str, recipe: str, epochs: str = "1", max_steps: int = -1, save: bool = True):
    assert recipe in RECIPES
    from sentence_transformers.cross_encoder import (
        CrossEncoderTrainer,
        CrossEncoderTrainingArguments,
        losses,
    )
    from transformers import TrainerCallback

    class FreeMPSCache(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step % 500 == 0 and torch.backends.mps.is_available():
                torch.mps.empty_cache()

    pairs = training_pairs(recipe)
    name = f"{base}-{recipe}" + (f"-e{epochs}" if epochs != "1" else "")
    print(f"{name}: {len(pairs):,} pairs, {pairs.query_id.nunique():,} queries, gains ", end="")
    print(pairs.gain.value_counts(normalize=True).sort_index().round(3).to_dict(), flush=True)

    model = load_trainable(base)
    if recipe == "lambda":
        loss = losses.LambdaLoss(model, mini_batch_size=PAIRS_PER_BATCH)
    else:
        loss = losses.BinaryCrossEntropyLoss(model)
    args = CrossEncoderTrainingArguments(
        output_dir=str(ARTIFACTS / "checkpoints" / name),
        num_train_epochs=float(epochs),
        max_steps=max_steps,
        per_device_train_batch_size=LISTS_PER_BATCH if recipe == "lambda" else PAIRS_PER_BATCH,
        learning_rate=LR,
        warmup_steps=0.1,  # float = fraction of total steps
        logging_steps=100,
        save_strategy="no",
        seed=SEED,
        report_to="none",
        dataloader_drop_last=True,
        disable_tqdm=True,
    )
    trainer = CrossEncoderTrainer(
        model=model,
        args=args,
        train_dataset=to_dataset(pairs, recipe),
        loss=loss,
        callbacks=[FreeMPSCache()],
    )
    t0 = time.time()
    out = trainer.train()
    minutes = (time.time() - t0) / 60
    print(f"trained {out.global_step} steps in {minutes:.1f} min, loss {out.training_loss:.4f}")
    if save:
        path = ARTIFACTS / "models" / name
        model.save_pretrained(str(path))
        print(f"saved {path}", flush=True)
    return model


if __name__ == "__main__":
    main(*sys.argv[1:4])
