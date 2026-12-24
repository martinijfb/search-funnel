# Phase 2: bi-encoder fine-tuning (bge-small-en-v1.5 on ESCI)

Code: `src/searchfunnel/training/biencoder.py`. Train split only; val used to watch training.

## Data

- 69,931 (query, positive, hard negative) triplets from 18,799 train queries
- Positives: Exact then Substitute, at most 4 per query
- Hard negatives: judged Irrelevant/Complement when the query has one (49,116), else
  BM25-mined unjudged products from ranks 20-200 (20,815)
- False-negative filter on mined negatives: dropped 111,327 candidates that the base model
  scored above 0.95 x sim(query, positive) (likely unlabelled relevant products);
  3,985 positives had no usable negative and were skipped

## Setup

CachedMultipleNegativesRankingLoss (GradCache), batch 128 (mini-batch 32), lr 3e-5,
10% warmup, 1 epoch (546 steps, 32 min on M4 MPS), no-duplicates batch sampler, eager attention.
Plain MNRL at batch 128 needed >10.6 GB of MPS memory; GradCache peaked at 4.8 GB.

## Dev monitor (500 val queries, their judged products + 50k random distractors)

| step | Recall@100 | NDCG@10 |
|---:|---:|---:|
| 0 (base) | 0.7288 | 0.5490 |
| 100 | 0.7545 | |
| 200 | 0.7619 | |
| 300 | 0.7663 | |
| 400 | 0.7671 | |
| 500 | 0.7683 | |
| 546 (final) | 0.7682 | 0.5913 |

Gains flatten after ~300 steps; a second epoch is unlikely to help much.

## Full-catalog result (val, 1.2M products; see phase2_dense.md)

| | Recall@500 | NDCG@10 |
|---|---:|---:|
| bge-small (base) | 0.6192 | 0.2764 |
| bge-small fine-tuned | 0.6545 | 0.2943 |
| delta (paired bootstrap) | +0.0354 [+0.0283, +0.0425] | +0.0178 [+0.0113, +0.0242] |
