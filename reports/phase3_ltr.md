# Phase 3: features and learning to rank (L1, 500 -> 50)

Split: val (2,089 queries). Gains E/S/C/I = 3/2/1/0; relevant = Exact or Substitute. Every
system re-orders the same 500 hybrid candidates (BM25F + `bge-small-ft60`, RRF), so all rows
have the same Recall@500. `ndcg@10` counts unjudged products as irrelevant; `ndcg@10_judged`
drops them first. Trained on the 7,429 "ltr" train queries (see phase3_leakage.md).

## Systems

|                   |   ndcg@10 |   ndcg@50 |   mrr@10 |   recall@50 |   unjudged@10 |   ndcg@10_judged |   mrr@10_exact |
|:------------------|----------:|----------:|---------:|------------:|--------------:|-----------------:|---------------:|
| hybrid            |    0.319  |    0.3716 |   0.5433 |      0.4013 |        0.6877 |           0.7285 |         0.4743 |
| pointwise_judged  |    0.3155 |    0.351  |   0.5495 |      0.3593 |        0.7099 |           0.7362 |         0.4866 |
| pointwise_zero    |    0.3513 |    0.4052 |   0.578  |      0.4327 |        0.6501 |           0.7291 |         0.5088 |
| lambdamart_judged |    0.3204 |    0.3586 |   0.5558 |      0.3672 |        0.7023 |           0.7363 |         0.4941 |
| lambdamart_zero   |    0.3588 |    0.4119 |   0.5881 |      0.4371 |        0.6439 |           0.7299 |         0.5192 |

`_judged` trains on judged candidates only; `_zero` trains on all candidates with unjudged = 0.

## Significance (paired bootstrap)

| comparison                        | ndcg@10                             | ndcg@10_judged                      | recall@50                           |
|:----------------------------------|:------------------------------------|:------------------------------------|:------------------------------------|
| lambdamart_judged vs hybrid       | +0.0014 [-0.0040, +0.0071] p=0.6182 | +0.0079 [+0.0052, +0.0106] p=0.0001 | -0.0341 [-0.0397, -0.0283] p=0.0001 |
| lambdamart_zero vs hybrid         | +0.0398 [+0.0344, +0.0453] p=0.0001 | +0.0015 [-0.0008, +0.0038] p=0.2147 | +0.0358 [+0.0306, +0.0412] p=0.0001 |
| lambdamart_zero vs pointwise_zero | +0.0075 [+0.0047, +0.0103] p=0.0001 | +0.0008 [-0.0007, +0.0023] p=0.2841 | +0.0044 [+0.0015, +0.0075] p=0.0040 |
| pointwise_judged vs hybrid        | -0.0035 [-0.0094, +0.0025] p=0.2523 | +0.0077 [+0.0046, +0.0109] p=0.0001 | -0.0421 [-0.0481, -0.0360] p=0.0001 |
| pointwise_zero vs hybrid          | +0.0323 [+0.0274, +0.0374] p=0.0001 | +0.0007 [-0.0014, +0.0028] p=0.5265 | +0.0314 [+0.0267, +0.0361] p=0.0001 |

## Reading this

- **Unjudged candidates matter more than the loss function.** Only about 3% of candidates are
  judged. Trained on those alone, both models lose relevant products from the top 50: they
  never saw the ordinary junk that fills a real list.
- **Chosen L1: `lambdamart_zero`.** Best Recall@50, which is this stage's job.
- **Limit of the result.** On judged products only, NDCG@10 barely moves. L1 is good at
  separating plausible products from junk, not at ordering Exact above Substitute above
  Irrelevant. That is left to the cross-encoder. Part of the `ndcg@10` gain may also be the
  model learning which products tend to get judged, since unjudged counts as 0 in both
  training and that metric.

## Ablation: drop one feature group and retrain (change vs the full 30-feature model)

| dropped     | ndcg@10           | ndcg@10_judged    | recall@50         |
|:------------|:------------------|:------------------|:------------------|
| bm25        | +0.0024 (p=0.028) | +0.0003 (p=0.658) | +0.0004 (p=0.662) |
| brand_color | +0.0008 (p=0.390) | -0.0002 (p=0.768) | -0.0002 (p=0.850) |
| coverage    | -0.0070 (p=0.000) | -0.0011 (p=0.174) | -0.0055 (p=0.000) |
| dense       | -0.0030 (p=0.006) | -0.0022 (p=0.001) | -0.0036 (p=0.003) |
| doc         | -0.0007 (p=0.508) | -0.0008 (p=0.141) | -0.0022 (p=0.048) |
| numbers     | +0.0006 (p=0.581) | -0.0014 (p=0.012) | -0.0019 (p=0.084) |
| phrase      | +0.0001 (p=0.924) | -0.0008 (p=0.204) | -0.0008 (p=0.410) |
| query       | +0.0011 (p=0.294) | -0.0007 (p=0.209) | +0.0005 (p=0.653) |
| ranks       | +0.0025 (p=0.073) | -0.0014 (p=0.059) | -0.0003 (p=0.817) |

27 tests without multiple-comparison correction, so read p-values near
0.05 as noise. Groups overlap a lot (BM25 scores, ranks and coverage share information), so a
small drop means "replaceable", not "useless".

Groups: **bm25** bm25f, bm25_title, bm25_brand, bm25_color, bm25_bullets, bm25_description; **dense** cosine; **ranks** bm25_rank, dense_rank, rrf; **coverage** cov_title, cov_any, idf_cov_title, idf_cov_any, missing_idf_title; **phrase** phrase_title, bigram_title; **brand_color** brand_match, brand_conflict, color_match, color_conflict; **numbers** number_cov_title; **query** q_len, q_idf_mean, q_idf_max, q_negation, q_has_brand; **doc** title_len, bullets_len, description_len

## Top features by SHAP

|                   |   share of mean abs SHAP |
|:------------------|-------------------------:|
| cosine            |                    0.246 |
| idf_cov_any       |                    0.148 |
| rrf               |                    0.126 |
| cov_any           |                    0.08  |
| description_len   |                    0.055 |
| bigram_title      |                    0.032 |
| bm25_rank         |                    0.03  |
| q_idf_max         |                    0.028 |
| q_idf_mean        |                    0.024 |
| missing_idf_title |                    0.023 |
| dense_rank        |                    0.021 |
| bm25f             |                    0.019 |

## Latency (one query, 500 candidates, one thread, embeddings in memory)

|          |   p50 |   p95 |
|:---------|------:|------:|
| features |   5   |   6.9 |
| scoring  |   4.8 |   5.3 |
| total    |   9.8 |  11.7 |

ms, on the development Mac. Retrieval time is separate (phase1 and phase2 reports).
