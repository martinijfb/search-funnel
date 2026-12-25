# Phase 4: cross-encoder reranking (L2, 50 -> 10)

Split: val (2,089 queries). Gains E/S/C/I = 3/2/1/0. Every system re-orders L1's top
50 and keeps L1's order below that. `ndcg@10` counts unjudged
products as irrelevant; `ndcg@10_judged` drops them first; `mrr@10_exact` looks for the first
Exact product.
`task1_ndcg` is the ESCI paper's setting: rank only the judged products (paper gains
1/0.1/0.01/0, whole list), with no retrieval involved. `oracle` is the best possible order of
the same 50 products. Fine-tuned models saw only the "encoder" 60% of train queries.

## Reading this

- **Chosen L2: `lgbm_ce_zero`**, LightGBM with the cross-encoder score as an extra feature. It is
  the only system significantly better than L1 on all three tested metrics. The cross-encoder
  alone orders judged products better still, so on `ndcg@10_judged` alone it would have been the
  pick. Only the `ce-minilm-lambda` score was tried as a feature.
- **25 candidates are nearly as good as 50** for `lgbm_ce_zero`, at half the cross-encoder's cost. 50
  stays the setting for the results tables; 25 is the better choice for a live demo on a CPU.
- **Off the shelf, neither reranker beats L1.** They were trained on web passages. The larger
  one is about 6x slower and no better, so it was not fine-tuned.
- **Fine-tuning helps ordering.** `ce-minilm-lambda` (listwise LambdaLoss) was chosen on
  `ndcg@10_judged`, a rule set before its result was known. Its lead over pointwise `bce` is
  within noise on that metric.
- **The two NDCGs disagree about the cross-encoder** because it moves more unjudged products
  into the top 10, and `ndcg@10` scores those as irrelevant. See the blind check below. The same
  effect can flatter `lgbm_ce_zero`: it trains with unjudged = 0, so part of its `ndcg@10` gain may be
  learning which products tend to get judged.
- **Six cross-encoders and two LightGBM variants were compared on val**, so the winner's margin
  is slightly optimistic. The test split has not been used; Phase 5 reports it.

### What didn't work: zeros from a different source than the positives (`ce-minilm-bce-mixed`)

It trains on every judged pair plus unjudged products from L1's top 50 as gain 0. Judged products
come from anywhere, the zeros only from L1's best 50, so in that data being a strong match
predicts label 0: mean gain is 1.02 inside L1's top 50 and 1.86 outside, while judged pairs alone
give 2.34 and 1.86. `ce-minilm-bce-top50` takes every pair from L1's top 50 and recovers.

### Are the unjudged products it promotes any good?

Unjudged products that `ce-minilm-bce` pulled into the top 10 or pushed out of it, one per query,
shuffled with human-labelled controls and labelled without seeing the source:

| group                |   products | relevant (E or S)   |
|:---------------------|-----------:|:--------------------|
| pulled into top 10   |         45 | 67%                 |
| pushed out of top 10 |         45 | 67%                 |

On 30 human-labelled controls the labels agree on 27 (relevant or not).

The labels come from an LLM (Claude) reading title, brand, color and the first bullet words, not
from a person. With 45 per group the 95% interval on the difference is about +/-20 points. It
suggests most of the `ndcg@10` drop is missing labels, and cannot rule out a real difference.
All labels: `phase4_unjudged_check.csv`.

## Models as the final stage

|                     |   ndcg@10 |   mrr@10 |   unjudged@10 |   ndcg@10_judged |   mrr@10_exact |   task1_ndcg |
|:--------------------|----------:|---------:|--------------:|-----------------:|---------------:|-------------:|
| l1                  |    0.3588 |   0.5881 |        0.6439 |           0.7299 |         0.5192 |     nan      |
| ce-bge-base         |    0.3377 |   0.5682 |        0.6658 |           0.7278 |         0.4987 |       0.8517 |
| ce-minilm           |    0.3517 |   0.5863 |        0.6515 |           0.7274 |         0.5161 |       0.8484 |
| ce-minilm-bce-mixed |    0.3285 |   0.5463 |        0.691  |           0.7367 |         0.4906 |       0.8279 |
| ce-minilm-bce-top50 |    0.3621 |   0.5899 |        0.6514 |           0.7354 |         0.5318 |       0.8572 |
| ce-minilm-lambda    |    0.3463 |   0.5763 |        0.6763 |           0.7391 |         0.5198 |       0.8687 |
| ce-minilm-bce       |    0.335  |   0.5622 |        0.6889 |           0.7383 |         0.5066 |       0.866  |
| oracle              |    0.662  |   0.9    |        0.4115 |           0.7922 |         0.8612 |     nan      |

| comparison                                 | mrr@10_exact                        | ndcg@10                             | ndcg@10_judged                      | task1_ndcg                          |
|:-------------------------------------------|:------------------------------------|:------------------------------------|:------------------------------------|:------------------------------------|
| ce-bge-base vs l1                          | -0.0205 [-0.0352, -0.0057] p=0.0059 | -0.0211 [-0.0276, -0.0143] p=0.0001 | -0.0022 [-0.0049, +0.0005] p=0.1125 |                                     |
| ce-minilm vs l1                            | -0.0031 [-0.0166, +0.0105] p=0.6368 | -0.0071 [-0.0129, -0.0013] p=0.0166 | -0.0026 [-0.0050, -0.0001] p=0.0392 |                                     |
| ce-minilm-bce-mixed vs l1                  | -0.0287 [-0.0437, -0.0136] p=0.0003 | -0.0303 [-0.0373, -0.0232] p=0.0001 | +0.0067 [+0.0038, +0.0097] p=0.0001 |                                     |
| ce-minilm-bce-top50 vs l1                  | +0.0125 [-0.0013, +0.0262] p=0.0749 | +0.0033 [-0.0025, +0.0091] p=0.2698 | +0.0055 [+0.0030, +0.0080] p=0.0001 |                                     |
| ce-minilm-lambda vs l1                     | +0.0006 [-0.0133, +0.0151] p=0.9282 | -0.0125 [-0.0186, -0.0063] p=0.0003 | +0.0092 [+0.0065, +0.0120] p=0.0001 |                                     |
| ce-minilm-bce vs l1                        | -0.0126 [-0.0273, +0.0025] p=0.0973 | -0.0238 [-0.0303, -0.0170] p=0.0001 | +0.0084 [+0.0054, +0.0115] p=0.0001 |                                     |
| ce-minilm vs ce-bge-base                   | +0.0173 [+0.0039, +0.0302] p=0.0087 | +0.0140 [+0.0085, +0.0195] p=0.0001 | -0.0004 [-0.0026, +0.0019] p=0.7634 | -0.0033 [-0.0071, +0.0005] p=0.0914 |
| ce-minilm-bce-mixed vs ce-minilm           | -0.0255 [-0.0394, -0.0114] p=0.0005 | -0.0232 [-0.0298, -0.0167] p=0.0001 | +0.0093 [+0.0065, +0.0121] p=0.0001 | -0.0205 [-0.0265, -0.0146] p=0.0001 |
| ce-minilm-bce-top50 vs ce-minilm-bce-mixed | +0.0412 [+0.0301, +0.0523] p=0.0001 | +0.0336 [+0.0286, +0.0387] p=0.0001 | -0.0013 [-0.0032, +0.0007] p=0.1873 | +0.0293 [+0.0245, +0.0343] p=0.0001 |
| ce-minilm-lambda vs ce-minilm-bce-top50    | -0.0119 [-0.0228, -0.0014] p=0.0288 | -0.0157 [-0.0202, -0.0115] p=0.0001 | +0.0037 [+0.0019, +0.0056] p=0.0002 | +0.0114 [+0.0082, +0.0147] p=0.0001 |
| ce-minilm-bce vs ce-minilm-lambda          | -0.0132 [-0.0218, -0.0044] p=0.0020 | -0.0113 [-0.0149, -0.0077] p=0.0001 | -0.0008 [-0.0024, +0.0007] p=0.3053 | -0.0027 [-0.0053, -0.0001] p=0.0465 |

Paired bootstrap, 95% intervals. No correction for the number of tests.

## How many candidates to re-rank (`ce-minilm-lambda`; 0 = L1 only)

|     |   ndcg@10 |   mrr@10 |   unjudged@10 |   ndcg@10_judged |   mrr@10_exact |
|----:|----------:|---------:|--------------:|-----------------:|---------------:|
|   0 |    0.3588 |   0.5881 |        0.6439 |           0.7299 |         0.5192 |
|  10 |    0.3593 |   0.5889 |        0.6439 |           0.7335 |         0.5277 |
|  25 |    0.3525 |   0.5797 |        0.6639 |           0.7366 |         0.5206 |
|  50 |    0.3463 |   0.5763 |        0.6763 |           0.7391 |         0.5198 |
| 100 |    0.3394 |   0.5665 |        0.6869 |           0.7422 |         0.5126 |

Each depth against the one before it:

| comparison   | mrr@10_exact                        | ndcg@10                             | ndcg@10_judged                      |
|:-------------|:------------------------------------|:------------------------------------|:------------------------------------|
| 10 vs 0      | +0.0085 [-0.0038, +0.0211] p=0.1833 | +0.0005 [-0.0027, +0.0036] p=0.7704 | +0.0036 [+0.0021, +0.0052] p=0.0001 |
| 25 vs 10     | -0.0071 [-0.0140, -0.0004] p=0.0422 | -0.0068 [-0.0109, -0.0027] p=0.0010 | +0.0030 [+0.0014, +0.0048] p=0.0007 |
| 50 vs 25     | -0.0008 [-0.0057, +0.0045] p=0.7642 | -0.0061 [-0.0088, -0.0034] p=0.0001 | +0.0026 [+0.0012, +0.0039] p=0.0005 |
| 100 vs 50    | -0.0073 [-0.0109, -0.0036] p=0.0003 | -0.0070 [-0.0091, -0.0048] p=0.0001 | +0.0031 [+0.0016, +0.0046] p=0.0001 |

## Final stage, or a feature for LightGBM?

`ce_only` sorts by the score of `ce-minilm-lambda`. `lgbm_ce_*` is LambdaMART on the
30 L1 features plus that score, trained on the ltr queries, with unjudged products dropped
(`judged`) or counted as gain 0 (`zero`).

|                |   ndcg@10 |   mrr@10 |   unjudged@10 |   ndcg@10_judged |   mrr@10_exact |
|:---------------|----------:|---------:|--------------:|-----------------:|---------------:|
| l1             |    0.3588 |   0.5881 |        0.6439 |           0.7299 |         0.5192 |
| ce_only        |    0.3463 |   0.5763 |        0.6763 |           0.7391 |         0.5198 |
| lgbm_ce_judged |    0.3354 |   0.5674 |        0.6893 |           0.7391 |         0.512  |
| lgbm_ce_zero   |    0.3699 |   0.6057 |        0.6399 |           0.7344 |         0.5435 |

| comparison                     | mrr@10_exact                        | ndcg@10                             | ndcg@10_judged                      |
|:-------------------------------|:------------------------------------|:------------------------------------|:------------------------------------|
| ce_only vs l1                  | +0.0006 [-0.0133, +0.0151] p=0.9282 | -0.0125 [-0.0186, -0.0063] p=0.0003 | +0.0092 [+0.0065, +0.0120] p=0.0001 |
| lgbm_ce_judged vs l1           | -0.0072 [-0.0201, +0.0060] p=0.2820 | -0.0234 [-0.0292, -0.0175] p=0.0001 | +0.0091 [+0.0065, +0.0117] p=0.0001 |
| lgbm_ce_zero vs l1             | +0.0243 [+0.0153, +0.0330] p=0.0001 | +0.0111 [+0.0078, +0.0144] p=0.0001 | +0.0045 [+0.0029, +0.0061] p=0.0001 |
| lgbm_ce_judged vs ce_only      | -0.0078 [-0.0191, +0.0036] p=0.1772 | -0.0109 [-0.0155, -0.0063] p=0.0001 | -0.0001 [-0.0019, +0.0016] p=0.9160 |
| lgbm_ce_zero vs ce_only        | +0.0237 [+0.0109, +0.0361] p=0.0006 | +0.0236 [+0.0183, +0.0288] p=0.0001 | -0.0047 [-0.0070, -0.0025] p=0.0001 |
| lgbm_ce_zero vs lgbm_ce_judged | +0.0315 [+0.0190, +0.0434] p=0.0001 | +0.0345 [+0.0293, +0.0396] p=0.0001 | -0.0046 [-0.0068, -0.0025] p=0.0002 |

`lgbm_ce_zero` when it re-orders only L1's top K:

|                 |   ndcg@10 |   mrr@10 |   unjudged@10 |   ndcg@10_judged |   mrr@10_exact |
|:----------------|----------:|---------:|--------------:|-----------------:|---------------:|
| lgbm_ce_zero@10 |    0.3636 |   0.6049 |        0.6439 |           0.732  |         0.5391 |
| lgbm_ce_zero@25 |    0.3694 |   0.6058 |        0.6395 |           0.7335 |         0.5426 |
| lgbm_ce_zero@50 |    0.3699 |   0.6057 |        0.6399 |           0.7344 |         0.5435 |

| comparison                         | mrr@10_exact                        | ndcg@10                             | ndcg@10_judged                      |
|:-----------------------------------|:------------------------------------|:------------------------------------|:------------------------------------|
| lgbm_ce_zero@25 vs lgbm_ce_zero@10 | +0.0035 [+0.0006, +0.0066] p=0.0216 | +0.0058 [+0.0035, +0.0080] p=0.0001 | +0.0015 [+0.0006, +0.0023] p=0.0013 |
| lgbm_ce_zero@50 vs lgbm_ce_zero@25 | +0.0009 [-0.0004, +0.0024] p=0.2068 | +0.0005 [-0.0005, +0.0015] p=0.3001 | +0.0009 [+0.0003, +0.0016] p=0.0072 |

Share of split gain (top features):

|             |   lgbm_ce_judged |   lgbm_ce_zero |
|:------------|-----------------:|---------------:|
| ce_score    |            0.312 |          0.258 |
| rrf         |            0.091 |          0.247 |
| dense_rank  |            0.082 |          0.049 |
| bm25_rank   |            0.05  |          0.154 |
| cosine      |            0.045 |          0.028 |
| bullets_len |            0.045 |          0.02  |
| bm25_title  |            0.039 |                |
| bm25f       |            0.03  |                |
| idf_cov_any |                  |          0.048 |
| q_idf_max   |                  |          0.025 |

## Latency: one query, p50 / p95 ms, by number of candidates

| model            | device   | 10        | 25        | 50        | 100         |
|:-----------------|:---------|:----------|:----------|:----------|:------------|
| ce-bge-base      | cpu      | 112 / 143 | 270 / 330 | 581 / 698 | 1184 / 1384 |
| ce-bge-base      | mps      | 49 / 62   | 115 / 148 | 250 / 288 | 505 / 571   |
| ce-minilm-lambda | cpu      | 19 / 25   | 41 / 61   | 85 / 122  | 186 / 248   |
| ce-minilm-lambda | mps      | 11 / 16   | 22 / 28   | 42 / 55   | 85 / 106    |

Tokenizing plus the forward pass, on the development Mac (M4 Pro). `mps` is its GPU in half
precision; `cpu` is 32-bit PyTorch, not an optimised runtime.
