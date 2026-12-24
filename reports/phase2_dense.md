# Phase 2: dense retrieval and hybrid

Split: val (2,089 queries). Relevant = Exact or Substitute. HNSW (M=32, efConstruction=200, efSearch=1000). Hybrid = RRF of BM25F (tuned) and dense, with k and dense weight tuned on val Recall@500.

## Systems

|                     |   recall@100 |   recall@500 |   recall@1000 |   ndcg@10 |   unjudged@10 |   recall@500_exact |   ndcg@10_judged |
|:--------------------|-------------:|-------------:|--------------:|----------:|--------------:|-------------------:|-----------------:|
| bm25f_tuned         |       0.4481 |       0.6262 |        0.6854 |    0.3075 |        0.6807 |             0.7017 |           0.6982 |
| dense_minilm        |       0.3693 |       0.5664 |        0.645  |    0.2247 |        0.7782 |             0.6342 |           0.6835 |
| hybrid_minilm       |       0.4604 |       0.6614 |        0.7243 |    0.2893 |        0.7115 |             0.7353 |           0.7242 |
| dense_bge-small     |       0.4254 |       0.6192 |        0.6936 |    0.2764 |        0.727  |             0.6927 |           0.7126 |
| hybrid_bge-small    |       0.4897 |       0.6756 |        0.7368 |    0.3111 |        0.6851 |             0.7514 |           0.7331 |
| dense_bge-small-ft  |       0.4567 |       0.6545 |        0.7268 |    0.2943 |        0.7194 |             0.7221 |           0.7363 |
| hybrid_bge-small-ft |       0.4994 |       0.704  |        0.7664 |    0.3197 |        0.6881 |             0.772  |           0.7557 |

## Recall@500 vs BM25F (paired bootstrap)

- dense_minilm: -0.0598 [-0.0697, -0.0498], p=0.0001
- hybrid_minilm: +0.0352 [+0.0298, +0.0408], p=0.0001
- dense_bge-small: -0.0070 [-0.0159, +0.0018], p=0.1188
- hybrid_bge-small: +0.0494 [+0.0440, +0.0549], p=0.0001
- dense_bge-small-ft: +0.0284 [+0.0182, +0.0385], p=0.0001
- hybrid_bge-small-ft: +0.0778 [+0.0711, +0.0847], p=0.0001

## ANN quality, latency, union recall

```json
{
  "minilm": {
    "ann_overlap@1000_vs_exact": 0.9589205361416946,
    "exact_recall@500": 0.569567105258408,
    "encode_p50": 3.3893545041792095,
    "encode_p95": 4.669162788195535,
    "ann_p50": 2.4694790045032278,
    "ann_p95": 4.113497601065316,
    "union@500_recall": 0.7076522205561346,
    "union@500_size": 846.7151747247486
  },
  "hybrid_minilm": {
    "rrf_k": 400,
    "dense_weight": 1.0
  },
  "bge-small": {
    "ann_overlap@1000_vs_exact": 0.9399578745811392,
    "exact_recall@500": 0.6214139394700413,
    "encode_p50": 5.67704149580095,
    "encode_p95": 6.268547897343524,
    "ann_p50": 2.4070209910860285,
    "ann_p95": 3.509543748805299,
    "union@500_recall": 0.717075412212971,
    "union@500_size": 827.4293920536142
  },
  "hybrid_bge-small": {
    "rrf_k": 60,
    "dense_weight": 1.0
  },
  "bge-small-ft": {
    "ann_overlap@1000_vs_exact": 0.9754729535662996,
    "exact_recall@500": 0.6584084101023207,
    "encode_p50": 5.659874994307756,
    "encode_p95": 6.162041648349259,
    "ann_p50": 1.7066875007003546,
    "ann_p95": 2.6751392404548806,
    "union@500_recall": 0.7440780832813102,
    "union@500_size": 833.6055528961225
  },
  "hybrid_bge-small-ft": {
    "rrf_k": 200,
    "dense_weight": 1.5
  }
}
```

## BM25 zero-recall queries (119): Recall@500 by system

|                     |      0 |
|:--------------------|-------:|
| bm25f_tuned         | 0      |
| dense_minilm        | 0.1139 |
| hybrid_minilm       | 0.086  |
| dense_bge-small     | 0.1263 |
| hybrid_bge-small    | 0.1005 |
| dense_bge-small-ft  | 0.1791 |
| hybrid_bge-small-ft | 0.1558 |
