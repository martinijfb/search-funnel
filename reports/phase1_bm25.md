# Phase 1: lexical retrieval (BM25)

Split: val (2,089 queries). Relevant = Exact or Substitute unless noted. Tuned by coordinate ascent on recall@500. NDCG@10 counts unjudged products as irrelevant; `ndcg@10_judged` drops them first.

## Systems

| system        |   recall@100 |   recall@500 |   recall@1000 |   ndcg@10 |   mrr@10 |   unjudged@10 |   recall@500_exact |   ndcg@10_judged |   p50_ms |   p95_ms |
|:--------------|-------------:|-------------:|--------------:|----------:|---------:|--------------:|-------------------:|-----------------:|---------:|---------:|
| title_default |       0.4054 |       0.5751 |        0.641  |    0.2738 |   0.4867 |        0.7158 |             0.6477 |           0.6705 |   5.3204 |   9.7306 |
| sum_default   |       0.2963 |       0.4777 |        0.5589 |    0.1756 |   0.3562 |        0.8126 |             0.5375 |           0.6191 |  11.6218 |  24.1103 |
| bm25f_default |       0.3981 |       0.5832 |        0.6515 |    0.2567 |   0.457  |        0.7285 |             0.6602 |           0.6772 |  18.8771 |  43.7784 |
| sum_tuned     |       0.4236 |       0.6005 |        0.6624 |    0.2842 |   0.5012 |        0.7043 |             0.6731 |           0.6796 |   9.7778 |  19.2809 |
| bm25f_tuned   |       0.4481 |       0.6262 |        0.6854 |    0.3075 |   0.5277 |        0.6807 |             0.7017 |           0.6982 |  18.8808 |  43.9611 |

Recall@500 vs title-only BM25 (paired bootstrap):

- sum_default: -0.0974 [-0.1061, -0.0888], p=0.0001
- bm25f_default: +0.0081 [+0.0010, +0.0151], p=0.0231
- sum_tuned: +0.0254 [+0.0213, +0.0296], p=0.0001
- bm25f_tuned: +0.0511 [+0.0458, +0.0563], p=0.0001

## Tuned configs

```json
{
  "sum": {
    "method": "sum",
    "weights": {
      "title": 1.0,
      "brand": 0.2,
      "color": 0.1,
      "bullets": 0.2,
      "description": 0.0
    },
    "k1": 0.5,
    "b": {
      "title": 0.9,
      "brand": 0.75,
      "color": 0.75,
      "bullets": 0.5,
      "description": 0.75
    }
  },
  "bm25f": {
    "method": "bm25f",
    "weights": {
      "title": 1.0,
      "brand": 1.0,
      "color": 0.75,
      "bullets": 0.2,
      "description": 0.1
    },
    "k1": 0.5,
    "b": {
      "title": 0.9,
      "brand": 0.75,
      "color": 0.75,
      "bullets": 0.75,
      "description": 0.3
    }
  }
}
```

## Best system (bm25f_tuned) Recall@500 by query length (words)

| g   |   mean |   count |
|:----|-------:|--------:|
| 1   | 0.3504 |      68 |
| 2   | 0.5285 |     360 |
| 3   | 0.6187 |     544 |
| 4   | 0.6588 |     507 |
| 5   | 0.6918 |     320 |
| 6   | 0.7116 |     158 |
| 7+  | 0.6791 |     132 |

## Best system Recall@500 by ESCI query source

| g             |   mean |   count |
|:--------------|-------:|--------:|
| behavioral    | 0.5855 |      62 |
| negations     | 0.6656 |     162 |
| nlqec         | 0.1984 |       7 |
| other         | 0.6176 |    1679 |
| parse_pattern | 0.7018 |     179 |
