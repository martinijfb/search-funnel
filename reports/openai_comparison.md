# OpenAI embeddings against the fine-tuned bi-encoder

Same product text for every model and exact search over all 1,215,854 products. Relevant = Exact or Substitute, gains 3/2/1/0. RRF settings are tuned on val, per model. The text is title, brand, color and the first 40 bullet words, which suits the small model; OpenAI's could read more. It was not trained on this data, the fine-tuned one was. Built by `retrieval/openai_compare.py`.

## test

|                                       |   recall@100 |   recall@500 |   ndcg@10 |   unjudged@10 |   ndcg@10_judged |
|:--------------------------------------|-------------:|-------------:|----------:|--------------:|-----------------:|
| BM25F                                 |        0.443 |        0.616 |     0.304 |         0.691 |            0.669 |
| OpenAI text-embedding-3-small (1536d) |        0.476 |        0.685 |     0.284 |         0.720 |            0.715 |
| bge-small, off the shelf (384d)       |        0.425 |        0.614 |     0.269 |         0.734 |            0.678 |
| **bge-small, fine-tuned (384d)**      |        0.452 |        0.651 |     0.286 |         0.724 |            0.701 |
| BM25F + OpenAI                        |        0.508 |        0.717 |     0.317 |         0.687 |            0.734 |
| BM25F + bge-small                     |        0.484 |        0.669 |     0.309 |         0.693 |            0.707 |
| **BM25F + fine-tuned bge-small**      |        0.502 |        0.698 |     0.318 |         0.691 |            0.728 |

Paired bootstrap:

- recall@500: bge-small, fine-tuned (384d) minus OpenAI text-embedding-3-small (1536d) = -0.0334 [-0.0377, -0.0292], p=0.0001
- ndcg@10: bge-small, fine-tuned (384d) minus OpenAI text-embedding-3-small (1536d) = +0.0025 [-0.0012, +0.0064], p=0.1955
- ndcg@10_judged: bge-small, fine-tuned (384d) minus OpenAI text-embedding-3-small (1536d) = -0.0146 [-0.0185, -0.0107], p=0.0001
- recall@500: bge-small, off the shelf (384d) minus OpenAI text-embedding-3-small (1536d) = -0.0708 [-0.0748, -0.0668], p=0.0001
- ndcg@10: bge-small, off the shelf (384d) minus OpenAI text-embedding-3-small (1536d) = -0.0142 [-0.0178, -0.0107], p=0.0001
- ndcg@10_judged: bge-small, off the shelf (384d) minus OpenAI text-embedding-3-small (1536d) = -0.0377 [-0.0413, -0.0340], p=0.0001
- recall@500: BM25F + fine-tuned bge-small minus BM25F + OpenAI = -0.0188 [-0.0218, -0.0158], p=0.0001
- ndcg@10: BM25F + fine-tuned bge-small minus BM25F + OpenAI = +0.0011 [-0.0020, +0.0041], p=0.4983
- ndcg@10_judged: BM25F + fine-tuned bge-small minus BM25F + OpenAI = -0.0057 [-0.0085, -0.0030], p=0.0001

## val

|                                       |   recall@100 |   recall@500 |   ndcg@10 |   unjudged@10 |   ndcg@10_judged |
|:--------------------------------------|-------------:|-------------:|----------:|--------------:|-----------------:|
| BM25F                                 |        0.448 |        0.626 |     0.308 |         0.681 |            0.673 |
| OpenAI text-embedding-3-small (1536d) |        0.479 |        0.689 |     0.292 |         0.710 |            0.716 |
| bge-small, off the shelf (384d)       |        0.428 |        0.621 |     0.278 |         0.726 |            0.683 |
| **bge-small, fine-tuned (384d)**      |        0.453 |        0.652 |     0.292 |         0.720 |            0.705 |
| BM25F + OpenAI                        |        0.513 |        0.719 |     0.322 |         0.678 |            0.732 |
| BM25F + bge-small                     |        0.491 |        0.675 |     0.310 |         0.687 |            0.708 |
| **BM25F + fine-tuned bge-small**      |        0.508 |        0.700 |     0.321 |         0.686 |            0.729 |

Paired bootstrap:

- recall@500: bge-small, fine-tuned (384d) minus OpenAI text-embedding-3-small (1536d) = -0.0377 [-0.0465, -0.0289], p=0.0001
- ndcg@10: bge-small, fine-tuned (384d) minus OpenAI text-embedding-3-small (1536d) = +0.0005 [-0.0075, +0.0085], p=0.9085
- ndcg@10_judged: bge-small, fine-tuned (384d) minus OpenAI text-embedding-3-small (1536d) = -0.0104 [-0.0183, -0.0023], p=0.0119
- recall@500: bge-small, off the shelf (384d) minus OpenAI text-embedding-3-small (1536d) = -0.0680 [-0.0763, -0.0597], p=0.0001
- ndcg@10: bge-small, off the shelf (384d) minus OpenAI text-embedding-3-small (1536d) = -0.0132 [-0.0205, -0.0058], p=0.0005
- ndcg@10_judged: bge-small, off the shelf (384d) minus OpenAI text-embedding-3-small (1536d) = -0.0326 [-0.0400, -0.0249], p=0.0001
- recall@500: BM25F + fine-tuned bge-small minus BM25F + OpenAI = -0.0192 [-0.0256, -0.0129], p=0.0001
- ndcg@10: BM25F + fine-tuned bge-small minus BM25F + OpenAI = -0.0005 [-0.0069, +0.0060], p=0.8979
- ndcg@10_judged: BM25F + fine-tuned bge-small minus BM25F + OpenAI = -0.0030 [-0.0088, +0.0029], p=0.3050

Embedding the catalog took 100M tokens ($1.99). One query over the API: 145 ms p50, 233 ms p95, network included.
