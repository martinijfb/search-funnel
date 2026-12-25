# Search Funnel

Product search over 1.2 million Amazon products, built as a funnel: each stage narrows the list for
a slower, more accurate one. Every learned stage is trained here and measured on its own. There is
no text generation; the ranked list is the product.

**[See it live](https://web-seven-zeta-58.vercel.app/)**: follow 195 real queries through every stage
and see where good products get lost.

![The products of one query on their way through the funnel, from 500 candidates to the final top 10](docs/explorer.png)

```mermaid
flowchart LR
  Q[Query] --> B["BM25F<br/>keyword search"]
  Q --> D["bge-small, fine-tuned<br/>vector search (HNSW)"]
  B --> H["Fused by rank<br/>1.2M → 500"]
  D --> H
  H --> L1["L1: LightGBM<br/>30 features, 500 → 50"]
  L1 --> L2["L2: LightGBM +<br/>cross-encoder, 50 → 10"]
  L2 --> R[Top 10]
```

## Results

The official test split of the [Shopping Queries Dataset](https://github.com/amazon-science/esci-data)
(ESCI, US English): 8,956 queries against the full catalog. It was used once, after every model and
setting was fixed on validation.

<!-- results:start -->
| System | Recall@500 | NDCG@10 | NDCG@10, judged only | MRR@10, Exact | p95 ms, CPU |
|:--|--:|--:|--:|--:|--:|
| BM25F | 0.616 | 0.304 | 0.669 | 0.451 | 29 |
| Dense (fine-tuned bge-small) | 0.646 | 0.284 | 0.694 | 0.429 | 9 |
| Hybrid (both, fused) | 0.698 | 0.314 | 0.728 | 0.468 | 39 |
| + LightGBM, pointwise | 0.698 | 0.349 | 0.728 | 0.506 | 50 |
| + LightGBM, LambdaMART (L1) | 0.698 | 0.357 | 0.730 | 0.517 | 52 |
| + cross-encoder score (L2) | 0.698 | 0.367 | 0.734 | 0.532 | 157 |
<!-- results:end -->

- Every step improves the metric it is responsible for (Recall@500 for retrieval, NDCG@10 for the
  rankers), with p < 0.001 in a paired bootstrap over queries.
- NDCG@10 counts products that nobody judged as irrelevant. They fill about 65% of the final top 10,
  so the judged-only version is always shown next to it.
- More than half of the lost NDCG@10 is lost before the final ranker, in retrieval and in L1's cut.
- The biggest known weakness is exclusions: "without" and "not" are mostly ignored.

The [reports](reports) have the details: [final results](reports/phase5_final.md),
[BM25](reports/phase1_bm25.md), [dense and hybrid retrieval](reports/phase2_dense.md),
[learning to rank](reports/phase3_ltr.md), [cross-encoder](reports/phase4_cross_encoder.md) and
[training leakage](reports/phase3_leakage.md).

## Run it locally

You need [uv](https://docs.astral.sh/uv/), Node.js 22 or newer and [pnpm](https://pnpm.io/).

```sh
make demo
```

This downloads about 480 MB of models and data, builds the search indexes and opens live search at
http://localhost:3000. On an M4 Pro Mac, the only machine I tried, that took about a minute on top of
the download, and a search takes about 50 ms. It runs on the CPU. The demo searches 200,000 of the 1.2 million products, so
its results differ from the tables above, which come from the full catalog.

To see the raw response of the API, with every product's rank and score at every stage, open
http://localhost:8000/search?q=usb+c+hub while the demo runs.

### Rebuild everything

```sh
brew install libomp   # macOS only, LightGBM needs it
make reproduce
```

This goes from the raw dataset to the tables and the website's data: indexes, fine-tuning of both
encoders, the rankers, evaluation and export. It takes many hours on a laptop. `make` targets run each
part alone; the [Makefile](Makefile) lists them.

## Design decisions

- **Encoders and rankers train on different queries.** LightGBM uses the bi-encoder's similarity as a
  feature. If both had seen the same queries, that feature would look better in training than in use.
- **Rankers train on what retrieval returns,** with unjudged candidates as irrelevant. Training on
  judged products only gave L1 no gain, because most of them are relevant.
- **My own embedding model, although OpenAI's finds more.** On test, `text-embedding-3-small` beats the
  fine-tuned bge-small on Recall@500 ([comparison](reports/openai_comparison.md)). Mine is free, runs
  on a laptop and has vectors a quarter of the size.
- **The cross-encoder's score is a feature, not the final order.** Sorting by it alone lowers NDCG@10.
- **The server has no PyTorch and no LightGBM.** Both crash next to FAISS on macOS, so all models run
  in ONNX Runtime. A test checks that live rankings match the offline runs.

The [design page](https://web-seven-zeta-58.vercel.app/design) has the numbers behind these, and what
didn't work.

## Layout

| Path | What is there |
|:--|:--|
| `src/searchfunnel/retrieval` | BM25F, dense retrieval, rank fusion |
| `src/searchfunnel/features` | The 30 ranking features, shared by training and serving |
| `src/searchfunnel/ranking` | LightGBM rankers, cross-encoder scoring |
| `src/searchfunnel/training` | Fine-tuning of the bi-encoder and the cross-encoder |
| `src/searchfunnel/eval` | Metrics, significance tests, final evaluation, failure cases |
| `src/searchfunnel/serve` | The search engine and its API |
| `src/searchfunnel/export` | ONNX models, demo catalog, the website's data |
| `web` | The website (Next.js, static export) |
| `configs`, `reports` | Tuned settings, results |

Tests: `make test`. Lint: `make lint`.

## Licence

The code is under the [MIT licence](LICENSE). The product data comes from ESCI (Apache 2.0). The
fine-tuned models start from bge-small (MIT) and MS MARCO MiniLM (Apache 2.0).

The explanations of the failure cases were written by Claude,
an AI model, from the result lists.
