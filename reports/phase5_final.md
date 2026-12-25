# Phase 5: final results on the test split

Split: the official ESCI test split, US English, Task 1 (8,956 queries), searched against the
full catalog of 1,215,854 products. Gains E/S/C/I = 3/2/1/0; relevant = Exact or Substitute.
`NDCG@10` counts unjudged products as irrelevant; `NDCG@10 judged` drops them first; `MRR@10
Exact` looks for the first Exact product.

**Test was used once.** Models, settings, metrics, comparisons, query groups and the rule that
draws the failure cases were fixed on validation. The code was checked there first (it reproduces
the Phase 3 and 4 numbers), and no model or setting was changed after the test run.
Added to this report after seeing the test results: the judged-only and unjudged columns by query
group, and the share of queries that got better or worse.

## Results

| system                       | Recall@500   | Recall@50   | NDCG@10   | NDCG@10 judged   | MRR@10   | MRR@10 Exact   | unjudged in top 10   | p95 ms, GPU   | p95 ms, CPU   | step vs the row above        |
|:-----------------------------|:-------------|:------------|:----------|:-----------------|:---------|:---------------|:---------------------|:--------------|:--------------|:-----------------------------|
| BM25F                        | 0.616        | 0.362       | 0.304     | 0.669            | 0.524    | 0.451          | 0.691                | 29            | 29            | –                            |
| Dense (fine-tuned bge-small) | 0.646        | 0.359       | 0.284     | 0.694            | 0.496    | 0.429          | 0.726                | 13            | 9             | Recall@500 +0.030 (p <0.001) |
| Hybrid (RRF of the two)      | 0.698        | 0.394       | 0.314     | 0.728            | 0.541    | 0.468          | 0.694                | 43            | 39            | Recall@500 +0.052 (p <0.001) |
| + LightGBM, pointwise        | 0.698        | 0.426       | 0.349     | 0.728            | 0.579    | 0.506          | 0.656                | 53            | 50            | NDCG@10 +0.035 (p <0.001)    |
| + LightGBM, LambdaMART (L1)  | 0.698        | 0.431       | 0.357     | 0.730            | 0.589    | 0.517          | 0.649                | 55            | 52            | NDCG@10 +0.008 (p <0.001)    |
| + cross-encoder score (L2)   | 0.698        | 0.431       | 0.367     | 0.734            | 0.599    | 0.532          | 0.645                | 102           | 157           | NDCG@10 +0.010 (p <0.001)    |

Every row re-ranks or combines the rows above it, except Dense, which stands alone. Latency is
the sum of the stages for one query (see Latency). Significance: paired bootstrap over queries.

- **Every step improves the metric it is meant to improve.** From BM25F to the full funnel,
  Recall@500 goes from 0.616 to 0.698 and NDCG@10
  from 0.304 to 0.367 (+21%).
- **Dense retrieval alone is a mixed picture.** It finds more relevant products than BM25F, but
  its NDCG@10 is lower, -0.020 (p <0.001), while judged-only NDCG@10 is higher,
  +0.025 (p <0.001). It returns more products that nobody labelled.
- **Compared with BM25F query by query,** the funnel is better on
  55% of queries, worse on 22% and
  equal on the rest.

## Did validation predict test?

| step                                                      | metric     | val                                 | test                                |
|:----------------------------------------------------------|:-----------|:------------------------------------|:------------------------------------|
| Dense (fine-tuned bge-small) vs BM25F                     | Recall@500 | +0.0218 [+0.0116, +0.0319] p=0.0001 | +0.0296 [+0.0245, +0.0350] p=0.0001 |
| Hybrid (RRF of the two) vs Dense (fine-tuned bge-small)   | Recall@500 | +0.0514 [+0.0454, +0.0576] p=0.0001 | +0.0517 [+0.0485, +0.0547] p=0.0001 |
| + LightGBM, pointwise vs Hybrid (RRF of the two)          | NDCG@10    | +0.0324 [+0.0275, +0.0374] p=0.0001 | +0.0353 [+0.0328, +0.0378] p=0.0001 |
| + LightGBM, LambdaMART (L1) vs + LightGBM, pointwise      | NDCG@10    | +0.0075 [+0.0047, +0.0103] p=0.0001 | +0.0078 [+0.0065, +0.0092] p=0.0001 |
| + cross-encoder score (L2) vs + LightGBM, LambdaMART (L1) | NDCG@10    | +0.0111 [+0.0078, +0.0144] p=0.0001 | +0.0095 [+0.0080, +0.0111] p=0.0001 |
| + cross-encoder score (L2) vs BM25F                       | NDCG@10    | +0.0624 [+0.0565, +0.0684] p=0.0001 | +0.0626 [+0.0598, +0.0655] p=0.0001 |

Yes: every step keeps its sign and roughly its size. The largest shrinkage is in a secondary
metric, the last step's MRR@10 Exact gain:
+0.024 on val,
+0.015 on test. That is what
picking the best of several systems on val tends to do, though chance could explain it too.

## What the trained models bought

- **Bi-encoder:** fine-tuning adds +0.035 (p <0.001) dense Recall@500.
- **Cross-encoder:** fine-tuning adds +0.011 (p <0.001) judged-only
  NDCG@10, but costs -0.007 (p <0.001) NDCG@10.
- **The cross-encoder is only useful as a feature.** Sorting by its score alone is worse than L1
  on NDCG@10, -0.020 (p <0.001), and on MRR@10 Exact,
  -0.015 (p <0.001). It is still the best at ordering judged products.
- **ESCI Task 1** (rank only the judged products, paper gains 1/0.1/0.01/0, whole list): NDCG
  0.847 off the shelf, 0.865 fine-tuned. The ESCI paper
  reports 0.857 for its fine-tuned US cross-encoder. That is a reference point, not a contest: the
  paper used its public test part and product titles only.

## Where NDCG@10 is lost

A perfect ranking scores 1. The funnel loses 0.633, which splits exactly into:

| where                                                         | val   | test   | share of the loss, test   |
|:--------------------------------------------------------------|:------|:-------|:--------------------------|
| Retrieval: relevant products not among the 500 candidates     | 0.160 | 0.158  | 25%                       |
| L1's cut: retrieved, but not in its top 50                    | 0.178 | 0.186  | 29%                       |
| Final order: judged products of the top 50 in the wrong order | 0.058 | 0.057  | 9%                        |
| Unjudged products in the top 10, counted as irrelevant        | 0.234 | 0.233  | 37%                       |

- **54% of the loss happens before the final ranker.** Better candidates and a better
  500 -> 50 cut have more room than a better reranker, which can recover at most
  0.057 from judged products.
- **Missing labels are the largest single part.** 65% of the products in
  the top 10 have no label. Some are bad results and some are good ones. The earlier parts are
  affected too: a labelled product can lose its place to an unjudged one that is just as good.

## By type of query

Compare gains between groups, not levels: the groups differ in how many products were judged
(for example 31 per negation query against
17 for "other").

| Words in the query   | queries   | Recall@500   | NDCG@10 bm25   | NDCG@10 hybrid   | NDCG@10 lambdamart   | NDCG@10 final   | judged-only, bm25   | judged-only, final   | unjudged in top 10   | final vs BM25F          | final vs L1             |
|:---------------------|:----------|:-------------|:---------------|:-----------------|:---------------------|:----------------|:--------------------|:---------------------|:---------------------|:------------------------|:------------------------|
| 1-2                  | 1,755     | 0.581        | 0.269          | 0.256            | 0.323                | 0.334           | 0.576               | 0.665                | 69%                  | +0.065 [+0.058, +0.072] | +0.011 [+0.007, +0.014] |
| 3-4                  | 4,582     | 0.714        | 0.313          | 0.327            | 0.366                | 0.375           | 0.688               | 0.750                | 64%                  | +0.062 [+0.058, +0.066] | +0.009 [+0.007, +0.011] |
| 5-6                  | 2,053     | 0.753        | 0.311          | 0.332            | 0.368                | 0.376           | 0.708               | 0.762                | 63%                  | +0.065 [+0.059, +0.071] | +0.009 [+0.005, +0.012] |
| 7+                   | 566       | 0.729        | 0.314          | 0.327            | 0.352                | 0.364           | 0.663               | 0.720                | 64%                  | +0.050 [+0.039, +0.060] | +0.012 [+0.006, +0.019] |

| Catalog products containing every query word   | queries   | Recall@500   | NDCG@10 bm25   | NDCG@10 hybrid   | NDCG@10 lambdamart   | NDCG@10 final   | judged-only, bm25   | judged-only, final   | unjudged in top 10   | final vs BM25F          | final vs L1             |
|:-----------------------------------------------|:----------|:-------------|:---------------|:-----------------|:---------------------|:----------------|:--------------------|:---------------------|:---------------------|:------------------------|:------------------------|
| 0                                              | 1,491     | 0.603        | 0.189          | 0.221            | 0.248                | 0.259           | 0.534               | 0.625                | 74%                  | +0.070 [+0.062, +0.079] | +0.012 [+0.007, +0.016] |
| 1-9                                            | 2,396     | 0.725        | 0.415          | 0.412            | 0.472                | 0.483           | 0.699               | 0.756                | 55%                  | +0.068 [+0.063, +0.073] | +0.011 [+0.008, +0.014] |
| 10-99                                          | 2,700     | 0.771        | 0.367          | 0.363            | 0.418                | 0.426           | 0.722               | 0.780                | 57%                  | +0.059 [+0.054, +0.064] | +0.008 [+0.005, +0.011] |
| 100-999                                        | 1,766     | 0.694        | 0.220          | 0.243            | 0.268                | 0.280           | 0.693               | 0.756                | 73%                  | +0.059 [+0.053, +0.066] | +0.011 [+0.008, +0.015] |
| 1000+                                          | 603       | 0.504        | 0.112          | 0.142            | 0.161                | 0.162           | 0.575               | 0.650                | 85%                  | +0.049 [+0.039, +0.060] | +0.000 [-0.005, +0.005] |

| How ESCI sampled the query   | queries   | Recall@500   | NDCG@10 bm25   | NDCG@10 hybrid   | NDCG@10 lambdamart   | NDCG@10 final   | judged-only, bm25   | judged-only, final   | unjudged in top 10   | final vs BM25F          | final vs L1             |
|:-----------------------------|:----------|:-------------|:---------------|:-----------------|:---------------------|:----------------|:--------------------|:---------------------|:---------------------|:------------------------|:------------------------|
| behavioral                   | 223       | 0.642        | 0.413          | 0.397            | 0.459                | 0.462           | 0.683               | 0.721                | 52%                  | +0.049 [+0.033, +0.066] | +0.003 [-0.006, +0.013] |
| negations                    | 689       | 0.731        | 0.278          | 0.286            | 0.328                | 0.334           | 0.571               | 0.641                | 63%                  | +0.056 [+0.046, +0.066] | +0.007 [-0.000, +0.013] |
| nlqec                        | 30        | 0.276        | 0.034          | 0.048            | 0.050                | 0.044           | 0.362               | 0.430                | 96%                  | +0.009 [-0.019, +0.034] | -0.006 [-0.026, +0.009] |
| other                        | 7,233     | 0.693        | 0.290          | 0.300            | 0.344                | 0.353           | 0.671               | 0.740                | 67%                  | +0.064 [+0.061, +0.067] | +0.010 [+0.008, +0.011] |
| parse_pattern                | 781       | 0.744        | 0.441          | 0.452            | 0.489                | 0.504           | 0.743               | 0.785                | 47%                  | +0.063 [+0.053, +0.073] | +0.015 [+0.010, +0.019] |

- **Very broad queries score lowest, partly for lack of labels.** When 1,000 or more products
  contain every word, NDCG@10 is 0.162, but
  85% of the top 10 is unjudged. The cross-encoder step adds nothing there
  (+0.000).
- **On judged products the weakest groups are** queries that no product matches in full
  (0.625), negations (0.641) and very broad queries
  (0.650), leaving out `nlqec`.
- **The gain over BM25F is spread evenly:** +0.049 to +0.070 in every group
  except the 30 `nlqec` queries.
- **One- and two-word queries:** the two metrics disagree about the hybrid. It is below BM25F on
  NDCG@10 (0.256 vs 0.269) and well above it on judged
  products (0.658 vs 0.576).
- **Long natural-language requests (`nlqec`) barely work:** Recall@500 0.28. There
  are only 30 of them, so this is a hint, not a measurement.
- **Negations:** the final order loses 0.106 NDCG@10 against
  0.048 for "other". More judged products per query explain part of that,
  but in four of the six negation queries drawn below, the exclusion is ignored.

Two planned breakdowns could not be done as named. **Head vs tail:** ESCI has no query
frequencies, so the number of products matching every word stands in for it. **Hard subset:** Task 1
already is ESCI's hard part, because its authors filtered out the easy queries. The table by
sampling method replaces it.

## 15 failure cases

Drawn at random with a fixed seed from the queries that lose at least 0.5 NDCG@10 in one place, or
at least 0.3 against BM25F ("regression"). Not cherry-picked. The reasons were written by an AI
model from the result lists, not by a human annotator.

The ranking is at fault in 4, the labels in 4, and both in
7. The most common system error is **ignoring an exclusion** ("without", "not").

**1. `camiseta para el agua con capucha`** (retrieval) NDCG@10 0.00 with BM25F, 0.00 final. *Query in another language.* Spanish for "hooded water shirt". The right products are English listings for sun-protection hoodies and swim shirts. BM25 can only match Spanish words, and both encoders are English models, so the list fills up with anything written in Spanish: books, football shirts, a ski mask. None of the 9 relevant products is among the 500 candidates.

**2. `halitosis treatment`** (retrieval) NDCG@10 0.29 with BM25F, 0.29 final. *Rare word buried in the details.* Two of the missing Exact products are TheraBreath mouthwashes. They mention "halitosis" only in their bullets, past the first 40 words the bi-encoder reads, and BM25F gives bullets a low weight. Thousands of products matching only the common word "treatment" outrank them (they sit near rank 4,300). The top 10 itself is about bad breath and mostly unjudged.

**3. `portable foot tube`** (retrieval) NDCG@10 0.00 with BM25F, 0.09 final. *Unclear query, broad labels.* It is hard to say what a "portable foot tube" is. The labels accept foot pumps, a boot dryer, a sports-ball pump and an electric air pump. The funnel returns foot pumps, a foot bath and exercise tubes, which is a fair reading.

**4. `kids toys $5 or less`** (retrieval) NDCG@10 0.00 with BM25F, 0.00 final. *Needs data the catalog doesn't have.* ESCI has no prices, so "$5 or less" can't be answered. The words still get matched: a climbing slide "5 ft or less" ranks 7th. Seven products sold under the brand Fun Little Toys also fill the list, because their title is only the brand name, which looks like a perfect short match for "kids toys".

**5. `1.75 leather belts without buckles`** (l1_cut) NDCG@10 0.25 with BM25F, 0.15 final. *Exclusion ignored.* The query wants a strap without a buckle. L1 rewards "1.75" and "leather belts", so belts with a roller buckle and a brass buckle take places 3 and 7, while a "belt strap without belt buckle" labelled Exact is at 312. Some labels are doubtful too: two of the five Exact products are belts with a slide buckle.

**6. `pointed coffee filters`** (l1_cut) NDCG@10 0.04 with BM25F, 0.09 final. *Synonym, and labels that disagree.* "Pointed" filters are cone filters, a link that no feature captures, so round and basket filters rank among them. The labels also split near-identical products: cone filters inside the top 10 are labelled Substitute or not at all, while similar ones at ranks 58 to 180 are Exact.

**7. `benchmade pocket knife replacement screws`** (l1_cut) NDCG@10 0.00 with BM25F, 0.01 final. *Brand beats product type.* Nine of the top 10 carry the word Benchmade and eight are knives, not screws. The hybrid had a pack of knife-handle screws at rank 1; L1 pushed it to 11, most likely because it lacks the brand. The metric can't see this mistake: the Exact labels went to Kershaw, SOG and Victorinox pocket knives, which are not screws or Benchmade either.

**8. `i love you cards for her`** (l2_order) NDCG@10 1.00 with BM25F, 0.50 final. *Too few labels.* Only one of 16 judged cards is labelled Exact, and the other 15, very similar romantic cards, are Irrelevant. The Exact card is third, behind two romantic birthday cards. Moving it from first to third halves the score.

**9. `kids sleep gummies without melatonin`** (l2_order) NDCG@10 0.28 with BM25F, 0.49 final. *Exclusion ignored.* Nine of the top 10 contain melatonin. The one melatonin-free product was first in dense retrieval and ends up fifth: the lexical features count "melatonin" as a match. The labels hide part of this: a gummy "with Melatonin" is labelled Exact.

**10. `seat cushion not memory foam`** (l2_order) NDCG@10 0.05 with BM25F, 0.13 final. *Exclusion ignored.* All ten results are memory-foam cushions, exactly what the query rules out. The lexical features count "memory foam" as a match. Several memory-foam cushions are also labelled Exact; if the training labels are like this, they teach the same mistake.

**11. `soclean 2 cartridge filter kit`** (regression) NDCG@10 0.94 with BM25F, 0.64 final. *Too few labels.* The two right products are in the first two places. The score drops because BM25F also had two other SoClean accessories (an adapter and a pre-wash, labelled Exact) in its top 10, and L1 replaced them with filter kits from other brands. Most shoppers would not call the new list much worse.

**12. `gift not included batteries`** (regression) NDCG@10 0.67 with BM25F, 0.14 final. *Matched the phrase, not the meaning.* Seven books titled "Batteries Not Included" or similar take the first seven places. They are also the first seven results of dense retrieval, and the rankers keep them there. BM25F did better here because it had gadgets that need batteries at the top.

**13. `4moms pack and play`** (regression) NDCG@10 0.62 with BM25F, 0.31 final. *Similar words, different product.* "Pack and play" is a type of travel cot. The bi-encoder puts a four-pack of Play-Doh at rank 6 and the final list keeps it at 4, and three swings and a bassinet by the same brand take four more places. The labels are odd as well: a mattress pad is the only Exact product, and the 4moms travel cots are Substitutes.

**14. `task chairs without arms 300 lb`** (unjudged) NDCG@10 0.07 with BM25F, 0.31 final. *Missing labels.* A good list that scores 0.31. A chair is labelled Exact in blue and unjudged in burgundy, one place below. On judged products only the score is 0.95. The "300 lb" part is mostly ignored: only three of the ten listings mention 300 at all.

**15. `magic chef mini fridge without freezer`** (unjudged) NDCG@10 0.47 with BM25F, 0.45 final. *Exclusion ignored, and hidden by the labels.* Most results are Magic Chef fridges, which looks right, and the judged-only score is 0.95. But "without freezer" is ignored: the list includes a fridge-freezer and even an upright freezer, both labelled Exact. Here the labels make the system look better than it is.

## Latency: one query, p50 / p95 ms

| stage                          | GPU          | CPU           |
|:-------------------------------|:-------------|:--------------|
| BM25F, top 1000                | 12.1 / 28.9  | 12.1 / 28.9   |
| Encode the query               | 9.6 / 10.8   | 6.4 / 6.9     |
| HNSW search, top 1000          | 1.9 / 2.8    | 1.9 / 2.8     |
| RRF, keep 500                  | 1.0 / 1.1    | 1.0 / 1.1     |
| 30 features for 500 products   | 6.3 / 8.7    | 6.3 / 8.7     |
| LambdaMART on 500              | 5.0 / 5.6    | 5.0 / 5.6     |
| Cross-encoder on 50            | 40.6 / 52.9  | 82.9 / 120.7  |
| Cross-encoder on 25            | 21.4 / 27.8  | 41.1 / 55.4   |
| Final LightGBM on 50           | 0.4 / 0.5    | 0.4 / 0.5     |
| **Whole funnel**               | **77 / 102** | **116 / 157** |
| **Whole funnel, 25 re-ranked** | **59 / 79**  | **75 / 102**  |

200 validation queries on the development Mac (M4 Pro). BM25F, HNSW, features and LightGBM use one
thread; PyTorch uses its default. "GPU" and "CPU" say where the two neural models run. The stages
are timed in separate processes and added up per query, so this is the cost of the work, not a
measured round trip. Re-ranking 25 products instead of 50 cuts the CPU p95 from
157 to 102 ms; on validation that cost
0.0005 NDCG@10 (p 0.30, phase 4 report).

## All test comparisons

| comparison                                                                      | Recall@500                          | Recall@50                           | NDCG@10                             | NDCG@10 judged                      | MRR@10 Exact                        |
|:--------------------------------------------------------------------------------|:------------------------------------|:------------------------------------|:------------------------------------|:------------------------------------|:------------------------------------|
| Dense (fine-tuned bge-small) vs BM25F                                           | +0.0296 [+0.0245, +0.0350] p=0.0001 | -0.0025 [-0.0071, +0.0022] p=0.2960 | -0.0200 [-0.0244, -0.0155] p=0.0001 | +0.0254 [+0.0207, +0.0302] p=0.0001 | -0.0218 [-0.0303, -0.0133] p=0.0001 |
| Hybrid (RRF of the two) vs Dense (fine-tuned bge-small)                         | +0.0517 [+0.0485, +0.0547] p=0.0001 | +0.0350 [+0.0329, +0.0370] p=0.0001 | +0.0299 [+0.0274, +0.0325] p=0.0001 | +0.0335 [+0.0306, +0.0364] p=0.0001 | +0.0389 [+0.0333, +0.0447] p=0.0001 |
| + LightGBM, pointwise vs Hybrid (RRF of the two)                                | same                                | +0.0321 [+0.0297, +0.0345] p=0.0001 | +0.0353 [+0.0328, +0.0378] p=0.0001 | +0.0006 [-0.0005, +0.0016] p=0.2743 | +0.0373 [+0.0321, +0.0426] p=0.0001 |
| + LightGBM, LambdaMART (L1) vs + LightGBM, pointwise                            | same                                | +0.0045 [+0.0031, +0.0059] p=0.0001 | +0.0078 [+0.0065, +0.0092] p=0.0001 | +0.0016 [+0.0009, +0.0024] p=0.0001 | +0.0114 [+0.0076, +0.0150] p=0.0001 |
| + cross-encoder score (L2) vs + LightGBM, LambdaMART (L1)                       | same                                | same                                | +0.0095 [+0.0080, +0.0111] p=0.0001 | +0.0046 [+0.0039, +0.0054] p=0.0001 | +0.0153 [+0.0113, +0.0194] p=0.0001 |
| + cross-encoder score (L2) vs BM25F                                             | +0.0813 [+0.0778, +0.0849] p=0.0001 | +0.0691 [+0.0662, +0.0721] p=0.0001 | +0.0626 [+0.0598, +0.0655] p=0.0001 | +0.0657 [+0.0626, +0.0689] p=0.0001 | +0.0810 [+0.0749, +0.0871] p=0.0001 |
| Dense (fine-tuned bge-small) vs Dense, off the shelf                            | +0.0346 [+0.0313, +0.0380] p=0.0001 | +0.0204 [+0.0174, +0.0233] p=0.0001 | +0.0161 [+0.0132, +0.0191] p=0.0001 | +0.0210 [+0.0179, +0.0241] p=0.0001 | +0.0202 [+0.0140, +0.0265] p=0.0001 |
| L1 + cross-encoder alone, fine-tuned vs L1 + cross-encoder alone, off the shelf | same                                | same                                | -0.0067 [-0.0093, -0.0039] p=0.0001 | +0.0109 [+0.0097, +0.0122] p=0.0001 | -0.0017 [-0.0075, +0.0041] p=0.5575 |
| L1 + cross-encoder alone, fine-tuned vs + LightGBM, LambdaMART (L1)             | same                                | same                                | -0.0198 [-0.0230, -0.0166] p=0.0001 | +0.0071 [+0.0058, +0.0085] p=0.0001 | -0.0150 [-0.0218, -0.0082] p=0.0001 |
| + cross-encoder score (L2) vs L1 + cross-encoder alone, fine-tuned              | same                                | same                                | +0.0294 [+0.0268, +0.0320] p=0.0001 | -0.0025 [-0.0036, -0.0015] p=0.0001 | +0.0303 [+0.0242, +0.0364] p=0.0001 |

95% intervals, no correction for the number of tests. With 10,000 resamples the smallest possible
p-value is 0.0001.
