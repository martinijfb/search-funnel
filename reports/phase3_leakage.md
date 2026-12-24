# Phase 3: encoder leakage into LTR training

Exact-search Recall@500 before and after fine-tuning (encoder 7,500 queries, ltr 7,429 queries, val 2,089 queries). "Gain
minus val gain" is how much of the improvement comes from having seen the query (95%
bootstrap interval). Built by `searchfunnel.training.leakage_check`.

| model          | fine-tuned on     | query set   | seen in fine-tuning   |   base |   fine-tuned |   gain | gain minus val gain        |
|:---------------|:------------------|:------------|:----------------------|-------:|-------------:|-------:|:---------------------------|
| bge-small-ft   | all of train      | encoder     | yes                   | 0.6145 |       0.676  | 0.0614 | +0.0243 [+0.0166, +0.0322] |
| bge-small-ft   | all of train      | ltr         | yes                   | 0.6192 |       0.679  | 0.0598 | +0.0227 [+0.0151, +0.0304] |
| bge-small-ft   | all of train      | val         | no                    | 0.6213 |       0.6584 | 0.0371 | -                          |
| bge-small-ft60 | encoder part only | encoder     | yes                   | 0.6145 |       0.6702 | 0.0557 | +0.0253 [+0.0177, +0.0331] |
| bge-small-ft60 | encoder part only | ltr         | no                    | 0.6192 |       0.6592 | 0.04   | +0.0096 [+0.0021, +0.0171] |
| bge-small-ft60 | encoder part only | val         | no                    | 0.6213 |       0.6517 | 0.0304 | -                          |

**Decision.** Train queries are split by a hash of the query text: 60% ("encoder" part)
fine-tune the bi-encoder and later the cross-encoder, 40% ("ltr" part) train the LightGBM
rankers.

**What is left.** With the split, the ltr queries still gain a little more than val. They were
never trained on, so the next question is whether they are closer to the training queries than
val is, which would be an indirect leak:

|                                                              |    ltr |    val | 95% CI of gap      |
|:-------------------------------------------------------------|-------:|-------:|:-------------------|
| cosine to nearest encoder query                              | 0.6618 | 0.6667 | [-0.0109, +0.0012] |
| share with nearest cosine > 0.95                             | 0.0106 | 0.011  | [-0.0053, +0.0045] |
| share with the same word set as an encoder query             | 0.0035 | 0.0034 | [-0.0026, +0.0028] |
| share of relevant products also relevant in the encoder part | 0.1387 | 0.1405 | [-0.0112, +0.0073] |

They are not, on any of these. The most likely reading is that val is a slightly harder draw,
so the remaining gap is an upper bound on leakage, not evidence of it.
