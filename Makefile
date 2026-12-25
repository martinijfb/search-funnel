.PHONY: data test lint baselines schema web-build bm25 dense-% dense-eval train-biencoder \
	leakage ltr ablate l1-lists ce-% l2-eval test-runs latency final

data:        ## download ESCI + build splits and qrels
	uv run python -m searchfunnel.data.download
	uv run python -m searchfunnel.data.esci

test:
	uv run pytest -q

lint:
	uv run ruff check . && uv run ruff format --check .

baselines:   ## random/oracle sanity baselines on val
	uv run python -m searchfunnel.eval.baselines

schema:      ## regenerate web/lib/schema.ts from the Pydantic models
	uv run python scripts/export_schema.py
	cd web && pnpm gen:types

web-build:
	cd web && pnpm build

bm25:        ## build BM25 index, tune on val, write val/train runs
	uv run python -m searchfunnel.retrieval.bm25
	uv run python -m searchfunnel.retrieval.tune_bm25
	uv run python -m searchfunnel.retrieval.run_bm25 train

# Dense steps run as separate processes: torch (encode, queries) and faiss (index, eval)
# must never share one (see retrieval/dense.py). MODEL_PATH is set for fine-tuned models.
DENSE = uv run python -m searchfunnel.retrieval.dense
dense-%:     ## encode catalog + val queries and build HNSW for model %, e.g. make dense-bge-small
	$(DENSE) encode $* $(MODEL_PATH)
	$(DENSE) queries $* val $(MODEL_PATH)
	$(DENSE) index $*

dense-eval:  ## evaluate dense models + BM25 hybrids on val (needs dense-<model> for each)
	uv run python -m searchfunnel.retrieval.eval_dense minilm bge-small bge-small-ft

# "encoder" (default) leaves 40% of the train queries unseen for LTR; "all" is the Phase 2 model.
train-biencoder:  ## fine-tune, then: make dense-bge-small-ft60 MODEL_PATH=artifacts/models/bge-small-ft60
	uv run python -m searchfunnel.training.biencoder encoder
	$(DENSE) queries bge-small-ft60 train artifacts/models/bge-small-ft60

leakage:     ## is the bi-encoder better on queries it was fine-tuned on?
	uv run python -m searchfunnel.training.leakage_check

ltr:         ## candidates -> features -> L1 rankers (needs dense-bge-small-ft60 and bm25)
	uv run python -m searchfunnel.retrieval.candidates val ltr
	uv run python -m searchfunnel.features.build val ltr
	uv run python -m searchfunnel.ranking.train_ltr

ablate:      ## drop-one-group ablation + SHAP, then reports/phase3_ltr.md
	uv run python -m searchfunnel.ranking.ablate lambdamart_zero
	uv run python -m searchfunnel.ranking.report_ltr

# Cross-encoder (L2). Torch steps (train, score, latency) and LightGBM steps (lists, eval)
# are separate processes, like the dense steps above.
CE = uv run python -m searchfunnel.ranking.cross_encoder
L2 = uv run python -m searchfunnel.ranking.eval_l2
l1-lists:    ## L1's top 100 per query: what the cross-encoder trains on and re-ranks
	uv run python -m searchfunnel.retrieval.candidates encoder
	uv run python -m searchfunnel.features.build encoder
	uv run python -m searchfunnel.ranking.l1_lists val ltr encoder

ce-%:        ## fine-tune MiniLM with recipe % (lambda, bce, bce-top50, bce-mixed) and score val
	uv run python -m searchfunnel.training.cross_encoder ce-minilm $*
	$(CE) score ce-minilm-$* val

l2-eval:     ## compare on val, add the score to LightGBM, time it, reports/phase4_cross_encoder.md
	$(CE) score ce-minilm val
	$(CE) score ce-bge-base val 50
	$(CE) score ce-minilm-lambda ltr 50
	$(L2) compare ce-bge-base ce-minilm ce-minilm-bce-mixed ce-minilm-bce-top50 \
		ce-minilm-lambda ce-minilm-bce
	$(L2) depth ce-minilm-lambda
	$(L2) feature ce-minilm-lambda
	$(CE) latency ce-minilm-lambda ce-bge-base
	uv run python -m searchfunnel.ranking.report_l2

# Phase 5. The test split is for these tables only: never tune on what they show.
FT60 = artifacts/models/bge-small-ft60
test-runs:   ## every system's run on the test split, from the frozen configs and models
	uv run python -m searchfunnel.retrieval.run_bm25 test
	$(DENSE) queries bge-small-ft60 test $(FT60)
	$(DENSE) queries bge-small test
	uv run python -m searchfunnel.retrieval.candidates test
	uv run python -m searchfunnel.retrieval.run_dense bge-small test
	uv run python -m searchfunnel.features.build test
	uv run python -m searchfunnel.ranking.run_ltr l1 test
	uv run python -m searchfunnel.ranking.l1_lists test
	$(CE) score ce-minilm-lambda test 50
	$(CE) score ce-minilm test 50
	uv run python -m searchfunnel.ranking.run_ltr l2 test

latency:     ## time every stage on 200 val queries; run it with nothing else going on
	for part in retrieval rank torch combine; do \
		uv run python -m searchfunnel.eval.latency $$part || exit 1; done

final:       ## metrics, breakdowns, reports/phase5_final.md (needs test-runs and latency)
	uv run python -m searchfunnel.eval.final val
	uv run python -m searchfunnel.eval.final test
	$(L2) task1 test ce-minilm ce-minilm-lambda
	uv run python -m searchfunnel.eval.failures test
	uv run python -m searchfunnel.eval.report_final
