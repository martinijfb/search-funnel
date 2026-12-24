.PHONY: data test lint baselines schema web-build bm25 dense-% dense-eval train-biencoder \
	leakage ltr ablate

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
