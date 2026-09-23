.PHONY: data test lint baselines schema web-build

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
