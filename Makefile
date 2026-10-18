.PHONY: help install db-up db-down searxng-up migrate dev worker test test-all lint fmt eval eval-retrieval eval-gate doctor lab0 lab2 lab3

help:  ## list targets
	@grep -E '^[a-z0-9-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

install:  ## install deps into .venv
	uv sync

db-up:  ## start Postgres + pgvector (host port 5433)
	docker compose up -d postgres
	@until docker compose exec -T postgres pg_isready -U leanrag >/dev/null 2>&1; do sleep 1; done
	@echo "postgres ready"

db-down:  ## stop Postgres (data volume kept)
	docker compose down

searxng-up:  ## start SearXNG web search (host port 8888; set WEB_SEARCH__BASE_URL=http://localhost:8888)
	docker compose --profile web up -d searxng
	@i=0; until curl -fsS 'http://localhost:8888/search?q=ping&format=json' >/dev/null 2>&1; do \
		i=$$((i+1)); if [ $$i -ge 60 ]; then echo "searxng not answering JSON on :8888 — see: docker compose logs searxng"; exit 1; fi; sleep 1; done
	@echo "searxng ready on http://localhost:8888"

migrate:  ## apply SQL migrations (idempotent)
	uv run python -m app.store.migrate

dev: db-up migrate  ## run the API with reload on :8000
	uv run uvicorn app.main:app --reload --port 8000

worker:  ## run the ingestion worker
	uv run python -m app.worker

test:  ## unit tests (DB tests auto-skip when Postgres is down)
	uv run pytest -q

test-all: db-up migrate  ## unit + DB tests
	uv run pytest -q

lint:  ## ruff check
	uv run ruff check app tests labs eval

fmt:  ## ruff format + autofix
	uv run ruff format app tests labs eval && uv run ruff check --fix app tests labs eval

eval:  ## full scorecard (retrieval + answers + LLM judge) → eval/reports/; ARGS="--compare latest --label x"
	uv run python -m eval.run_eval $(ARGS)

eval-retrieval:  ## retrieval-only scorecard (no LLM, seconds)
	uv run python -m eval.run_eval --retrieval-only $(ARGS)

eval-gate:  ## full scorecard vs the latest report; exits 1 on a gate regression (harness rule 1)
	uv run python -m eval.run_eval --compare latest --gate $(ARGS)

doctor:  ## check configured providers from the CLI
	uv run python -m app.providers.doctor

lab0:  ## Lab 0: embedding intuition (cosine matrix)
	uv run python -m labs.lab0_embeddings

lab2:  ## Lab 2: top-k sweep (3/5/10/20) on the eval set
	uv run python -m labs.lab2_topk $(ARGS)

lab3:  ## Lab 3: chunking strategies on the eval set (+ chars-per-token calibration)
	uv run python -m labs.lab3_chunking $(ARGS)
