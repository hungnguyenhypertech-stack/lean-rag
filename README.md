# Lean RAG

A lightweight, org-ready RAG service: upload documents, ask questions, get grounded, cited, streaming answers.
Python + FastAPI + Postgres/pgvector, porting the core ideas of WeKnora without its platform weight.

- Build plan: [`../PLAN.md`](../PLAN.md) · task-level plan & progress: [`../IMPLEMENTATION_PLAN.md`](../IMPLEMENTATION_PLAN.md)
- Rules for contributors (human or AI): [`AGENTS.md`](AGENTS.md)

## Quick start (local models via Ollama)

Setting up a fresh Mac from zero (prerequisites, web search, backup, troubleshooting): see [`DEPLOY.md`](DEPLOY.md).

```bash
cp .env.example .env
ollama pull nomic-embed-text      # 768-d embeddings (bge-m3 recommended for Vietnamese: `ollama pull bge-m3`)
make install
make dev                           # Postgres on :5433, API on :8000
curl -s localhost:8000/health/providers | jq
open http://localhost:8000          # web UI: create a KB, upload, ask
```

## API at a glance

| Endpoint | Purpose |
|---|---|
| `POST /kb` · `GET /kb` · `DELETE /kb/{id}?confirm=true` | knowledge bases |
| `POST /kb/{id}/documents` (multipart `file`) · `GET /kb/{id}/documents` · `GET /kb/{id}/documents/status?ids=` | upload + ingestion status |
| `POST /kb/{id}/search` `{query, top_k}` | raw chunks, no LLM |
| `POST /chunker/preview` `{text, filename?, strategy?, size?, …}` · `POST /chunker/preview/file` (multipart) | how a document would be chunked: winning tier, rejected tiers + reasons, chunks with offsets and header paths (nothing is indexed) |
| `POST /kb/{id}/chat` `{question, session_id?, web_search?}` → `events_url` | start an answer; `web_search: true` also searches the web (off by default, needs SearXNG — else `web_search.disabled`) |
| `GET /messages/{id}/events?from=N` (SSE, `Last-Event-ID`) | follow / resume an answer |
| `POST /messages/{id}/stop` | stop; partial text is kept |
| `GET /health` · `GET /health/providers` | liveness · provider doctor |

Full schema: `GET /docs`.

## Web search (optional, self-hosted SearXNG)

Questions never go to a third-party search API: lean-rag talks only to your own SearXNG.

```bash
make searxng-up                                   # docker compose --profile web, host port 8888
curl -s 'localhost:8888/search?q=test&format=json' | jq '.results | length'
echo 'WEB_SEARCH__BASE_URL=http://localhost:8888' >> .env   # then restart `make dev`
curl -s localhost:8000/health/providers | jq .data.web_search
```

Then tick 🌐 next to the question box (or send `"web_search": true`). KB search on the original question runs in
parallel with *rewrite → web search*; web results are cited with the same `[n]` markers after the KB sources, and a
failing SearXNG only degrades the answer to KB-only. Settings: `WEB_SEARCH__*`, `REWRITE__*` in `.env.example`.
If the doctor reports 0 results, it lists SearXNG's `unresponsive_engines` (CAPTCHAs, timeouts).

To use Claude instead, set `LLM__KIND=anthropic`, `LLM__MODEL=claude-sonnet-5`, `LLM__API_KEY=...`
(and optionally `SMALL_LLM__KIND=anthropic`, `SMALL_LLM__MODEL=claude-haiku-4-5`).

## Evaluation

```bash
make eval-retrieval                                  # seconds: recall@k, MRR, nDCG on eval/golden.jsonl
make eval ARGS="--label my-change --compare latest"  # + answers, LLM judge, citation checks, latency
```

Reports go to `eval/reports/` (markdown + JSON). Metrics, golden-set format and how to add items: [`eval/README.md`](eval/README.md).

## Logs & debugging

Every record is one JSON line with a `request_id`; pipeline stages use logger `trace`
(`stage`, `latency_ms`, `input_count → output_count`, top scores, `first_token_ms`, `degraded`).

| Where | What |
|---|---|
| **Logs panel** in the UI (header button, or Ctrl/⌘+L) | live tail of the last 2000 records; filter by level, source, request id, text. Each answer has a **logs** button that filters to its request. |
| `data/logs/lean-rag.log` | same records on disk, rotated 5 MB × 3 (`LOG_FILE`; a standalone worker writes `lean-rag-worker.log`) |
| stdout of `make dev` | same records |
| `GET /debug/logs?request_id=&level=&logger=&q=&after=` | the API behind the panel; disable with `DEBUG_ENDPOINTS=false` (no auth yet) |

## Status

| Phase | Scope | State |
|---|---|---|
| 0 | Foundations: config, envelope/errors, providers + doctor, schema, Lab 0 | done |
| 1 | Naive RAG end to end, streaming UX skeleton (web UI at `/`) | done — Lab 1 on real docs pending |
| W | Web search (SearXNG) + query rewriter, per request, off by default | done — Lab W pending |
| 2 | Evaluation harness: golden set, retrieval + judge metrics, citation/decline checks, reports, EXPLAIN test, Lab 2 | done |
| 3 | Structure-aware chunking: profiler → heading → recursive → fixed, validator, table header carry, parent-child, preview endpoint, Lab 3 | done |
| 4–7 | Hybrid, rerank, conversation, hardening | planned |
