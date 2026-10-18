# Deploy lean-rag on a new Mac

This sets up a single-machine install on macOS (Apple silicon or Intel). Everything runs locally:
- Postgres + pgvector and SearXNG run in Docker.
- The LLM and embeddings run in Ollama.
- The API and web UI run with `uv`.

It takes about 20–30 minutes, most of it downloading models.

| Port | Service |
|---|---|
| 8000 | API + web UI |
| 5433 | Postgres |
| 8888 | SearXNG (web search) |
| 11434 | Ollama |

## 1. Install the prerequisites (once)

```bash
xcode-select --install                       # provides make, git, curl
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install uv jq
brew install --cask docker-desktop ollama-app   # Docker Desktop + Ollama app
```

- Open **Docker Desktop** once and let it finish starting (whale icon in the menu bar).
- Open **Ollama** once.
- `uv` installs Python 3.13 by itself (from `.python-version`), so you don't need to install Python.

Pull the models:

```bash
ollama pull gemma4:e4b          # chat model (LLM__MODEL)
ollama pull nomic-embed-text    # embeddings, 768-d (EMBED__MODEL)
```

If most of your documents are in Vietnamese, pull `bge-m3` as the embedding model instead; step 3 has the settings.

## 2. Unpack

```bash
mkdir -p ~/apps && cd ~/apps
unzip ~/Downloads/lean-rag-src.zip          # creates lean-rag/ (+ PLAN.md, IMPLEMENTATION_PLAN.md)
cd lean-rag
```

## 3. Configure

```bash
cp .env.example .env
```

Edit `.env`:

| Setting | Value |
|---|---|
| `WEB_SEARCH__BASE_URL` | `http://localhost:8888`. **Required for web search.** If it's empty, the 🌐 toggle returns `web_search.disabled` |
| `SEARXNG_SECRET` | Add a line with a random value from `openssl rand -hex 32`. It replaces the dev-only secret in `docker/searxng/settings.yml` |
| `DEBUG_ENDPOINTS` | `false` if other people can reach this machine. The Logs panel has no authentication |
| `DEFAULT_LANGUAGE` | `vi` or `en`: the answer language used when a question's language can't be detected |

Optional:
- **bge-m3 embeddings:** run `ollama pull bge-m3`, set `EMBED__MODEL=bge-m3`, and clear `EMBED__QUERY_PREFIX` and `EMBED__DOCUMENT_PREFIX`. Choose this **before** you upload documents: a knowledge base is bound to its embedding model.
- **Claude instead of the local LLM:** set `LLM__KIND=anthropic`, `LLM__MODEL=claude-sonnet-5` and `LLM__API_KEY=sk-ant-…`.

## 4. First start

```bash
make install        # uv sync → .venv
make searxng-up     # starts SearXNG and waits until it answers JSON
make dev            # starts Postgres, runs migrations, serves the API on :8000 (auto-reload)
```

`make dev` stays in the foreground. Use a second terminal tab for the checks below.

## 5. Verify

```bash
curl -s localhost:8000/health/providers | jq '.data | {llm: .llm.available, embedding: .embedding.available, web_search: .web_search}'
```

Expected output:
- `llm: true` and `embedding: true`
- `web_search: {"configured": true, "available": true, "result_count": 5, ...}`

`make doctor` runs the same check from the CLI and prints a hint for anything that's down.

Then test in the browser:
1. `open http://localhost:8000`
2. Create a knowledge base.
3. Upload a document and wait for the **ready** badge.
4. Ask a question about the document. You should get a cited answer.
5. Turn on **🌐** next to the input and ask something current, such as today's exchange rate. The answer should list web sources, for example "N sources (M web)".
6. Open the **Logs** panel (⌘+L). A web turn shows `chat.rewrite`, `chat.web_search` and `chat.parallel_search`.

Optional test suite (the DB tests need Postgres, which `make dev` has already started):

```bash
make test
```

## 6. Day to day

| Task | Command |
|---|---|
| Start | Open Docker Desktop and Ollama, then `make searxng-up && make dev` |
| Stop the API | Ctrl-C in the `make dev` terminal |
| Stop the containers | `docker compose --profile web down`. Data is kept in the `pgdata` volume. `make db-down` alone does **not** stop SearXNG |
| Update the code | Unzip the new version over the folder (your `.env` and `data/` stay), then `make install && make migrate` |
| Back up | `docker compose exec -T postgres pg_dump -U leanrag leanrag > backup.sql`, plus the `data/uploads/` folder |
| Restore on another Mac | `docker compose exec -T postgres psql -U leanrag leanrag < backup.sql`, then copy `data/uploads/` back |

Uploaded files live in `data/uploads/` and logs in `data/logs/`. Neither is part of the source zip.

## Troubleshooting

| Symptom | Fix |
|---|---|
| **Web search isn't called:** no `chat.web_search` in the logs, and `web_search` is missing from `/health/providers` | 1. `WEB_SEARCH__BASE_URL` is empty in `.env`. 2. The API was started before `.env` changed or before a code update. Restart it: `.env` is read only at startup, and only `make dev` auto-reloads code. 3. 🌐 isn't pressed: it is off by default and remembered per browser |
| `web_search.available: false` | Run `make searxng-up`. Check `curl 'localhost:8888/search?q=test&format=json'`. If it returns 403, JSON output isn't enabled: `docker/searxng/settings.yml` needs `search.formats: [html, json]` |
| Web answers keep saying "web search unavailable" | Individual engines are being rate-limited (CAPTCHA). Doctor lists them under `unresponsive_engines`. Answers still use the KB. Wait, or disable that engine in `settings.yml` |
| `provider.llm_unavailable` / `embedding_unavailable` | Ollama isn't running, or the model isn't pulled. Run `ollama list` |
| `embedding.dimension_mismatch` | You changed `EMBED__MODEL` after indexing. Create a new KB, or re-upload the documents |
| Port already in use | `lsof -iTCP:8000 -sTCP:LISTEN` (or 5433 / 8888), then stop that process |
| Slow first answer | Ollama loads the model on first use (tens of seconds). Keep `LLM__NO_THINK_BODY` set for gemma |
| Answers stop after a word or two, `truncated: true` | The prompt filled the model's context window (Ollama serves gemma4:e4b with 4096 tokens) — happens with a large `RETRIEVAL_TOP_K` or large chunks/parents (`labs/02-eval-baseline.md`). Lower them, or raise the window: quit Ollama, `launchctl setenv OLLAMA_CONTEXT_LENGTH 8192`, reopen Ollama, then check `curl -s localhost:11434/api/ps` (`context_length`). More context uses more RAM |

## Security notes (read before sharing the machine's network)

- The API has **no authentication** yet (planned for Phase 7). Keep it on a trusted network.
- `docker-compose.yml` publishes Postgres (5433) and SearXNG (8888) on **all interfaces**. On a shared network, change these to `"127.0.0.1:5433:5432"` and `"127.0.0.1:8888:8080"`.
- Change the default Postgres password (`leanrag`) in both `docker-compose.yml` and `DATABASE_URL` before storing real data.
- With 🌐 on, the rewritten question (emails and phone numbers removed) goes to the search engines through SearXNG. Documents and KB text are never sent.
