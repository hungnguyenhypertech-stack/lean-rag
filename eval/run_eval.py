"""`make eval` — one command, one reproducible scorecard (Phase 2).

1. Ingest `eval/corpus/` into a KB of an isolated database (`EVAL_DATABASE_URL`, default `leanrag_eval`)
   through the real API + worker. The KB is cached by a fingerprint of the corpus, every chunking/embedding
   setting and the ingestion code, so re-runs with the same config skip ingestion.
2. Retrieval: run the KB-retrieval stages of the chat pipeline (`retrieval_pipeline`) for every golden item at
   depth 20 → recall@k, MRR, nDCG@10, precision@5 against the evidence spans.
3. Generation (unless `--retrieval-only`): ask every question through `POST /kb/{id}/chat` + the SSE stream
   (multi-turn items get their history seeded into the session first) → citation validity on the raw model
   output, citation coverage, decline accuracy, TTFT / total / per-stage latency, and the LLM judges
   (correctness, faithfulness) unless `--no-judge`.
4. Write `eval/reports/<ts>-<label>.{json,md}`; `--compare latest|<file.json>` adds a before/after table and
   `--gate` exits 1 on a regression of a gate metric (harness rule 1).

Overrides use the app's env names: `--set RETRIEVAL_TOP_K=10 --set CHUNK_STRATEGY=heading`.
Judge model: `EVAL_JUDGE__*` (same fields as `LLM__*`); empty `EVAL_JUDGE__MODEL` = the main LLM.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import asyncpg
import httpx
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.config import LLMSettings, Settings
from app.lang import detect_language, language_name
from app.pipeline.core import ChatContext
from app.pipeline.runner import retrieval_pipeline
from app.providers.base import LLM, ChatMessage, Completion, GenOptions, StreamChunk
from app.providers.factory import Providers, build_llm
from app.store import repo
from eval import checks, report
from eval.golden import GoldenItem, corpus_fingerprint, load_corpus, load_golden
from eval.judge import Judge
from eval.metrics import RankedHit, covered_spans, retrieval_scores

ROOT = Path(__file__).parent
APP_DIR = ROOT.parent / "app"
DEPTH = 20  # retrieval depth for recall@k curves
MIME = {".md": "text/markdown", ".txt": "text/plain", ".pdf": "application/pdf", ".html": "text/html"}


class EvalSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="EVAL_", env_file=".env", env_nested_delimiter="__", extra="ignore", env_file_encoding="utf-8"
    )

    database_url: str = "postgresql://leanrag:leanrag@localhost:5433/leanrag_eval"
    upload_dir: str = "data/eval-uploads"
    judge: LLMSettings = LLMSettings(model="")  # empty model → judge with the main LLM settings


class RecordingLLM:
    """Pass-through LLM that keeps the raw streamed text of the last `stream()` call (before the citation
    filter touches it). Items run one at a time, so "last" is the current item's answer."""

    def __init__(self, inner: LLM):
        self.inner = inner
        self.name = inner.name
        self.model = inner.model
        self.raw_parts: list[str] = []

    def reset(self) -> None:
        self.raw_parts = []

    @property
    def raw(self) -> str:
        return "".join(self.raw_parts)

    async def stream(self, messages: list[ChatMessage], opts: GenOptions = GenOptions()) -> AsyncIterator[StreamChunk]:
        self.raw_parts = []
        async for chunk in self.inner.stream(messages, opts):
            if chunk.delta:
                self.raw_parts.append(chunk.delta)
            yield chunk

    async def complete(self, messages: list[ChatMessage], opts: GenOptions = GenOptions()) -> Completion:
        return await self.inner.complete(messages, opts)

    async def aclose(self) -> None:
        await self.inner.aclose()


# ---------------------------------------------------------------- setup


def apply_overrides(pairs: list[str]) -> dict[str, str]:
    out = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            raise SystemExit(f"--set expects KEY=VALUE, got {pair!r}")
        out[key.strip().upper()] = value
    os.environ.update(out)  # same names as .env; env beats .env in pydantic-settings
    return out


def git_version() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT.parent, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=ROOT.parent, timeout=5)
        return sha.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def ingest_fingerprint(settings: Settings, corpus_dir: Path) -> str:
    """Everything that changes what gets indexed: corpus bytes, chunk*/embed settings, ingestion code."""
    h = hashlib.sha256(corpus_fingerprint(corpus_dir).encode())
    dumped = settings.model_dump()
    chunk_cfg = {k: v for k, v in sorted(dumped.items()) if k.startswith("chunk")}
    embed = {k: v for k, v in dumped["embed"].items() if k not in ("api_key", "timeout_s", "batch_size")}
    h.update(json.dumps([chunk_cfg, embed], sort_keys=True, default=str).encode())
    for p in sorted((APP_DIR / "ingest").rglob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


async def ensure_database(dsn: str, admin_dsn: str) -> None:
    try:
        conn = await asyncpg.connect(dsn, timeout=5)
        await conn.close()
        return
    except asyncpg.InvalidCatalogNameError:
        pass
    name = dsn.rsplit("/", 1)[-1].split("?")[0]
    admin = await asyncpg.connect(admin_dsn, timeout=5)
    try:
        await admin.execute(f'CREATE DATABASE "{name}"')
    finally:
        await admin.close()


async def ensure_kb(c: httpx.AsyncClient, corpus_dir: Path, name: str, fresh: bool, log: Any) -> tuple[str, bool]:
    """Returns (kb_id, reused)."""
    files = sorted(p for p in corpus_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    for kb in await repo.list_kbs():
        if kb["name"] != name:
            continue
        docs = await repo.list_documents(kb["id"])
        if not fresh and len(docs) == len(files) and all(d["status"] == "ready" for d in docs) and \
                {d["filename"] for d in docs} == {p.name for p in files}:  # fmt: skip
            return kb["id"], True
        await c.delete(f"/kb/{kb['id']}", params={"confirm": "true"})
    r = await c.post("/kb", json={"name": name, "description": "make eval corpus (auto-generated)"})
    r.raise_for_status()
    kb_id = r.json()["data"]["id"]
    ids = []
    for p in files:
        r = await c.post(f"/kb/{kb_id}/documents", files={"file": (p.name, p.read_bytes(), MIME.get(p.suffix, "text/plain"))})
        r.raise_for_status()
        ids.append(r.json()["data"]["id"])
    log(f"ingesting {len(files)} documents into {name} …")
    deadline = time.monotonic() + 900
    while True:
        r = await c.get(f"/kb/{kb_id}/documents/status", params={"ids": ",".join(ids)})
        states = r.json()["data"]
        failed = [s for s in states if s["status"] == "failed"]
        if failed:
            raise SystemExit(f"ingestion failed: {failed}")
        if all(s["status"] == "ready" for s in states):
            return kb_id, False
        if time.monotonic() > deadline:
            raise SystemExit(f"ingestion timed out: {states}")
        await asyncio.sleep(0.5)


# ---------------------------------------------------------------- per item


async def _noop_emit(_type: str, _data: dict[str, Any]) -> None:
    return None


async def run_retrieval(item: GoldenItem, settings: Settings, providers: Providers, kb_id: str) -> dict[str, Any]:
    deep = settings.model_copy(update={"retrieval_top_k": DEPTH})
    code = detect_language(item.question, default=settings.default_language)
    ctx = ChatContext(
        settings=deep, providers=providers, kb_id=kb_id, session_id="eval", message_id=f"eval:{item.id}",
        question=item.question, history=list(item.history), language_code=code, language=language_name(code),
    )  # fmt: skip
    t0 = time.perf_counter()
    await retrieval_pipeline().run(ctx, _noop_emit)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    ranked = [RankedHit(h.filename, h.start_at, h.end_at, len(h.content)) for h in ctx.hits]
    out: dict[str, Any] = {"ms": ms, "query": ctx.search_query}
    if item.answerable:
        out["scores"] = retrieval_scores(ranked, item.evidence, settings.retrieval_top_k)
    out["top"] = [
        {"doc": h.filename, "chunk_index": h.chunk_index, "start": h.start_at, "end": h.end_at,
         "score": round(h.score, 4), "relevant": bool(covered_spans(r, item.evidence))}
        for h, r in zip(ctx.hits[:5], ranked, strict=False)
    ]  # fmt: skip
    return out


def parse_sse(text: str) -> list[dict[str, Any]]:
    events = []
    for block in text.split("\n\n"):
        ev: dict[str, Any] = {}
        for line in block.splitlines():
            if line.startswith("event: "):
                ev["type"] = line[7:]
            elif line.startswith("data: "):
                ev["data"] = json.loads(line[6:])
        if "type" in ev:
            events.append(ev)
    return events


async def seed_session(kb_id: str, history: list[tuple[str, str]]) -> str:
    s = await repo.create_session(kb_id)
    for q, a in history:
        _, asst = await repo.create_turn(s["id"], q, None)
        await repo.finalize_message(asst["id"], content=a, status="done")
    return s["id"]


async def run_generation(
    item: GoldenItem, c: httpx.AsyncClient, kb_id: str, recorder: RecordingLLM, judge: Judge | None
) -> dict[str, Any]:
    session_id = await seed_session(kb_id, item.history) if item.history else None
    recorder.reset()
    r = await c.post(f"/kb/{kb_id}/chat", json={"question": item.question, "session_id": session_id})
    r.raise_for_status()
    events = parse_sse((await c.get(r.json()["data"]["events_url"])).text)
    refs = next((e["data"]["references"] for e in events if e["type"] == "references"), [])
    done = next((e["data"] for e in events if e["type"] == "complete"), None)
    err = next((e["data"] for e in events if e["type"] == "error"), None)
    stage_ms = {e["data"]["stage"]: e["data"].get("ms") for e in events if e["type"] == "status" and e["data"].get("state") == "done"}
    if done is None:
        return {"error": (err or {}).get("type", "no complete event"), "stage_ms": stage_ms}

    answer, cited, is_fallback = done["final_content"], done["cited"], done["is_fallback"]
    raw = recorder.raw if not is_fallback else ""
    declined = checks.is_declined(answer, is_fallback)
    out: dict[str, Any] = {
        "answer": answer, "n_refs": len(refs), "cited": cited, "is_fallback": is_fallback, "declined": declined,
        "truncated": done["truncated"], "ttft_ms": done.get("first_token_ms"), "total_ms": done.get("total_ms"),
        "stage_ms": stage_ms, "degraded": done.get("degraded", []),
        "sources": [{"n": s["n"], "doc": s.get("filename"), "chunk_index": s.get("chunk_index")} for s in refs],
        "input_tokens": (done.get("usage") or {}).get("input_tokens"),
    }  # fmt: skip
    if not is_fallback:
        bad = checks.invalid_markers(raw, len(refs))
        out["invalid_markers"] = bad
        out["citation_valid"] = not bad
        out["citation_coverage"] = None if declined else checks.citation_coverage(answer)
    if judge is not None and item.answerable:
        if declined:
            out["correctness"] = {"score": 0.0, "verdict": "declined"}
        else:
            j = await judge.correctness(item.question, item.expected_answer, answer)
            out["correctness"] = {"score": j.score, **j.detail, **({"error": j.error} if j.error else {})}
    if judge is not None and not declined and answer:
        j = await judge.faithfulness(item.question, refs, answer)
        out["faithfulness"] = {"score": j.score, **j.detail, **({"error": j.error} if j.error else {})}
    return out


# ---------------------------------------------------------------- main


def select(items: list[GoldenItem], only: str | None, limit: int | None) -> list[GoldenItem]:
    if only:
        keys = {k.strip() for k in only.split(",") if k.strip()}
        items = [i for i in items if i.id in keys or keys & set(i.groups)]
    return items[:limit] if limit else items


async def main_async(args: argparse.Namespace) -> int:
    overrides = apply_overrides(args.set)
    from app.main import create_app  # after the overrides: the app reads settings at import

    ev = EvalSettings()
    base = Settings()
    settings = Settings(
        database_url=ev.database_url, upload_dir=ev.upload_dir, log_file="", log_level="INFO" if args.verbose else "WARNING",
        debug_endpoints=False, run_worker_in_process=True,
    )  # fmt: skip
    log = (lambda msg: print(msg, file=sys.stderr)) if not args.quiet else (lambda msg: None)
    corpus_dir, golden_path = Path(args.corpus), Path(args.golden)
    corpus = load_corpus(corpus_dir)
    items = select(load_golden(golden_path, corpus), args.only, args.limit)
    if not items:
        raise SystemExit("no golden items selected")

    await ensure_database(settings.database_url, base.database_url)
    from app.store.migrate import migrate

    await migrate(settings.database_url)
    providers = Providers.from_settings(settings)
    recorder = RecordingLLM(providers.llm)
    providers.llm = recorder  # small_llm (rewriter) keeps the unwrapped instance
    judge_cfg = ev.judge if ev.judge.model else settings.llm
    judge_llm = build_llm(judge_cfg) if (not args.retrieval_only and not args.no_judge) else None
    judge = Judge(judge_llm) if judge_llm else None

    fingerprint = ingest_fingerprint(settings, corpus_dir)
    kb_name = f"eval:{fingerprint}"
    app = create_app(settings, providers=providers, run_worker=True)
    records: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://eval", timeout=600) as c:
                kb_id, reused = await ensure_kb(c, corpus_dir, kb_name, args.fresh_kb, log)
                kb = await repo.get_kb(kb_id)
                chunk_count = await _chunk_count(kb_id)
                log(f"KB {kb_name} ({'cached' if reused else 'ingested'}): {chunk_count} chunks, {kb['embedding_model']} {kb['embedding_dim']}-d")
                if not args.retrieval_only:
                    await warm_up(recorder.inner)
                for n, item in enumerate(items, start=1):
                    rec: dict[str, Any] = {
                        "id": item.id, "type": item.type, "lang": item.lang, "tags": item.tags, "groups": item.groups,
                        "question": item.question, "expected_answer": item.expected_answer,
                    }  # fmt: skip
                    rec["retrieval"] = await run_retrieval(item, settings, providers, kb_id)
                    if not args.retrieval_only:
                        rec["generation"] = await run_generation(item, c, kb_id, recorder, judge)
                    records.append(rec)
                    log(f"  [{n:>3}/{len(items)}] {item.id:<12} {_progress(rec)}")
    finally:
        if judge_llm is not None:
            await judge_llm.aclose()

    meta = {
        "label": args.label,
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "git": git_version(),
        "mode": "retrieval-only" if args.retrieval_only else ("no-judge" if args.no_judge else "full"),
        "items": len(items),
        "overrides": overrides,
        "duration_s": round(time.perf_counter() - started, 1),
        "kb": {"name": kb_name, "reused": reused, "chunks": chunk_count, "embedding_model": kb["embedding_model"], "embedding_dim": kb["embedding_dim"]},
        "config": {
            "llm": f"{settings.llm.kind}:{settings.llm.model}",
            "judge": f"{judge_cfg.kind}:{judge_cfg.model}" if judge else None,
            "embed": f"{settings.embed.kind}:{settings.embed.model}",
            "retrieval_top_k": settings.retrieval_top_k, "candidate_pool": settings.candidate_pool,
            "min_score": settings.min_score, "rewrite_for_kb": settings.rewrite.enabled and settings.rewrite.for_kb,
            "chunk": {k: v for k, v in sorted(settings.model_dump().items()) if k.startswith("chunk")},
            "rerank": settings.rerank.enabled,
        },
        "golden": {"path": str(golden_path), "sha256": hashlib.sha256(golden_path.read_bytes()).hexdigest()[:12]},
        "corpus": {"path": str(corpus_dir), "docs": len(corpus), "sha256": corpus_fingerprint(corpus_dir)[:12]},
    }  # fmt: skip
    summary = report.summarize(records)
    out_dir = Path(args.out_dir)
    baseline = report.load_baseline(args.compare, out_dir) if args.compare else None
    result = {"meta": meta, "summary": summary, "items": records}
    json_path, md_path = report.write(result, out_dir, baseline)
    print(report.console_summary(result, baseline))
    print(f"\nreport: {md_path}\n        {json_path}")
    if args.gate and baseline is not None:
        regressions = report.regressions(baseline["summary"], summary)
        if regressions:
            print("GATE FAILED: " + ", ".join(regressions))
            return 1
    return 0


async def warm_up(llm: LLM) -> None:
    """Load the model before the first timed item (a cold local model adds ~15 s to the first TTFT)."""
    try:
        await llm.complete([ChatMessage("user", "Reply with OK.")], GenOptions(temperature=0.0, max_tokens=5))
    except Exception:  # noqa: BLE001 — a failing LLM shows up in the first item anyway
        pass


async def _chunk_count(kb_id: str) -> int:
    """Embedded (searchable) chunks; parent rows of parent-child chunking have no embedding."""
    from app.store.db import pool

    return await pool().fetchval("SELECT count(*) FROM chunks WHERE kb_id = $1 AND dim IS NOT NULL", uuid.UUID(kb_id))


def _progress(rec: dict[str, Any]) -> str:
    parts = []
    s = rec["retrieval"].get("scores")
    if s:
        parts.append(f"R@5={s['recall@5']:.2f} R@10={s['recall@10']:.2f}")
    g = rec.get("generation")
    if g:
        if "error" in g:
            parts.append(f"ERROR {g['error']}")
        else:
            parts.append("declined" if g["declined"] else f"cited={g['cited']}")
            for key in ("correctness", "faithfulness"):
                if g.get(key) and g[key].get("score") is not None:
                    parts.append(f"{key[:4]}={g[key]['score']:.2f}")
            if g.get("ttft_ms") is not None:
                parts.append(f"ttft={g['ttft_ms']}ms")
    return "  ".join(parts)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="make eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--golden", default=str(ROOT / "golden.jsonl"))
    p.add_argument("--corpus", default=str(ROOT / "corpus"))
    p.add_argument("--out-dir", default=str(ROOT / "reports"))
    p.add_argument("--label", default="run", help="short name for this run (goes in the file name)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="settings override, env-style (repeatable)")
    p.add_argument("--retrieval-only", action="store_true", help="skip generation and judging (fast, no LLM)")
    p.add_argument("--no-judge", action="store_true", help="generate answers but skip the LLM judges")
    p.add_argument("--only", help="comma-separated item ids or groups (tags, type, lang:vi)")
    p.add_argument("--limit", type=int)
    p.add_argument("--compare", help="'latest' or a report .json to diff against")
    p.add_argument("--gate", action="store_true", help="exit 1 when a gate metric regresses vs --compare")
    p.add_argument("--fresh-kb", action="store_true", help="re-ingest even if a matching KB exists")
    p.add_argument("--verbose", action="store_true", help="app logs at INFO (trace lines)")
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    sys.exit(asyncio.run(main_async(parse_args(argv))))


if __name__ == "__main__":
    main()
