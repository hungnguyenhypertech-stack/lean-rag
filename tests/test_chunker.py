"""Phase 3 chunker: tiers, validator fall-through, table header carry, parent-child, tokens, preview API."""

from __future__ import annotations

import random

import httpx
import pytest

from app.config import Settings
from app.ingest.chunk.heading import breadcrumbs
from app.ingest.chunk.profiler import profile, select_tiers
from app.ingest.chunk.recursive import split_range
from app.ingest.chunk.strategy import ChunkConfig, chunk_document, document_title, index_text
from app.ingest.chunk.structure import scan
from app.ingest.chunk.tokens import chars_for_tokens, document_language, estimate_tokens
from app.ingest.chunk.validator import validate

POLICY = """# Leave policy — HR-1

Applies to all staff.

## 1. Annual leave

### 1.1 Days

Employees get 12 days of paid annual leave per year. After five years of service they get one more day.

### 1.2 Carry-over

Unused days carry over until 31 March. At most 5 days carry over.

## 2. Special leave

| Case | Days | Paperwork |
|---|---|---|
| Own wedding | 3 | Marriage certificate |
| Child's wedding | 1 | Invitation |
| Death of a parent | 3 | Death certificate |
| Moving house | 1 | None |
| Partner gives birth | 5 | Birth certificate |

## 3. Contractors

Contractors are covered by their service contract, not by this policy.
"""


def _random_doc(rng: random.Random) -> str:
    words = ["leave", "nghỉ", "phép", "năm", "policy", "12", "ngày", "contract", "hợp", "đồng", "the", "is"]
    out = []
    for s in range(rng.randint(1, 6)):
        out.append(f"{'#' * rng.randint(1, 3)} Section {s}\n")
        for _ in range(rng.randint(0, 4)):
            if rng.random() < 0.2:
                out.append("| a | b |\n|---|---|\n" + "".join(f"| {rng.choice(words)} | {i} |\n" for i in range(rng.randint(1, 30))))
            elif rng.random() < 0.1:
                out.append("```\ncode line\n```\n")
            else:
                out.append(" ".join(rng.choice(words) for _ in range(rng.randint(1, 120))) + ".\n")
            out.append("\n")
    return "".join(out).strip()


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "heading", "auto"])
@pytest.mark.parametrize("parent_child", [False, True])
def test_offsets_reproduce_the_body_for_every_tier(strategy, parent_child):
    rng = random.Random(f"{strategy}{parent_child}")
    for _ in range(40):
        text = _random_doc(rng)
        cfg = ChunkConfig(strategy=strategy, size=rng.choice([120, 300, 800]), overlap=rng.choice([0, 30]),
                          parent_child=parent_child, child_tokens=40, parent_tokens=200)  # fmt: skip
        r = chunk_document(text, cfg, "doc.md")
        assert r.chunks, text
        for c in [*r.chunks, *r.parents]:
            assert c.content[c.prefix_len :] == text[c.start_at : c.end_at]
            assert c.body.strip() == c.body and c.body
        assert [c.index for c in r.chunks] == list(range(len(r.chunks)))
        starts = [c.start_at for c in r.chunks]
        assert starts == sorted(starts)
        for c in r.chunks:
            if c.parent_index is not None:
                p = r.parents[c.parent_index]
                assert p.start_at <= c.start_at and c.end_at <= p.end_at


def test_heading_tier_breadcrumbs_and_coalescing():
    r = chunk_document(POLICY, ChunkConfig(strategy="heading", size=150, overlap=0), "leave.md")
    assert r.tier == "heading" and r.title == "Leave policy — HR-1"
    by_path = {c.header_path: c for c in r.chunks}
    # "## 1. Annual leave" has no text of its own → it opens the 1.1 chunk instead of dangling at the end of chunk 0
    days = by_path[("Leave policy — HR-1", "1. Annual leave", "1.1 Days")]
    assert days.body.startswith("## 1. Annual leave\n\n### 1.1 Days")
    assert not r.chunks[0].body.rstrip().endswith("Annual leave")
    assert any(p[-1] == "2. Special leave" for p in by_path)
    assert all(len(c.content) <= 150 + 60 for c in r.chunks)  # + carried table header
    # small neighbours sharing an ancestor are coalesced; the breadcrumb becomes their common prefix
    wide = chunk_document(POLICY, ChunkConfig(strategy="heading", size=400, overlap=0), "leave.md")
    assert len(wide.chunks) < len(r.chunks) and ("Leave policy — HR-1",) in [c.header_path for c in wide.chunks]


def test_table_header_is_carried_into_continuation_chunks():
    r = chunk_document(POLICY, ChunkConfig(strategy="heading", size=120, overlap=0), "leave.md")
    rows = [c for c in r.chunks if c.body.startswith("| ") and "Case" not in c.body]
    assert rows, [c.content for c in r.chunks]
    for c in rows:
        assert c.content.startswith("| Case | Days | Paperwork |\n|---|---|---|\n") and c.prefix_len > 0
    off = chunk_document(POLICY, ChunkConfig(strategy="heading", size=120, overlap=0, table_header=False), "leave.md")
    assert all(c.prefix_len == 0 for c in off.chunks)
    fixed = chunk_document(POLICY, ChunkConfig(strategy="fixed", size=120, overlap=0), "leave.md")
    assert all(c.prefix_len == 0 for c in fixed.chunks)  # fixed stays the Phase 1 baseline


def test_plain_text_headings_and_table_scan():
    text = "SAOMAI TECH\nREMOTE POLICY\n\n\n1. PURPOSE\n\nThis policy sets rules.\n\n2. ELIGIBILITY\n\n2.1 Staff may work remotely.\n"
    s = scan(text)
    assert [h.title for h in s.headings] == ["SAOMAI TECH", "REMOTE POLICY", "1. PURPOSE", "2. ELIGIBILITY"]
    assert all(h.plain for h in s.headings)
    t = scan(POLICY).tables[0]
    assert POLICY[t.start : t.end].startswith("| Case |") and POLICY[t.body_start :].startswith("| Own wedding")
    md = scan("# A\n\n```\n# not a heading\n| x | y |\n|---|---|\n```\n")
    assert [h.title for h in md.headings] == ["A"] and md.tables == []


def test_profiler_and_tier_selection():
    s = scan(POLICY)
    p = profile(POLICY, s, "en")
    assert p.heading_total == 6 and p.tables == 1 and p.dominant_level() == 2
    assert select_tiers(p, "auto") == ["heading", "recursive", "fixed"]
    flat = profile("just text", scan("just text"), "en")
    assert select_tiers(flat, "auto") == ["recursive", "fixed"]
    assert select_tiers(p, "fixed") == ["fixed"]


def test_validator_rules():
    assert validate([400, 380, 120], 900, 400) == (True, "")
    assert not validate([2000], 2000, 400)[0]  # single chunk for a large doc
    assert "tiny" in validate([30, 20, 10, 40, 400], 500, 400)[1]
    assert "25%" in validate([50, 60, 70, 80], 1000, 400)[1]
    assert "2×" in validate([900, 100], 1000, 400)[1]
    assert not validate([], 0, 400)[0]


def test_heading_tier_falls_through_when_sections_are_tiny():
    # Many level-1 headings with one word each share no ancestor, so they can't be coalesced → rejected.
    text = "\n\n".join(f"# Heading {i}\n\nword" for i in range(30))
    r = chunk_document(text, ChunkConfig(strategy="auto", size=400, overlap=0), "x.md")
    assert r.attempts[0].tier == "heading" and not r.attempts[0].ok and "tiny" in r.attempts[0].reason
    assert r.tier == "recursive"


def test_recursive_prefers_paragraphs_and_keeps_overlap():
    text = "A" * 50 + ".\n\n" + "B" * 50 + ".\n\n" + "C" * 50 + "."
    spans = split_range(text, 0, len(text), 110, 60)
    assert [text[s:e] for s, e in spans] == [text[:105].strip(), text[53:].strip()]


def test_parent_child_sizes_and_links():
    cfg = ChunkConfig(strategy="heading", parent_child=True, parent_tokens=150, child_tokens=30)
    r = chunk_document(POLICY, cfg, "leave.md")
    assert r.parents and any(c.parent_index is not None for c in r.chunks)
    linked = {c.parent_index for c in r.chunks if c.parent_index is not None}
    assert linked == set(range(len(r.parents)))  # every stored parent has children; single-child parents aren't stored
    assert max(len(c.body) for c in r.chunks) <= chars_for_tokens(30, "en")
    assert all(c.header_path == r.parents[c.parent_index].header_path for c in r.chunks if c.parent_index is not None)


def test_tokens_vietnamese_costs_more_than_english():
    vi = "Nhân viên được hưởng 12 ngày nghỉ phép năm có lương mỗi năm dương lịch."
    en = "Employees get twelve days of paid annual leave every calendar year, ok."
    assert document_language(vi) == "vi" and document_language(en) == "en"
    assert estimate_tokens(vi, "vi") > estimate_tokens(en, "en")
    assert chars_for_tokens(384, "vi") < chars_for_tokens(384, "en")
    assert chars_for_tokens(100, "vi", {"vi": 3.0}) == 270


def test_index_text_and_title():
    assert document_title("# Leave **policy**\n\nx", "a.md") == "Leave policy"
    assert document_title("no heading", "remote-work.txt") == "remote-work"
    assert index_text("T", ("T", "1. A"), "body") == "T > 1. A\n\nbody"
    assert index_text("T", ("Other",), "body") == "T\nOther\n\nbody"
    assert index_text("", (), "body") == "body"
    r = chunk_document(POLICY, ChunkConfig(strategy="heading", size=300), "leave.md")
    assert r.index_text(r.chunks[1], context_header=False) == r.chunks[1].content
    assert r.index_text(r.chunks[1], context_header=True).startswith("Leave policy — HR-1 > ")


def test_settings_build_chunk_config(monkeypatch):
    monkeypatch.setenv("CHUNK_STRATEGY", "auto")
    monkeypatch.setenv("CHUNK_PARENT_CHILD", "true")
    monkeypatch.setenv("CHUNK_CHARS_PER_TOKEN_VI", "3.1")
    cfg = ChunkConfig.from_settings(Settings(_env_file=None))
    assert cfg.strategy == "auto" and cfg.parent_child and cfg.ratios["vi"] == 3.1
    assert ChunkConfig.from_settings(Settings(_env_file=None, chunk_strategy="fixed")).strategy == "fixed"
    with pytest.raises(ValueError):
        chunk_document("x", ChunkConfig(strategy="nope"))


def test_breadcrumbs_follow_heading_levels():
    crumbs = breadcrumbs(scan(POLICY))
    assert crumbs[2][1] == ("Leave policy — HR-1", "1. Annual leave", "1.1 Days")
    assert crumbs[4][1] == ("Leave policy — HR-1", "2. Special leave")


# ---------------------------------------------------------------- preview API (no DB needed)


@pytest.fixture
async def client():
    from app.main import create_app

    app = create_app(Settings(_env_file=None, log_file="", chunk_strategy="auto"), providers=None, run_worker=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        yield c


async def test_preview_endpoint(client):
    r = await client.post("/chunker/preview", json={"text": POLICY, "filename": "leave.md", "size": 200})
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert d["tier"] == "heading" and d["attempts"][0]["accepted"] and d["why"] == "first tier in the chain"
    assert d["profile"]["tables"] == 1 and d["config"]["strategy"] == "auto" and d["title"] == "Leave policy — HR-1"
    c = d["chunks"][1]
    assert {"index", "start_at", "end_at", "chars", "tokens_est", "header_path", "content", "index_text"} <= set(c)
    assert POLICY[c["start_at"] : c["end_at"]] == c["content"][c["prefix_len"] :]

    r = await client.post("/chunker/preview", json={"text": "\n\n".join(f"# H{i}\n\nw" for i in range(30)), "size": 400})
    d = r.json()["data"]
    assert d["tier"] == "recursive" and d["why"].startswith("earlier tiers were rejected") and "tiny" in d["why"]

    r = await client.post("/chunker/preview", json={"text": "x" * 64_001})
    assert r.status_code == 413 and r.json()["error"]["type"] == "chunker.too_large"
    r = await client.post("/chunker/preview", json={"text": POLICY, "parent_child": True, "parent_tokens": 150, "child_tokens": 30})
    d = r.json()["data"]
    assert d["parent_count"] >= 1 and any("parent_index" in c for c in d["chunks"])


async def test_preview_file_endpoint(client):
    r = await client.post("/chunker/preview/file", files={"file": ("leave.md", POLICY.encode(), "text/markdown")}, data={"size": "200"})
    assert r.status_code == 200, r.text
    assert r.json()["data"]["tier"] == "heading"
    r = await client.post("/chunker/preview/file", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 415
