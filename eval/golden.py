"""Golden set: `eval/golden.jsonl`, one JSON object per line.

    {"id": "leave-02", "lang": "vi", "type": "answerable", "tags": ["table"],
     "history": [{"q": "...", "a": "..."}],            # optional: earlier turns (multi-turn items)
     "question": "...", "expected_answer": "...",
     "evidence": [{"doc": "chinh-sach-nghi-phep.md", "quote": "verbatim text from the document"}]}

- `type`: `answerable` (default) or `not_in_docs` (the assistant must decline; no evidence).
- Evidence is a *verbatim quote* of the parsed document, not a chunk id, so labels survive re-chunking
  (Phase 3 compares chunkers on the same set). The loader parses each corpus file exactly like ingestion
  does (`parse_file`) and resolves each quote to character offsets; a quote that is not found is an error.
- A retrieved chunk is relevant to a piece of evidence when its `[start_at, end_at)` covers at least half of
  the quote (`span_covered`).
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from app.ingest.parse import parse_file

ItemType = Literal["answerable", "not_in_docs"]
MIN_COVER = 0.5  # share of the quote a chunk must contain to count as relevant


@dataclass(frozen=True)
class Evidence:
    doc: str
    quote: str
    start: int = -1  # offsets into the parsed document text
    end: int = -1


@dataclass
class GoldenItem:
    id: str
    question: str
    lang: str
    type: ItemType = "answerable"
    expected_answer: str = ""
    tags: list[str] = field(default_factory=list)
    history: list[tuple[str, str]] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return self.type == "answerable"

    @property
    def groups(self) -> list[str]:
        """Breakdown keys: type, language and every tag."""
        return [self.type, f"lang:{self.lang}", *self.tags]


class GoldenError(ValueError):
    pass


def span_covered(hit_doc: str, hit_start: int, hit_end: int, ev: Evidence) -> bool:
    if hit_doc != ev.doc:
        return False
    overlap = min(hit_end, ev.end) - max(hit_start, ev.start)
    return overlap >= MIN_COVER * (ev.end - ev.start)


def load_corpus(corpus_dir: Path) -> dict[str, str]:
    """filename → parsed, normalized text (what ingestion sees)."""
    files = sorted(p for p in corpus_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    if not files:
        raise GoldenError(f"no documents in {corpus_dir}")
    return {p.name: parse_file(p) for p in files}


def corpus_fingerprint(corpus_dir: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(corpus_dir.iterdir()):
        if p.is_file() and not p.name.startswith("."):
            h.update(p.name.encode())
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def _parse_line(obj: dict, where: str) -> GoldenItem:
    for key in ("id", "question", "lang"):
        if not isinstance(obj.get(key), str) or not obj[key].strip():
            raise GoldenError(f"{where}: missing '{key}'")
    type_ = obj.get("type", "answerable")
    if type_ not in ("answerable", "not_in_docs"):
        raise GoldenError(f"{where}: type must be answerable or not_in_docs, got {type_!r}")
    history = []
    for turn in obj.get("history", []):
        if not (isinstance(turn, dict) and isinstance(turn.get("q"), str) and isinstance(turn.get("a"), str)):
            raise GoldenError(f"{where}: history turns need 'q' and 'a'")
        history.append((turn["q"], turn["a"]))
    evidence = [Evidence(doc=e["doc"], quote=unicodedata.normalize("NFC", e["quote"])) for e in obj.get("evidence", [])]
    if type_ == "answerable" and not evidence:
        raise GoldenError(f"{where}: answerable items need evidence")
    if type_ == "not_in_docs" and evidence:
        raise GoldenError(f"{where}: not_in_docs items must not have evidence")
    return GoldenItem(
        id=obj["id"], question=obj["question"], lang=obj["lang"], type=type_,
        expected_answer=obj.get("expected_answer", ""), tags=list(obj.get("tags", [])),
        history=history, evidence=evidence,
    )  # fmt: skip


def resolve_evidence(item: GoldenItem, corpus: dict[str, str]) -> GoldenItem:
    resolved = []
    for ev in item.evidence:
        text = corpus.get(ev.doc)
        if text is None:
            raise GoldenError(f"{item.id}: evidence doc '{ev.doc}' is not in the corpus")
        start = text.find(ev.quote)
        if start == -1:
            raise GoldenError(f"{item.id}: quote not found verbatim in {ev.doc}: {ev.quote[:80]!r}")
        resolved.append(Evidence(ev.doc, ev.quote, start, start + len(ev.quote)))
    item.evidence = resolved
    return item


def load_golden(path: Path, corpus: dict[str, str]) -> list[GoldenItem]:
    items: list[GoldenItem] = []
    seen: set[str] = set()
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise GoldenError(f"{path.name}:{n}: bad JSON ({e})") from None
        item = resolve_evidence(_parse_line(obj, f"{path.name}:{n}"), corpus)
        if item.id in seen:
            raise GoldenError(f"{path.name}:{n}: duplicate id {item.id}")
        seen.add(item.id)
        items.append(item)
    return items
