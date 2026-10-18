"""Deterministic answer checks (no LLM): citation validity and coverage, and decline detection.

- **Validity** is measured on the *raw* model output, before `CitationFilter` drops out-of-range markers:
  the filter makes the delivered text valid by construction, so the delivered text can't tell us whether
  the model cites correctly.
- **Coverage** = share of claim sentences that carry at least one `[n]`. A claim sentence is a sentence or
  bullet with ≥ 4 words that is not a lead-in ("...:") or a decline. Heuristic; the faithfulness judge
  covers whether the citations actually support the claims.
- **Declined** = the fixed fallback ran (`is_fallback`) *or* the model's lead sentence says the sources
  don't have the answer (Lab 1 finding 2: "declined by the LLM" is not flagged as `is_fallback`). Only the
  lead counts: models often decline and then cite what the sources *do* cover ("…cover X, Y [1][2]"), and
  answers rarely open with a decline when they do answer.
"""

from __future__ import annotations

import re

_MARKER = re.compile(r"\[(\s*\d{1,2}(?:\s*,\s*\d{1,2})*\s*)\]")
_UNIT_SPLIT = re.compile(r"\n+|(?<=[.!?])\s+(?=[^\s\[])")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_WORD = re.compile(r"\w+", re.UNICODE)

DECLINE_PATTERNS = re.compile(
    r"không tìm thấy|không có thông tin|chưa có thông tin|không (?:được )?đề cập|không nêu|không chứa"
    r"|không cung cấp thông tin|không có quy định|không có dữ liệu|nằm ngoài phạm vi"
    r"|could ?n[o']t find|cannot find|can't find|unable to find|no information"
    r"|(?:do|does|did)(?: not|n't) (?:contain|mention|cover|include|specify|provide|say)"
    r"|not (?:mentioned|covered|specified|included|stated|provided)|there is no mention",
    re.IGNORECASE,
)


def markers(text: str) -> list[int]:
    out: list[int] = []
    for m in _MARKER.finditer(text or ""):
        out.extend(int(x) for x in m.group(1).split(","))
    return out


def invalid_markers(raw: str, n_sources: int) -> list[int]:
    return [n for n in markers(raw) if not 1 <= n <= n_sources]


def claim_units(answer: str) -> list[str]:
    units = []
    for part in _UNIT_SPLIT.split(answer or ""):
        part = _BULLET.sub("", part).strip()
        text_only = _MARKER.sub("", part).strip()
        if len(_WORD.findall(text_only)) < 4 or text_only.endswith(":") or DECLINE_PATTERNS.search(text_only):
            continue
        units.append(part)
    return units


def citation_coverage(answer: str) -> float | None:
    """None when the answer has no claim sentences (e.g. a decline)."""
    units = claim_units(answer)
    if not units:
        return None
    return sum(1 for u in units if _MARKER.search(u)) / len(units)


def lead_sentence(answer: str) -> str:
    for part in _UNIT_SPLIT.split(answer or ""):
        if part.strip():
            return part.strip()
    return ""


def is_declined(answer: str, is_fallback: bool) -> bool:
    if is_fallback:
        return True
    return bool(DECLINE_PATTERNS.search(lead_sentence(answer)))
