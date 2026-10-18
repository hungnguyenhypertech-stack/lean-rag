"""One pass over a Markdown-ish document: line offsets, headings, tables, code fences.

Headings are ATX Markdown headings (`## 2. Leave`) or, in plain text without any Markdown heading,
"plain headings": short ALL-CAPS lines such as `1. PURPOSE` (common in .txt / PDF exports). Lines inside a
``` fence are never headings or table rows.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MD_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t#]*$")
NUMBERED = re.compile(r"^\s*\d+(?:\.\d+)*[.)]?\s+\S")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$")
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)


@dataclass(frozen=True)
class Line:
    start: int  # offset of the first char
    end: int  # offset just past the last char (excluding the newline)
    text: str
    in_fence: bool = False


@dataclass(frozen=True)
class Heading:
    line: int  # index into lines
    start: int
    level: int
    title: str
    plain: bool = False  # True = plain-text heading (ALL CAPS line), not Markdown


@dataclass(frozen=True)
class Table:
    start: int  # offset of the header row
    end: int  # end of the last row
    body_start: int  # offset of the first data row (after header + separator)
    header: str  # "header row\nseparator row\n"


@dataclass
class Structure:
    lines: list[Line] = field(default_factory=list)
    headings: list[Heading] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)
    code_chars: int = 0


def split_lines(text: str) -> list[Line]:
    out, pos, fence = [], 0, False
    for raw in text.split("\n"):
        stripped = raw.strip()
        if stripped.startswith("```"):
            out.append(Line(pos, pos + len(raw), raw, in_fence=True))
            fence = not fence
        else:
            out.append(Line(pos, pos + len(raw), raw, in_fence=fence))
        pos += len(raw) + 1
    return out


def _is_plain_heading(lines: list[Line], i: int) -> bool:
    line = lines[i]
    t = line.text.strip()
    if line.in_fence or not 3 <= len(t) <= 80 or t.endswith((".", ",", ";", ":")) or t.startswith("|"):
        return False
    letters = _LETTER.findall(t)
    if len(letters) < 3 or sum(1 for ch in letters if ch.isupper()) < 0.8 * len(letters):
        return False
    prev_blank = i == 0 or not lines[i - 1].text.strip()
    next_blank = i + 1 >= len(lines) or not lines[i + 1].text.strip()
    return prev_blank or next_blank


def scan(text: str) -> Structure:
    s = Structure(lines=split_lines(text))
    lines = s.lines
    for i, line in enumerate(lines):
        if line.in_fence:
            s.code_chars += len(line.text)
            continue
        m = MD_HEADING.match(line.text)
        if m:
            s.headings.append(Heading(i, line.start, len(m.group(1)), m.group(2).strip()))
    if not s.headings:
        for i in range(len(lines)):
            if _is_plain_heading(lines, i):
                t = lines[i].text.strip()
                level = 1 if not NUMBERED.match(t) else min(t.split()[0].rstrip(".)").count(".") + 1, 6)
                s.headings.append(Heading(i, lines[i].start, level, t, plain=True))
    i = 0
    while i < len(lines):
        if not lines[i].in_fence and lines[i].text.lstrip().startswith("|"):
            j = i
            while j + 1 < len(lines) and not lines[j + 1].in_fence and lines[j + 1].text.lstrip().startswith("|"):
                j += 1
            if j > i and _TABLE_SEP.match(lines[i + 1].text):
                body_start = lines[i + 2].start if i + 2 <= j else lines[j].end
                header = lines[i].text + "\n" + lines[i + 1].text + "\n"
                s.tables.append(Table(lines[i].start, lines[j].end, body_start, header))
            i = j + 1
        else:
            i += 1
    return s
