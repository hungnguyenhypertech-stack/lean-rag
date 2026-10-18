"""Streaming citation filter for `[n]` markers (the ~80-line alternative to WeKnora's handle registry,
`internal/modelcontext/citations.go:168-302`).

- `feed(delta)` returns text safe to send now; a trailing partial marker (`[`, `[1`, `[1, 2`) is held
  back until it completes, so a client never renders a half-marker.
- Markers are normalized to `[1][2]`; numbers outside 1..n_sources are dropped (fail closed).
- Numbers ≥ 100 are treated as ordinary text (years like `[2023]`), as are non-numeric brackets
  (`[link](url)`).
- `cited` lists valid source numbers in order of first use.
"""

from __future__ import annotations

import re

_FULL = re.compile(r"\[(\s*\d{1,2}(?:\s*,\s*\d{1,2})*\s*)\]")
_PARTIAL = re.compile(r"\[\s*(\d{1,2}(\s*,\s*(\d{1,2})?)*\s*)?$")
_MAX_HOLD = 24


class CitationFilter:
    def __init__(self, n_sources: int):
        self.n_sources = n_sources
        self.cited: list[int] = []
        self._pending = ""

    def _render(self, match: re.Match[str]) -> str:
        valid = []
        for part in match.group(1).split(","):
            n = int(part)
            if 1 <= n <= self.n_sources:
                valid.append(n)
                if n not in self.cited:
                    self.cited.append(n)
        return "".join(f"[{n}]" for n in dict.fromkeys(valid))

    def feed(self, delta: str) -> str:
        text = self._pending + delta
        self._pending = ""
        # Hold back a trailing partial marker.
        lb = text.rfind("[")
        if lb != -1 and len(text) - lb <= _MAX_HOLD and _PARTIAL.fullmatch(text[lb:]):
            text, self._pending = text[:lb], text[lb:]
        return _FULL.sub(self._render, text)

    def flush(self) -> str:
        text, self._pending = self._pending, ""
        return _FULL.sub(self._render, text)

    def filter_all(self, text: str) -> str:
        return self.feed(text) + self.flush()
