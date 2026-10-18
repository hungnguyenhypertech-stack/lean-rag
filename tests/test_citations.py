from __future__ import annotations

import pytest

from app.pipeline.citations import CitationFilter


def stream_through(text: str, n_sources: int, step: int) -> tuple[str, list[int], list[str]]:
    cf = CitationFilter(n_sources)
    outs = [cf.feed(text[i : i + step]) for i in range(0, len(text), step)]
    outs.append(cf.flush())
    return "".join(outs), cf.cited, outs


CASES = [
    ("Leave is 12 days [1].", 3, "Leave is 12 days [1].", [1]),
    ("A [2] and B [1][3].", 3, "A [2] and B [1][3].", [2, 1, 3]),
    ("Bad [7] ref.", 3, "Bad  ref.", []),
    ("Zero [0] ref.", 3, "Zero  ref.", []),
    ("Grouped [1, 3, 9].", 3, "Grouped [1][3].", [1, 3]),
    ("Dup [2,2].", 3, "Dup [2].", [2]),
    ("Year [2023] stays.", 3, "Year [2023] stays.", []),
    ("Link [docs](http://x) stays.", 3, "Link [docs](http://x) stays.", []),
    ("Open bracket at end [", 3, "Open bracket at end [", []),
    ("Partial at end [1", 3, "Partial at end [1", []),
    ("Array [a, b] stays.", 3, "Array [a, b] stays.", []),
    ("No sources [1].", 0, "No sources .", []),
]


@pytest.mark.parametrize("text,n,expected,cited", CASES)
@pytest.mark.parametrize("step", [1, 2, 3, 5, 100])
def test_filter_is_split_invariant(text, n, expected, cited, step):
    out, got_cited, _ = stream_through(text, n, step)
    assert out == expected
    assert got_cited == cited


def test_partial_marker_is_held_back_not_leaked():
    cf = CitationFilter(2)
    assert cf.feed("Claim [") == "Claim "
    assert cf.feed("1") == ""
    assert cf.feed("] more") == "[1] more"
    assert cf.cited == [1]


def test_long_bracket_text_is_not_held_forever():
    cf = CitationFilter(2)
    assert cf.feed("[not a citation at all") == "[not a citation at all"
