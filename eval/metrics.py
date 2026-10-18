"""Retrieval metrics over evidence spans (port of WeKnora `internal/application/service/metric/`:
recall, precision, MRR, nDCG — adapted to span labels instead of chunk ids) + small stat helpers.

A ranked list is a list of `RankedHit(doc, start, end)`. An evidence span counts as found by the first hit
that covers it (`span_covered`); later hits covering the same span earn no gain (duplicates and overlapping
chunks don't inflate nDCG).
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from eval.golden import Evidence, span_covered

K_VALUES = (1, 3, 5, 10, 20)


@dataclass(frozen=True)
class RankedHit:
    doc: str
    start: int
    end: int
    chars: int = 0  # length of the text sent to the LLM for this hit


def covered_spans(hit: RankedHit, evidence: Sequence[Evidence]) -> set[int]:
    return {i for i, ev in enumerate(evidence) if span_covered(hit.doc, hit.start, hit.end, ev)}


def first_cover_ranks(ranked: Sequence[RankedHit], evidence: Sequence[Evidence]) -> list[int | None]:
    """For each evidence span, the 1-based rank of the first hit covering it (None = not retrieved)."""
    ranks: list[int | None] = [None] * len(evidence)
    for rank, hit in enumerate(ranked, start=1):
        for i in covered_spans(hit, evidence):
            if ranks[i] is None:
                ranks[i] = rank
    return ranks


def recall_at(ranks: Sequence[int | None], k: int) -> float:
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else 0.0


def hit_at(ranks: Sequence[int | None], k: int) -> float:
    return 1.0 if any(r is not None and r <= k for r in ranks) else 0.0


def precision_at(ranked: Sequence[RankedHit], evidence: Sequence[Evidence], k: int) -> float:
    """Share of the top-k slots holding a hit that covers any evidence span (divided by k, not by #hits)."""
    if k <= 0:
        return 0.0
    return sum(1 for h in ranked[:k] if covered_spans(h, evidence)) / k


def mrr(ranks: Sequence[int | None]) -> float:
    found = [r for r in ranks if r is not None]
    return 1.0 / min(found) if found else 0.0


def ndcg_at(ranked: Sequence[RankedHit], evidence: Sequence[Evidence], k: int = 10) -> float:
    """Binary gains; a hit gains 1 only if it covers a span no earlier hit covered."""
    seen: set[int] = set()
    dcg = 0.0
    for i, hit in enumerate(ranked[:k]):
        new = covered_spans(hit, evidence) - seen
        if new:
            seen |= new
            dcg += 1.0 / math.log2(i + 2)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(evidence), k)))
    return dcg / ideal if ideal else 0.0


def doc_recall_at(ranked: Sequence[RankedHit], evidence: Sequence[Evidence], k: int) -> float:
    docs = {ev.doc for ev in evidence}
    found = {h.doc for h in ranked[:k]} & docs
    return len(found) / len(docs) if docs else 0.0


def retrieval_scores(ranked: Sequence[RankedHit], evidence: Sequence[Evidence], context_k: int) -> dict[str, float]:
    """All per-item retrieval numbers. `context_k` = how many hits the chat actually sends to the LLM."""
    ranks = first_cover_ranks(ranked, evidence)
    out: dict[str, float] = {}
    for k in K_VALUES:
        out[f"recall@{k}"] = recall_at(ranks, k)
    out["hit@5"] = hit_at(ranks, 5)
    out["precision@5"] = precision_at(ranked, evidence, 5)
    out["mrr"] = mrr(ranks)
    out["ndcg@10"] = ndcg_at(ranked, evidence, 10)
    out["doc_recall@5"] = doc_recall_at(ranked, evidence, 5)
    out["context_recall"] = recall_at(ranks, context_k)
    out["context_chars"] = float(sum(h.chars for h in ranked[:context_k]))
    return out


# ---------------------------------------------------------------- stats


def mean(xs: Iterable[float | None]) -> float | None:
    vals = [x for x in xs if x is not None]
    return statistics.fmean(vals) if vals else None


def percentile(xs: Iterable[float | None], p: float) -> float | None:
    """Nearest-rank percentile (p in 0..100)."""
    vals = sorted(x for x in xs if x is not None)
    if not vals:
        return None
    rank = max(1, math.ceil(p / 100 * len(vals)))
    return vals[rank - 1]
