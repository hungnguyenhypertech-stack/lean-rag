"""Eval harness units (no DB, no LLM): golden loading, span metrics, answer checks, judge parsing, report gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval import checks, report
from eval.golden import Evidence, GoldenError, GoldenItem, load_corpus, load_golden, span_covered
from eval.judge import Judge, parse_json_object, quote_in_sources
from eval.metrics import (
    RankedHit,
    first_cover_ranks,
    mrr,
    ndcg_at,
    percentile,
    precision_at,
    recall_at,
    retrieval_scores,
)
from tests.conftest import FakeLLM

ROOT = Path(__file__).parent.parent


def test_shipped_golden_set_resolves_against_the_corpus():
    corpus = load_corpus(ROOT / "eval" / "corpus")
    items = load_golden(ROOT / "eval" / "golden.jsonl", corpus)
    assert len(items) >= 40
    types = {i.type for i in items}
    tags = {t for i in items for t in i.tags}
    assert types == {"answerable", "not_in_docs"}
    assert {"multi_turn", "exact_term", "table", "cross_lingual"} <= tags
    assert {i.lang for i in items} >= {"vi", "en"}
    for item in items:
        for ev in item.evidence:
            assert corpus[ev.doc][ev.start : ev.end] == ev.quote


def _write(tmp_path: Path, lines: list[dict]) -> Path:
    p = tmp_path / "g.jsonl"
    p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in lines), encoding="utf-8")
    return p


def test_golden_validation_errors(tmp_path):
    corpus = {"a.md": "Nhân viên được 12 ngày phép."}
    ok = {"id": "x", "lang": "vi", "question": "q", "evidence": [{"doc": "a.md", "quote": "12 ngày phép"}]}
    items = load_golden(_write(tmp_path, [ok]), corpus)
    assert items[0].evidence[0].start == corpus["a.md"].index("12")
    with pytest.raises(GoldenError, match="not found verbatim"):
        load_golden(_write(tmp_path, [{**ok, "evidence": [{"doc": "a.md", "quote": "15 ngày"}]}]), corpus)
    with pytest.raises(GoldenError, match="not in the corpus"):
        load_golden(_write(tmp_path, [{**ok, "evidence": [{"doc": "b.md", "quote": "x"}]}]), corpus)
    with pytest.raises(GoldenError, match="need evidence"):
        load_golden(_write(tmp_path, [{**ok, "evidence": []}]), corpus)
    with pytest.raises(GoldenError, match="duplicate"):
        load_golden(_write(tmp_path, [ok, ok]), corpus)


# ---------------------------------------------------------------- metrics

EV = [Evidence("a.md", "q1", 100, 200), Evidence("a.md", "q2", 500, 540)]


def test_span_covered_needs_half_of_the_quote():
    assert span_covered("a.md", 0, 150, EV[0])  # 50 of 100 chars
    assert not span_covered("a.md", 0, 149, EV[0])
    assert not span_covered("b.md", 0, 1000, EV[0])


def test_ranking_metrics():
    ranked = [
        RankedHit("b.md", 0, 900, 900),  # irrelevant
        RankedHit("a.md", 90, 210, 120),  # covers q1
        RankedHit("a.md", 100, 200, 100),  # q1 again: no new gain
        RankedHit("a.md", 480, 560, 80),  # covers q2
    ]
    ranks = first_cover_ranks(ranked, EV)
    assert ranks == [2, 4]
    assert recall_at(ranks, 1) == 0 and recall_at(ranks, 3) == 0.5 and recall_at(ranks, 5) == 1.0
    assert mrr(ranks) == 0.5
    assert precision_at(ranked, EV, 4) == 0.75
    import math

    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at(ranked, EV, 10) == pytest.approx(dcg / idcg)
    s = retrieval_scores(ranked, EV, context_k=2)
    assert s["context_recall"] == 0.5 and s["context_chars"] == 1020 and s["recall@20"] == 1.0


def test_percentile_nearest_rank():
    assert percentile([5, 1, 3, None], 50) == 3
    assert percentile([1, 2, 3, 4], 95) == 4
    assert percentile([], 50) is None


# ---------------------------------------------------------------- checks


def test_invalid_markers_and_coverage():
    raw = "Leave is 12 days [1]. Carry over until March [2, 7]. Bonus is paid in January [12]."
    assert checks.invalid_markers(raw, 3) == [7, 12]
    assert checks.invalid_markers("Year [2023] is not a marker.", 3) == []
    answer = "Employees get 12 days of leave [1].\nUnused days expire after March.\n- Contractors follow their own service contract [2]"
    assert checks.citation_coverage(answer) == pytest.approx(2 / 3)
    assert checks.citation_coverage("OK.") is None


def test_decline_detection_uses_the_lead_sentence():
    vi = "Các nguồn không đề cập đến chương trình vay mua nhà.\n\nCác tài liệu bao gồm nghỉ phép [1][2]."
    assert checks.is_declined(vi, is_fallback=False)
    en = "The provided sources do not contain information about the dress code. They cover onboarding [1]."
    assert checks.is_declined(en, is_fallback=False)
    answer = "Employees get 12 days [1]. The policy does not mention contractors."
    assert not checks.is_declined(answer, is_fallback=False)
    assert checks.is_declined("anything", is_fallback=True)


# ---------------------------------------------------------------- judge


def test_parse_json_object_tolerates_fences_and_missing_closers():
    assert parse_json_object('```json\n{"verdict": "correct"}\n```') == {"verdict": "correct"}
    truncated = '{"claims": [{"claim": "a", "supported": true, "quote": "x y"}]\n'
    assert parse_json_object(truncated)["claims"][0]["claim"] == "a"
    with pytest.raises(ValueError):
        parse_json_object("no json here")


def test_quote_verification():
    src = ["| Bản thân kết hôn | 3 ngày | Bản sao giấy chứng nhận kết hôn |"]
    assert quote_in_sources("Bản thân kết hôn | 3 ngày", src)
    assert quote_in_sources("**bản thân kết hôn**   3 ngày", src)
    assert not quote_in_sources("Nhân viên được nghỉ 5 ngày phép năm", src)
    assert not quote_in_sources("", src)


async def test_judge_faithfulness_rejects_unverifiable_claims():
    reply = json.dumps({"claims": [
        {"claim": "3 days for marriage", "supported": True, "source": 1, "quote": "Bản thân kết hôn | 3 ngày"},
        {"claim": "made up", "supported": True, "source": 1, "quote": "twenty days of bonus leave"},
        {"claim": "wrong", "supported": False},
    ]})  # fmt: skip
    j = await Judge(FakeLLM(text=reply)).faithfulness("q", [{"n": 1, "content": "| Bản thân kết hôn | 3 ngày |"}], "a")
    assert j.score == pytest.approx(1 / 3) and j.detail["unverified"] == 1


async def test_judge_correctness_and_failsoft():
    j = await Judge(FakeLLM(text='{"verdict": "partial", "reason": "misses the cap"}')).correctness("q", "e", "a")
    assert j.score == 0.5 and j.detail["verdict"] == "partial"
    bad = await Judge(FakeLLM(text="I think it is correct")).correctness("q", "e", "a")
    assert bad.score is None and "bad JSON" in bad.error or "no JSON" in bad.error


# ---------------------------------------------------------------- report


def _rec(id_: str, type_: str = "answerable", recall10: float = 1.0, faith: float | None = 1.0, valid: bool = True, declined: bool = False) -> dict:
    scores = {k: recall10 for k in report.RETRIEVAL_KEYS} if type_ == "answerable" else None
    gen = {"answer": "x", "cited": [1], "is_fallback": False, "declined": declined, "citation_valid": valid,
           "invalid_markers": [] if valid else [9], "citation_coverage": 1.0, "ttft_ms": 100, "total_ms": 900,
           "stage_ms": {"searching": 20}, "n_refs": 5}  # fmt: skip
    if faith is not None:
        gen["faithfulness"] = {"score": faith}
    item = GoldenItem(id=id_, question="q", lang="en", type=type_)  # type: ignore[arg-type]
    return {"id": id_, "type": type_, "groups": item.groups, "question": "q", "retrieval": {"ms": 10, "scores": scores, "top": []}, "generation": gen}


def test_summary_and_gate():
    before = report.summarize([_rec("a"), _rec("b"), _rec("n", "not_in_docs", faith=None, declined=True)])
    assert before["recall@10"] == 1.0 and before["decline_accuracy"] == 1.0 and before["citation_validity"] == 1.0
    after = report.summarize([_rec("a", recall10=0.5), _rec("b", valid=False, faith=0.9), _rec("n", "not_in_docs", faith=None)])
    regs = report.regressions(before, after)
    assert any(r.startswith("recall@10") for r in regs) and any(r.startswith("citation_validity") for r in regs)
    assert any(r.startswith("faithfulness") for r in regs)  # 1.0 → 0.95 is past the 0.02 noise allowance
    assert after["decline_accuracy"] == 0.0
    assert report.regressions(before, before) == []
