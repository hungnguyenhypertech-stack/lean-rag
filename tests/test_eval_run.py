"""`make eval` end to end with fake providers (skipped when Postgres is down): ingest a tiny corpus through the
API + worker, score retrieval and answers, judge, write the reports, reuse the cached KB, compare + gate."""

from __future__ import annotations

import json

import pytest

from app.providers.factory import Providers
from eval import run_eval
from tests.conftest import TEST_DSN, FakeEmbedder, FakeLLM

DOCS = {
    "leave.md": "# Leave policy\n\n## Annual leave\n\nEmployees get 12 days of paid annual leave per year.\n\n"
    "## Sick leave\n\nSick leave is 5 paid days per year with a medical certificate.\n",
    "travel.md": "# Travel policy\n\nExpense reports are due within 30 days with VAT invoices. Code FIN-007.\n",
}
GOLDEN = [
    {"id": "a1", "lang": "en", "tags": ["x"], "question": "How many days of annual leave?", "expected_answer": "12 days",
     "evidence": [{"doc": "leave.md", "quote": "Employees get 12 days of paid annual leave per year."}]},
    {"id": "a2", "lang": "en", "question": "When are expense reports due?", "expected_answer": "30 days",
     "history": [{"q": "Tell me about travel", "a": "There is a travel policy [1]."}],
     "evidence": [{"doc": "travel.md", "quote": "Expense reports are due within 30 days"}]},
    {"id": "n1", "lang": "en", "type": "not_in_docs", "question": "What is the dress code?"},
]  # fmt: skip


@pytest.fixture
def eval_env(pg, tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name, text in DOCS.items():
        (corpus / name).write_text(text, encoding="utf-8")
    golden = tmp_path / "golden.jsonl"
    golden.write_text("\n".join(json.dumps(g) for g in GOLDEN), encoding="utf-8")
    monkeypatch.setenv("EVAL_DATABASE_URL", TEST_DSN)
    monkeypatch.setenv("EVAL_UPLOAD_DIR", str(tmp_path / "uploads"))
    answer = FakeLLM(text="Employees get 12 days of leave [1] and more [7].")
    judge = FakeLLM(text='{"verdict": "correct", "reason": "ok", "claims": [{"claim": "12 days", "supported": true, "quote": "12 days of paid annual leave"}]}')
    monkeypatch.setattr(
        Providers, "from_settings",
        classmethod(lambda cls, s: cls(llm=answer, small_llm=answer, embedder=FakeEmbedder(dim=32), reranker=None)),
    )  # fmt: skip
    monkeypatch.setattr(run_eval, "build_llm", lambda cfg: judge)
    out = tmp_path / "reports"
    return ["--corpus", str(corpus), "--golden", str(golden), "--out-dir", str(out), "--quiet"], out


async def test_eval_run_end_to_end(eval_env, capsys):
    base_args, out = eval_env
    assert await run_eval.main_async(run_eval.parse_args([*base_args, "--label", "first"])) == 0
    first = json.loads(next(out.glob("*-first.json")).read_text(encoding="utf-8"))
    s = first["summary"]
    assert first["meta"]["kb"]["reused"] is False and first["meta"]["items"] == 3
    assert s["n_retrieval"] == 2 and s["recall@20"] == 1.0
    assert s["citation_validity"] == 0.0  # the fake model cites [7] of 3–5 sources in its raw output
    a1 = next(i for i in first["items"] if i["id"] == "a1")["generation"]
    assert a1["invalid_markers"] == [7] and a1["correctness"]["score"] == 1.0 and a1["faithfulness"]["score"] == 1.0
    assert "[7]" not in a1["answer"]  # …while the delivered answer was filtered
    assert (out / next(out.glob("*-first.json")).name.replace(".json", ".md")).exists()

    args = [*base_args, "--label", "second", "--retrieval-only", "--compare", "latest", "--gate"]
    assert await run_eval.main_async(run_eval.parse_args(args)) == 0  # retrieval unchanged → no regression
    second = json.loads(next(out.glob("*-second.json")).read_text(encoding="utf-8"))
    assert second["meta"]["kb"]["reused"] is True and second["summary"]["recall@10"] == s["recall@10"]
    assert "before" in capsys.readouterr().out
