# Eval harness

One command, one reproducible scorecard: `make eval` (≈ 15 min on a local 8B model; `make eval-retrieval`
takes seconds). Reports land in `eval/reports/<timestamp>-<label>.{md,json}` (git-ignored).

```bash
make eval-retrieval                                   # recall@k, MRR, nDCG — no LLM
make eval ARGS="--label my-change --compare latest"   # + answers, judges, before/after table
make eval-gate                                        # exit 1 if recall@10, faithfulness or citation validity regress
uv run python -m eval.run_eval --only table,lang:vi --set CHUNK_STRATEGY=auto --retrieval-only
```

## What is measured

| Metric | How |
|---|---|
| recall@k, MRR, nDCG@10, precision@5 | retrieval stages of the chat pipeline at depth 20, against **evidence spans** |
| context recall / context chars | the same at the configured `RETRIEVAL_TOP_K` — what the LLM actually sees, and how much text that is |
| correctness | LLM judge vs. `expected_answer`: correct 1 · partial 0.5 · incorrect/declined 0 |
| faithfulness ⛳ | LLM judge splits the answer into claims; a claim counts only if the judge **quotes** supporting words that are really in the sources |
| citation validity ⛳ | share of answers whose *raw* model output (before `CitationFilter`) has no out-of-range `[n]` |
| citation coverage | share of claim sentences with at least one `[n]` |
| not-in-docs declined / false declines | decline = `is_fallback` or a decline in the answer's lead sentence |
| TTFT / total / per-stage ms | from the `complete` event and the `status` timeline (one warm-up call first) |

⛳ = gate metric (with recall@10). The judge is the main LLM unless `EVAL_JUDGE__*` is set. Answers and
judgements vary between identical runs (sampling, a small local judge), so the gate allows a 0.02 drop on
faithfulness; retrieval is deterministic for a fixed config and gets no allowance.

## The golden set

`golden.jsonl`, one item per line — see `golden.py` for the schema. Evidence is a **verbatim quote** of the
parsed document, so labels survive re-chunking; a chunk is relevant when it covers ≥ 50% of a quote.
The loader fails loudly on a quote that isn't in the corpus.

```json
{"id": "travel-01", "lang": "vi", "tags": ["table"], "question": "…", "expected_answer": "…",
 "evidence": [{"doc": "quy-dinh-cong-tac-phi.md", "quote": "| Đà Nẵng, Hải Phòng, Cần Thơ | 250.000 đ/ngày | …"}]}
{"id": "mt-02", "lang": "en", "tags": ["multi_turn"], "history": [{"q": "…", "a": "…"}], "question": "Do I get my full salary during it?", …}
{"id": "nid-02", "lang": "en", "type": "not_in_docs", "question": "What is the dress code for client meetings?"}
```

`corpus/` is a synthetic but realistic org corpus (Vietnamese + English policies with headings, tables, codes
and one plain-text file). Replace or extend it with real documents and real questions as soon as you have
them (Lab 1) — the numbers are only as good as the set.
