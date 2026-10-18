# Lab 2 — Phase 1 baseline and the top-k sweep

**Hypothesis.** More retrieved chunks raise recall, and answer quality follows up to a point, after which
"lost in the middle" (and cost/latency) win. The Phase 1 default `top_k=5` is a guess; the eval should say
where the knee is.

**Setup.** `make eval` on `eval/golden.jsonl` (64 items: 57 answerable — 15 table, 10 cross-lingual,
7 exact-term, 5 multi-turn — and 7 not-in-docs; 35 vi / 29 en) over `eval/corpus/` (8 synthetic SaoMai Tech
policies, vi + en, 41 chunks). Fixed chunks 800/100 chars, `nomic-embed-text` 768-d, LLM and judge
`gemma4:e4b` (Ollama, `reasoning_effort: none`), no rerank, `min_score=0`. `make lab2` →
`labs/results/lab2_topk.json`; k=5 is the baseline run. Run 2026-10-18 on a 17 GB Mac.

## Baseline scorecard (k = 5)

| metric | value | | metric | value |
|---|---|---|---|---|
| recall@1 / @5 / @10 / @20 | 0.518 / 0.737 / 0.825 / 0.860 | | correctness (judge) | 0.702 |
| MRR · nDCG@10 | 0.634 · 0.656 | | faithfulness (verified judge) | 0.988 |
| precision@5 | 0.172 | | citation validity (raw output) | 1.000 |
| doc recall@5 | 0.842 | | citation coverage | 0.957 |
| TTFT p50 / p95 | 1.8 s / 2.3 s | | not-in-docs declined | 1.000 (0 via `is_fallback`) |
| total p50 / p95 | 3.1 s / 5.3 s | | answerable but declined | 0.246 |

By group (recall@5 · correctness): table 0.60 · 0.60, **cross-lingual 0.00 · 0.05**, exact-term 0.86 · 0.71,
multi-turn 0.80 · 0.80, vi 0.77 · 0.71, en 0.69 · 0.69.

## Top-k sweep

| k | recall@k in context | correctness | faithfulness | false declines | not-in-docs declined | context chars | prompt tokens p50 / max | TTFT p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| 3 | 0.719 | 0.684 | 0.976 | 0.281 | 1.000 | 1 905 | – | 0.9 s / 1.7 s |
| **5** | 0.737 | 0.702 | 0.988 | 0.246 | 1.000 | 3 173 | ≈ 1 380 / 1 690 ¹ | 1.8 s / 2.3 s |
| 10 | 0.825 | **0.763** | 1.000 | 0.228 | 1.000 | 6 346 | 2 502 / 2 845 | 3.0 s / 3.7 s |
| 20 | 0.860 | 0.430 ² | 0.920 ² | 0.035 ² | 0.429 ² | 12 638 | **4 095 / 4 095** | 5.2 s / – |

¹ from the stored messages of the baseline run (usage was added to the report afterwards).
² not quality: at k=20 the prompt fills Ollama's 4 096-token window, generation gets no room (50/64 answers
`truncated`, one answer is the single word "Thông"), and the faithfulness judge overflows too (37 judge errors).

## Findings

1. **Retrieval is the bottleneck, not generation.** Faithfulness ≈ 0.99 and citation validity 1.00 at every
   sane k; the false-decline rate (0.25) tracks the share of evidence missing from the context (1 − 0.737).
   The model declines correctly when the evidence isn't there — it just isn't there often enough.
2. **Cross-lingual retrieval is broken with nomic-embed-text** (recall@5 0.00 on 10 items — confirms Lab 0's
   0.43 cosine for vi↔en pairs). Hybrid search (Phase 4) won't fix this; a multilingual embedder (`bge-m3`) or
   a query translation/rewrite step will. Biggest single lever in the set.
3. **k=10 is the quality knee** (+0.06 correctness) but costs +1.2 s TTFT and its p95 (3.7 s) breaks the v1
   target (< 3 s). Recall@10 − recall@5 = 0.09 says a reranker over a wider pool (Phase 5) should get most of
   that gain at k=5 prices.
4. **The context window is a silent failure mode.** Ollama serves gemma4:e4b with `num_ctx=4096`; an
   over-long prompt is truncated without an error and the answer comes back cut (`truncated=true` caught it).
   Larger chunks, larger k or parent-child parents all push towards it. → follow-up: a prompt-token budget in
   `BuildPrompt` that drops the lowest-ranked sources instead of overflowing; operators can raise the window
   with `OLLAMA_CONTEXT_LENGTH` (DEPLOY.md).
5. **The local judge needs guard rails.** Unverified, gemma4:e4b approved every claim even against placeholder
   sources; requiring a quote that must be found in the sources fixed that. It also truncates its JSON — the
   parser closes dangling braces. Correctness still has noise (e.g. "correct" for a decline before decline
   detection moved to the lead sentence). A cloud judge (`EVAL_JUDGE__*`) is the better gate for merges.
6. **`is_fallback` never fires** (0 of 7 not-in-docs): with `min_score=0` every question gets 5 sources and the LLM
   declines in words. Decline detection in the eval handles it; Phase 5 thresholds decide when to skip the LLM.

## Conclusion

Keep `RETRIEVAL_TOP_K=5`. Spend the next effort on getting the right chunk into the top 5: chunking (Lab 3),
then a multilingual embedder / hybrid + rerank. Track the 4 096-token window whenever context grows.
