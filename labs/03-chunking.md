# Lab 3 — chunking that respects structure

**Hypothesis.** Fixed 800-char chunks cut tables and sections in the middle, so the evidence for table and
exact-term questions is split or diluted. Heading-aware chunks and small embedded children with larger parent
sections should put the right text in the top 5 more often, without sending much more text to the LLM.

**Setup.** Same eval set and models as Lab 2 (`labs/02-eval-baseline.md`), `RETRIEVAL_TOP_K=5`. `make lab3`
(`labs/lab3_chunking.py`): token calibration, then one retrieval-only eval per config, then full evals
(answers + verified judge) for the most promising configs. Each config gets its own KB (the eval fingerprints
all `CHUNK_*` settings). Raw results: `labs/results/lab3_calibration.json`, `labs/results/lab3_sweep.json`.
Run 2026-10-18.

## 1. Chars per token (task 3.8)

Real token counts from the embedder (Ollama `/api/embed` → `prompt_eval_count`), one corpus paragraph at a time,
least-squares fit `tokens = chars / ratio + specials`:

| language | paragraphs | chars / token (fit) | WeKnora-style estimate |
|---|---|---|---|
| vi | 56 | **2.45** | 4.0 (only a–z counted as Latin) → undercounts tokens by **39%** |
| en | 40 | 4.38 | 4.0 → overcounts by 6% (safe side) |

Defaults: `CHUNK_CHARS_PER_TOKEN_VI=2.4`, `_EN=4.2` (rounded down = conservative). A "128-token" child is
≈ 276 chars of Vietnamese but ≈ 483 chars of English. Re-calibrate after changing `EMBED__MODEL` (bge-m3's
SentencePiece vocabulary handles Vietnamese far better than nomic's WordPiece).

## 2. Retrieval sweep (top-5 context)

| config | chunks | recall@1 | recall@5 | recall@10 | MRR | nDCG@10 | context chars |
|---|---|---|---|---|---|---|---|
| fixed-800c (Phase 1) | 41 | 0.518 | 0.737 | 0.825 | 0.634 | 0.656 | 3 173 |
| fixed-256t | 47 | 0.518 | 0.789 | 0.895 | 0.653 | 0.688 | 2 969 |
| fixed-512t | 26 | 0.509 | 0.772 | 0.825 | 0.617 | 0.630 | 5 260 |
| fixed-1024t | 12 | 0.526 | 0.825 | 0.965 | 0.665 | 0.701 | 9 909 |
| recursive-800c | 40 | 0.649 | 0.754 | 0.842 | 0.695 | 0.691 | 3 106 |
| heading-800c (`auto`) | 45 | 0.632 | 0.772 | 0.842 | 0.699 | 0.700 | 2 648 |
| heading + context header | 45 | 0.614 | 0.772 | 0.807 | 0.690 | 0.682 | 2 624 |
| heading + ctx, 256t | 57 | 0.596 | 0.772 | 0.807 | 0.675 | 0.663 | 2 159 |
| heading + ctx, no table carry | 45 | 0.614 | 0.772 | 0.807 | 0.690 | 0.682 | 2 624 |
| parent-child 384 / 2048 + ctx | 37 | 0.719 | 0.825 | 0.947 | 0.787 | 0.785 | 7 932 |
| **parent-child 128 / 512 + ctx** | 99 | 0.667 | 0.842 | 0.877 | 0.739 | 0.731 | 3 945 |
| parent-child 128 / 512, no ctx | 99 | **0.754** | **0.860** | 0.895 | **0.794** | **0.777** | 3 736 |
| parent-child 256 / 768 + ctx | 54 | 0.649 | 0.825 | 0.895 | 0.734 | 0.727 | 4 719 |

By group, recall@5 baseline → parent-child 128/512 + ctx: table 0.60 → 0.87, exact-term 0.86 → 1.00,
cross-lingual 0.00 → 0.30, multi-turn 0.80 → 1.00.

## 3. Full runs (answers + judge, k = 5)

| config | correctness | faithfulness | citation validity | false declines | prompt tokens p50 / max | TTFT p50 / p95 |
|---|---|---|---|---|---|---|
| fixed-800c (Phase 1) | 0.702 | 0.988 | 1.000 | 0.246 | ≈ 1 380 / 1 690 | 1.8 s / 2.3 s |
| heading-800c | 0.711 | 1.000 | 1.000 | 0.263 | 1 248 / 1 634 | 1.6 s / 2.1 s |
| fixed-256t | 0.772 | 0.989 | 1.000 | 0.211 | – | 1.7 s / – |
| **parent-child 128 / 512 + ctx** | **0.781** | 1.000 | 1.000 | 0.211 | 1 647 / 2 003 | 2.1 s / 2.6 s |
| *(Lab 2: fixed-800c at k = 10)* | 0.763 | 1.000 | 1.000 | 0.228 | 2 502 / 2 845 | 3.0 s / 3.7 s |

Parent-child 128/512 + context header at k=5 answers better than the Phase 1 chunks at k=10, with ~35% fewer
prompt tokens and within the v1 latency target. Correctness by group: table 0.60 → 0.83, multi-turn 0.80 → 1.00.

## Findings

1. **Small embedded units win; the LLM wants a bit more around them.** 128-token children find the evidence
   (recall@1 up to 0.75); 512-token parents give the model the surrounding section. Big chunks (fixed-1024t,
   parent 2048) "win" recall@10 only by sending 2.5–3× more text and run into the 4 096-token window (Lab 2).
2. **Heading-aware splitting alone is a modest gain** (MRR 0.63 → 0.70 with 17% less context text) — the corpus
   sections are already short. It matters as the parent tier: parents follow section boundaries.
3. **Table header carry made no difference at 800 chars** (no table was split) — it only kicks in for small
   chunks, where it keeps continuation rows readable. Kept on: it costs nothing when unused.
4. **The context header is not a clear win with nomic-embed-text**: it slightly hurt heading chunks (recall@10
   0.842 → 0.807) and parent-child retrieval (MRR 0.794 without vs 0.739 with). Only the *with-header* variant
   got a full run, so the default keeps it; the no-header variant is the first thing to re-run.
5. **Cross-lingual is still the weak spot** (0.30 at best): chunking can't fix an embedder that doesn't map
   vi ↔ en (Lab 0). Next lever: `bge-m3` (re-calibrate the ratios) or translating the query.
6. Sample size: 57 answerable items, so ±1 item ≈ ±0.018 recall; judge correctness has run-to-run noise of a few
   hundredths. The parent-child gain (+0.08 correctness, +0.11 recall@5) is well above that; heading vs
   fixed-800c correctness is not.

## Conclusion

New default (`app/config.py`, `.env.example`): `CHUNK_STRATEGY=auto`, `CHUNK_PARENT_CHILD=true`,
`CHUNK_CHILD_TOKENS=128`, `CHUNK_PARENT_TOKENS=512`, `CHUNK_CONTEXT_HEADER=true`, `CHUNK_TABLE_HEADER=true`.
It only affects documents indexed after the change: re-upload existing documents (or wait for re-index, task 7.8).
Open: full run of the no-context-header variant; "5 ugly docs" through `POST /chunker/preview/file` (real PDFs).
