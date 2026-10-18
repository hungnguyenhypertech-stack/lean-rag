# Lab 1 — break it

**Goal.** Load 20–50 real org documents, ask ~30 real questions, and classify every failure. This list drives
Phases 2–7. Also try: refresh mid-answer, press stop, kill the network.

## Setup
- Stack: `make dev` (API + in-process worker), UI at http://localhost:8000
- Models: LLM `gemma4:e4b` (Ollama, `LLM__NO_THINK_BODY={"reasoning_effort":"none"}`), embeddings `nomic-embed-text` (768-d)
- Chunking: fixed 800 chars / 100 overlap · retrieval: vector top-5, no threshold, no rerank

## Failure classes
| code | meaning | usually fixed by |
|---|---|---|
| RETRIEVE | wrong chunk retrieved (right one not in top-k) | Phase 3 chunking, Phase 4 hybrid, Phase 5 rerank, Phase 6 rewrite |
| CUT | right chunk, but the answer was cut across chunks | Phase 3 structure-aware chunking, Phase 5 neighbour merge |
| HALLUC | claim not supported by the cited source | prompt / model; Phase 2 faithfulness judge |
| AMBIG | the question itself is ambiguous | Phase 6 clarify intent |
| PARSE | text missing/garbled after parsing | parser choice; OCR (Phase 8) |
| DECLINE | answered when it should decline, or declined when the answer exists | thresholds (Phase 5), fallback (Phase 6) |
| UX | streaming / stop / reload / latency problem | Phase 1/7 |

## Question log
| # | question | lang | expected (doc § ) | result | class | notes |
|---|---|---|---|---|---|---|
| 1 | Ngày phép chưa dùng có được chuyển sang năm sau không? | vi | HR-POL-012 §1 | ✅ correct, cited [1] | — | sample doc `labs/fixtures/` |
| 2 | Do contractors get annual leave? | en | HR-POL-012 §4 | ✅ correct, cited [1] | — | cross-lingual doc (vi + en) |
| 3 | Công ty có hỗ trợ chi phí gửi xe không? | vi | not in docs | ✅ declined, listed what the docs cover | DECLINE (flag) | LLM declined but `is_fallback=false` (retrieval had hits) |
| 4 | … | | | | | |

## Findings so far (2026-09-24, sample doc only)
1. **Hidden reasoning kills TTFT.** gemma4:e4b reasons silently before answering: TTFT 18.7 s in the UI
   (466 output tokens for 214 visible chars). `reasoning_effort: "none"` on Ollama's `/v1` endpoint: TTFT
   11.3 s → **1.0 s** on the same prompt (`think: false` does nothing on `/v1`). Now default in the local profile.
2. **"Declined by the LLM" ≠ `is_fallback`.** With no retrieval threshold every question gets 5 sources, so the
   fallback path only fires on an empty KB. The model still declines correctly, but the message isn't flagged.
   → Phase 2 needs a "declined" detector for the `is_fallback` accuracy metric; Phase 5 thresholds decide when
   to skip the LLM entirely.
3. **Reload mid-answer resumes; stop keeps partial text.** Verified in the UI: reload after 1.5 s restored 137
   chars and kept streaming; stop saved 991 chars with status `stopped`.

## Conclusion
_Fill in after the real-document run: counts per failure class → which phase to prioritize._
