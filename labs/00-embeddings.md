# Lab 0 — embedding intuition

**Hypothesis.** A general embedding model will (a) treat paraphrases as close, (b) *not* separate a statement
from its negation, (c) match Vietnamese↔English pairs only if it is multilingual, and (d) be hurt by
Unicode normalization differences less than keyword search is.

**Setup.** `make lab0` — 20 sentences (`labs/lab0_embeddings.py`), questions embedded as `query`, the rest as
`document`. Model: `nomic-embed-text` via Ollama (768-d, prefixes `search_query:` / `search_document:`).
Keyword overlap = Jaccard over lowercase whitespace tokens, with and without NFC normalization.
Raw output: `labs/results/lab0_nomic-embed-text.json`. Run on 2026-09-24.

## Numbers (nomic-embed-text)

| probe | cosine | kw overlap raw | kw overlap NFC |
|---|---|---|---|
| paraphrase (en) | 0.821 | 0.11 | 0.11 |
| paraphrase (vi) | 0.924 | 0.33 | 0.33 |
| cross-lingual vi↔en (leave) | 0.433 | 0.05 | 0.05 |
| cross-lingual vi↔en (contract) | 0.528 | 0.00 | 0.00 |
| cross-lingual vi↔en (expense) | 0.526 | 0.04 | 0.04 |
| **negation (en)** allowed / not allowed | **0.984** | 0.88 | 0.88 |
| **negation (vi)** được / không được | **0.987** | 0.92 | 0.92 |
| **NFC vs NFD** (same Vietnamese sentence) | **0.765** | **0.04** | **1.00** |
| accented vs unaccented Vietnamese | 0.927 | 0.04 | 0.04 |
| code vs prose (`SEC-042`) | 0.897 | 0.25 | 0.25 |
| question → answer (vi) | 0.756 | 0.17 | 0.17 |
| question → answer (en) | 0.737 | 0.19 | 0.19 |
| **question vi → answer en** | **0.319** | 0.00 | 0.00 |
| unrelated (en) | 0.443 | 0.00 | 0.00 |
| unrelated vi↔en sharing the word "pho" | 0.619 | 0.00 | 0.00 |

## Conclusions → what changes in the build

1. **Negation is invisible to the embedder (0.98+).** Retrieval will happily return "X is *not* allowed" for
   "is X allowed?" — which is fine *only if* the LLM reads the text carefully. Grounding prompt + citations
   (Phase 1) and a cross-encoder reranker (Phase 5) carry this, not the vector search.
2. **NFC normalization is mandatory, for both sides.** Same sentence in NFD drops to 0.765 cosine and keyword
   overlap collapses from 1.00 to 0.04. → Phase 1 `normalize.py` NFC-normalizes documents *and* queries.
3. **`nomic-embed-text` is English-centric.** A Vietnamese question vs. its English answer scores 0.319 — *below*
   an unrelated English pair (0.443). Cross-lingual pairs sit at ~0.43–0.53. Language dominates meaning:
   an unrelated sentence scores 0.619 against a Vietnamese one. → For Vietnamese or mixed corpora, switch to a
   multilingual model (`ollama pull bge-m3`, then `make lab0 -- --model bge-m3 --no-prefix`) and re-run this lab
   before Phase 1 ingestion; a KB is bound to its embedding model, so decide early.
4. **Accent-less Vietnamese is close in vector space (0.927) but not in keyword space (0.04).** → Phase 4's
   `unaccent` on the FTS column is worth testing (with care: it merges distinct words, e.g. *ma / má / mà / mã*).
5. **Exact codes (`SEC-042`) don't move the embedding much (0.897 vs prose).** Codes need keyword search → Phase 4.

## Open questions for the bge-m3 re-run
- Does cross-lingual question→answer rise above ~0.6, and above the unrelated baseline by a clear margin?
- Is the language-cluster effect (row "pho") gone?
- NFC vs NFD with a SentencePiece tokenizer?
