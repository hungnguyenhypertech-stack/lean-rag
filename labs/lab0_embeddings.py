"""Lab 0 — embedding intuition.

Embeds a small set of sentences with the configured embedder and prints:
  1. the full cosine matrix,
  2. a table of the probe pairs (paraphrase / negation / vi↔en / NFC vs NFD / unrelated),
  3. for NFC vs NFD, whether a *keyword* match (exact token equality) would still work.

Run: `make lab0` (uses EMBED__* from .env), or `uv run python -m labs.lab0_embeddings --model bge-m3 --no-prefix`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import unicodedata
from pathlib import Path

import numpy as np

from app.config import get_settings
from app.providers.factory import build_embedder

NFD = lambda s: unicodedata.normalize("NFD", s)  # noqa: E731
NFC = lambda s: unicodedata.normalize("NFC", s)  # noqa: E731

SENTENCES: list[tuple[str, str]] = [
    # id, text
    ("leave_en", "Employees get 12 days of paid annual leave per year."),
    ("leave_en_para", "Each staff member is entitled to twelve paid vacation days annually."),
    ("leave_vi", "Nhân viên được hưởng 12 ngày nghỉ phép có lương mỗi năm."),
    ("leave_vi_para", "Mỗi năm người lao động có 12 ngày phép được trả lương."),
    ("remote_allowed", "Working from home is allowed on Fridays."),
    ("remote_not_allowed", "Working from home is not allowed on Fridays."),
    ("remote_vi_allowed", "Nhân viên được phép làm việc tại nhà vào thứ Sáu."),
    ("remote_vi_not_allowed", "Nhân viên không được phép làm việc tại nhà vào thứ Sáu."),
    ("contract_nfc", NFC("Hợp đồng lao động phải được ký trước ngày bắt đầu làm việc.")),
    ("contract_nfd", NFD("Hợp đồng lao động phải được ký trước ngày bắt đầu làm việc.")),
    ("contract_en", "The employment contract must be signed before the start date."),
    ("contract_unaccented", "Hop dong lao dong phai duoc ky truoc ngay bat dau lam viec."),
    ("expense_en", "Travel expenses must be submitted within 30 days with receipts."),
    ("expense_vi", "Chi phí công tác phải được nộp trong vòng 30 ngày kèm hóa đơn."),
    ("security_en", "Passwords must be rotated every 90 days."),
    ("security_code", "Policy SEC-042 requires password rotation every 90 days."),
    ("unrelated_1", "The cafeteria serves pho on Tuesdays."),
    ("unrelated_2", "Photosynthesis converts light into chemical energy."),
    ("question_leave_vi", "Một năm tôi được nghỉ phép bao nhiêu ngày?"),
    ("question_leave_en", "How many vacation days do I get per year?"),
]

PAIRS: list[tuple[str, str, str]] = [
    ("paraphrase (en)", "leave_en", "leave_en_para"),
    ("paraphrase (vi)", "leave_vi", "leave_vi_para"),
    ("cross-lingual vi↔en", "leave_vi", "leave_en"),
    ("cross-lingual vi↔en", "contract_nfc", "contract_en"),
    ("cross-lingual vi↔en", "expense_vi", "expense_en"),
    ("negation (en)", "remote_allowed", "remote_not_allowed"),
    ("negation (vi)", "remote_vi_allowed", "remote_vi_not_allowed"),
    ("NFC vs NFD", "contract_nfc", "contract_nfd"),
    ("accented vs unaccented", "contract_nfc", "contract_unaccented"),
    ("code vs prose", "security_en", "security_code"),
    ("question→answer (vi)", "question_leave_vi", "leave_vi"),
    ("question→answer (en)", "question_leave_en", "leave_en"),
    ("question vi → answer en", "question_leave_vi", "leave_en"),
    ("unrelated", "leave_en", "unrelated_2"),
    ("unrelated (topic word 'pho')", "leave_vi", "unrelated_1"),
]


def cosine_matrix(v: np.ndarray) -> np.ndarray:
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    return v @ v.T


def token_overlap(a: str, b: str) -> float:
    ta, tb = set(a.lower().split()), set(b.lower().split())
    return len(ta & tb) / max(1, len(ta | tb))


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="override EMBED__MODEL")
    ap.add_argument("--no-prefix", action="store_true", help="ignore query/document prefixes")
    ap.add_argument("--out", default="labs/results", help="where to write the JSON result")
    args = ap.parse_args()

    cfg = get_settings().embed.model_copy()
    if args.model:
        cfg.model = args.model
    if args.no_prefix:
        cfg.query_prefix = cfg.document_prefix = ""
    emb = build_embedder(cfg)
    ids = [i for i, _ in SENTENCES]
    texts = [t for _, t in SENTENCES]
    try:
        # Questions embedded as queries, everything else as documents (asymmetric models care).
        vecs = []
        for i, t in SENTENCES:
            kind = "query" if i.startswith("question") else "document"
            vecs.append((await emb.embed([t], kind=kind))[0])
    finally:
        await emb.aclose()
    m = cosine_matrix(np.array(vecs, dtype=np.float32))
    idx = {i: n for n, i in enumerate(ids)}

    print(f"\nmodel={cfg.model} dim={len(vecs[0])} prefixes={'off' if args.no_prefix else 'on'}\n")
    short = [i[:10] for i in ids]
    print(" " * 22 + " ".join(f"{s:>10}" for s in short))
    for n, i in enumerate(ids):
        print(f"{i:>22} " + " ".join(f"{m[n, k]:10.3f}" for k in range(len(ids))))

    print("\n| probe | a | b | cosine | keyword overlap (raw) | keyword overlap (NFC) |")
    print("|---|---|---|---|---|---|")
    rows = []
    for label, a, b in PAIRS:
        ta, tb = texts[idx[a]], texts[idx[b]]
        c = float(m[idx[a], idx[b]])
        raw = token_overlap(ta, tb)
        nfc = token_overlap(unicodedata.normalize("NFC", ta), unicodedata.normalize("NFC", tb))
        rows.append({"probe": label, "a": a, "b": b, "cosine": round(c, 4), "kw_raw": round(raw, 3), "kw_nfc": round(nfc, 3)})
        print(f"| {label} | {a} | {b} | {c:.3f} | {raw:.2f} | {nfc:.2f} |")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"lab0_{cfg.model.replace('/', '_').replace(':', '_')}{'_noprefix' if args.no_prefix else ''}.json"
    path.write_text(json.dumps({"model": cfg.model, "dim": len(vecs[0]), "pairs": rows}, indent=2, ensure_ascii=False))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    asyncio.run(main())
