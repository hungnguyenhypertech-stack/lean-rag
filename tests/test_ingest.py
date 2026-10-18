from __future__ import annotations

import random
import unicodedata

import pytest

from app.ingest.chunk.fixed import chunk_fixed
from app.ingest.normalize import decode_bytes, normalize_query, normalize_text
from app.ingest.parse import ParseError, parse_file

VI = "Nhân viên được hưởng 12 ngày nghỉ phép có lương mỗi năm. Hợp đồng lao động phải được ký trước."


# ---------------------------------------------------------------- normalize


def test_normalize_nfc_nul_and_controls():
    raw = unicodedata.normalize("NFD", "Hợp đồng") + "\x00\x07 a\r\nb c﻿\n\n\n\n\nd"
    out = normalize_text(raw)
    assert out.startswith("Hợp đồng") and unicodedata.is_normalized("NFC", out)
    assert "\x00" not in out and "\x07" not in out and "\r" not in out
    assert "b c" in out and "\n\n\n\n" not in out


def test_normalize_drops_lone_surrogates():
    assert normalize_text("a\ud800b") == "a?b"


def test_normalize_query_collapses_whitespace():
    assert normalize_query("  nghỉ\n phép  ") == "nghỉ phép"


def test_decode_bytes_encodings():
    assert decode_bytes(VI.encode("utf-8")) == VI
    assert decode_bytes("﻿".encode() + b"abc") == "abc"
    assert decode_bytes("Tiếng Việt".encode("utf-16")) == "Tiếng Việt"
    cp = "Đêm và ngày".encode("cp1258")  # characters cp1258 has precomposed
    assert decode_bytes(cp) == "Đêm và ngày"
    # mostly-UTF-8 with one bad byte stays UTF-8
    assert decode_bytes(VI.encode() + b"\xff").startswith("Nhân viên")


# ---------------------------------------------------------------- parse


def test_parse_text_and_html(tmp_path):
    p = tmp_path / "a.md"
    p.write_text("# Title\n\n" + unicodedata.normalize("NFD", VI), encoding="utf-8")
    assert parse_file(p).startswith("# Title") and "Hợp đồng" in parse_file(p)
    h = tmp_path / "b.html"
    h.write_text("<html><body><h1>Leave</h1><p>12 days</p></body></html>", encoding="utf-8")
    out = parse_file(h)
    assert "Leave" in out and "12 days" in out


def test_parse_pdf_and_encrypted_pdf(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Annual leave is 12 days.")
    ok_path = tmp_path / "ok.pdf"
    doc.save(ok_path)
    assert "Annual leave is 12 days" in parse_file(ok_path)
    enc_path = tmp_path / "enc.pdf"
    doc.save(enc_path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="owner")
    with pytest.raises(ParseError) as ei:
        parse_file(enc_path)
    assert ei.value.code == "PARSE_ENCRYPTED_PDF"


def test_parse_errors(tmp_path):
    bad = tmp_path / "x.exe"
    bad.write_bytes(b"MZ")
    with pytest.raises(ParseError) as ei:
        parse_file(bad)
    assert ei.value.code == "UNSUPPORTED_TYPE"
    empty = tmp_path / "e.txt"
    empty.write_text("  \n\x00 ")
    with pytest.raises(ParseError) as ei:
        parse_file(empty)
    assert ei.value.code == "EMPTY_TEXT"


# ---------------------------------------------------------------- chunker


def _random_text(seed: int, n_words: int) -> str:
    rnd = random.Random(seed)
    words = VI.split() + ["policy", "SEC-042", "leave.", "Điều", "khoản\n\n", "x" * 30]
    return " ".join(rnd.choice(words) for _ in range(n_words))


@pytest.mark.parametrize("seed", range(20))
def test_chunk_offsets_reproduce_text(seed):
    text = normalize_text(_random_text(seed, 50 + seed * 40))
    chunks = chunk_fixed(text, size=200, overlap=40)
    assert chunks, text
    for i, c in enumerate(chunks):
        assert c.index == i
        assert text[c.start_at : c.end_at] == c.content
        assert c.content == c.content.strip() and c.content
        assert len(c.content) <= 200
    # starts strictly increase and the whole text is covered
    assert all(b.start_at > a.start_at for a, b in zip(chunks, chunks[1:], strict=False))
    assert chunks[0].start_at == 0 and chunks[-1].end_at == len(text)
    for a, b in zip(chunks, chunks[1:], strict=False):
        gap = text[a.end_at : b.start_at]
        assert b.start_at <= a.end_at or gap.strip() == ""


def test_chunk_prefers_paragraph_breaks():
    para = "Sentence one is here. " * 15
    text = para.strip() + "\n\n" + para.strip()
    chunks = chunk_fixed(text, size=400, overlap=0)
    assert chunks[0].content.endswith("here.")


def test_chunk_handles_no_whitespace_and_small_text():
    assert [c.content for c in chunk_fixed("abc", 10, 2)] == ["abc"]
    long_word = "x" * 1000
    chunks = chunk_fixed(long_word, size=300, overlap=50)
    assert all(len(c.content) <= 300 for c in chunks) and chunks[-1].end_at == 1000
    assert chunk_fixed("", 10, 2) == []
    with pytest.raises(ValueError):
        chunk_fixed("x", 10, 10)
