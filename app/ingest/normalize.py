"""Text normalization applied to documents *and* queries before indexing or matching.

Lab 0: the same Vietnamese sentence in NFD vs NFC drops to 0.77 cosine and ~0 keyword overlap,
so NFC is mandatory on both sides.
"""

from __future__ import annotations

import re
import unicodedata

# C0/C1 control chars except \t \n (and \r, handled separately); includes \x00 which Postgres rejects.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_MANY_BLANK_LINES = re.compile(r"\n{4,}")
_TRAILING_SPACE = re.compile(r"[ \t]+\n")


def decode_bytes(data: bytes) -> str:
    """UTF-8 (BOM-aware, UTF-16 if it has a UTF-16 BOM). Mostly-UTF-8 files with a few bad bytes
    keep UTF-8 with replacement chars; otherwise assume the Vietnamese Windows code page. Never raises."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    lenient = data.decode("utf-8-sig", errors="replace")
    if lenient.count("�") <= max(1, len(lenient) // 200):
        return lenient
    return data.decode("cp1258", errors="replace")


def normalize_text(text: str) -> str:
    # Drop lone surrogates / invalid code points that can't be encoded as UTF-8.
    text = text.encode("utf-8", errors="replace").decode("utf-8")
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    text = text.replace("﻿", "").replace(" ", " ")
    text = _TRAILING_SPACE.sub("\n", text)
    text = _MANY_BLANK_LINES.sub("\n\n\n", text)
    return text.strip()


def normalize_query(text: str) -> str:
    return " ".join(normalize_text(text).split())
