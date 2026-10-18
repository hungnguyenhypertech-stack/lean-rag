"""Language handling. The answer language defaults to the language of the *question*
(not the UI locale, not Accept-Language) — WeKnora `middleware/language.go` keeps these
separate for the same reason. Unlike WeKnora, there is no Chinese fallback."""

from __future__ import annotations

import re
import unicodedata

LANGUAGE_NAMES: dict[str, str] = {
    "vi": "Vietnamese",
    "en": "English",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "th": "Thai",
    "ru": "Russian",
}

# Marks that (among Latin-script languages we care about) practically only Vietnamese uses,
# checked after NFD decomposition: horn (ơ ư), breve (ă), hook above (ả), dot below (ạ).
# Acute/grave/circumflex are shared with French etc., so they are *not* evidence on their own.
_VI_MARKS = {"̛", "̆", "̉", "̣"}
# Frequent function words, accented and unaccented (people often type without diacritics).
# Unaccented forms that are also common French/Spanish words ("la", "de", "con") are left out.
_VI_COMMON = {
    "là", "của", "và", "có", "không", "được", "cho", "người", "những", "các", "trong", "này",
    "với", "để", "khi", "thì", "bao", "nhiêu", "gì", "nào", "sao", "tôi", "bạn", "ngày", "năm",
    "khong", "duoc", "nguoi", "nhung", "cac", "nay", "voi", "thi", "nhieu", "gi", "nao", "toi",
    "ngay", "cua", "chinh", "sach", "cong", "ty", "phep", "nghi", "quy", "dinh",
}  # fmt: skip
_WORD = re.compile(r"\w+", re.UNICODE)


def detect_language(text: str, default: str = "en") -> str:
    """Cheap script/diacritic heuristic — good enough to pick the answer language.
    Returns an ISO-639-1 code."""
    if not text or not text.strip():
        return default
    t = unicodedata.normalize("NFC", text)
    counts = {"han": 0, "kana": 0, "hangul": 0, "thai": 0, "cyrillic": 0, "latin": 0}
    for ch in t:
        o = ord(ch)
        if 0x3040 <= o <= 0x30FF:
            counts["kana"] += 1
        elif 0x4E00 <= o <= 0x9FFF:
            counts["han"] += 1
        elif 0xAC00 <= o <= 0xD7AF:
            counts["hangul"] += 1
        elif 0x0E00 <= o <= 0x0E7F:
            counts["thai"] += 1
        elif 0x0400 <= o <= 0x04FF:
            counts["cyrillic"] += 1
        elif ch.isalpha():
            counts["latin"] += 1
    if counts["kana"]:
        return "ja"
    if counts["hangul"]:
        return "ko"
    if counts["han"] and counts["han"] >= counts["latin"] / 4:
        return "zh"
    if counts["thai"]:
        return "th"
    if counts["cyrillic"] > counts["latin"]:
        return "ru"
    if counts["latin"] == 0:
        return default

    if "đ" in t or "Đ" in t or any(ch in _VI_MARKS for ch in unicodedata.normalize("NFD", t)):
        return "vi"
    words = [w.lower() for w in _WORD.findall(t)]
    if words and sum(1 for w in words if w in _VI_COMMON) / len(words) >= 0.2:
        return "vi"
    return "en"


def language_name(code: str) -> str:
    return LANGUAGE_NAMES.get(code.split("-")[0].lower(), "English")


def answer_language(question: str, default: str = "vi") -> str:
    """Name of the language the answer should be written in."""
    return language_name(detect_language(question, default=default))
