from __future__ import annotations

import unicodedata

import pytest

from app.lang import answer_language, detect_language, language_name


@pytest.mark.parametrize(
    "text,code",
    [
        ("Nhân viên được nghỉ phép bao nhiêu ngày mỗi năm?", "vi"),
        ("Quy định về hợp đồng lao động là gì", "vi"),
        ("Chinh sach nghi phep cua cong ty la gi", "vi"),  # unaccented Vietnamese (common words)
        ("How many days of annual leave do employees get?", "en"),
        ("Le café est très élégant à Paris", "en"),  # French accents are not Vietnamese evidence
        ("年假有多少天？", "zh"),
        ("有給休暇は何日ですか", "ja"),
        ("연차는 며칠인가요", "ko"),
        ("", "en"),
        ("12345 ???", "en"),
    ],
)
def test_detect_language(text, code):
    assert detect_language(text) == code


def test_nfd_input_is_detected():
    assert detect_language(unicodedata.normalize("NFD", "Được nghỉ phép bao lâu?")) == "vi"


def test_language_names():
    assert language_name("vi") == "Vietnamese"
    assert language_name("vi-VN") == "Vietnamese"
    assert language_name("xx") == "English"
    assert answer_language("Chính sách làm thêm giờ?") == "Vietnamese"
    assert answer_language("What is the overtime policy?") == "English"
