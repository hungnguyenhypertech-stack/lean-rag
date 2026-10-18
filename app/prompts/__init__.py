"""Prompt loading. Prompts live in YAML next to this file, never as inline strings (harness rule 5)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

_DIR = Path(__file__).parent


@lru_cache
def load(name: str) -> dict[str, Any]:
    return yaml.safe_load((_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


def localized(entry: dict[str, str], lang_code: str) -> str:
    return entry.get(lang_code) or entry["en"]
