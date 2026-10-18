"""Validator (task 3.5; WeKnora `chunker/validator.go`): reject a tier's output when it is obviously broken,
so the strategy falls through to the next tier. Deliberately permissive — plausible variation passes."""

from __future__ import annotations

TINY = 50  # chars


def validate(lengths: list[int], total_chars: int, target: int) -> tuple[bool, str]:
    """`lengths` = content length of each chunk, in order."""
    if not lengths:
        return False, "no chunks produced"
    if len(lengths) == 1 and total_chars > 2 * target:
        return False, "single chunk for a document > 2× target"
    tiny = sum(1 for n in lengths[:-1] if n < TINY)  # a short tail is normal
    if tiny > len(lengths) / 4 and tiny > 2:
        return False, f"too many tiny chunks ({tiny} of {len(lengths)} < {TINY} chars)"
    if max(lengths) < target / 4 and total_chars > target:
        return False, "largest chunk < 25% of target (over-fragmented)"
    if max(lengths) > 2 * target:
        return False, f"chunk of {max(lengths)} chars > 2× target"
    return True, ""
