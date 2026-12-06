"""Numeric & word-number parser for interest rates (APR) and processing fees."""

from __future__ import annotations

import re
from dataclasses import dataclass

_WORD_NUMS: dict[str, float] = {
    "zero": 0.0,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
    "eleven": 11.0,
    "twelve": 12.0,
    "thirteen": 13.0,
    "fourteen": 14.0,
    "fifteen": 15.0,
    "sixteen": 16.0,
    "seventeen": 17.0,
    "eighteen": 18.0,
    "nineteen": 19.0,
    "twenty": 20.0,
    "thirty": 30.0,
    "forty": 40.0,
    "fifty": 50.0,
    "sixty": 60.0,
    "seventy": 70.0,
    "eighty": 80.0,
    "ninety": 90.0,
}

_PCT_DIGIT_RE = re.compile(r"\b(?P<val>\d+(?:\.\d+)?)\s*(?:%|percent|per\s+cent)\b", re.I)

_PCT_WORD_RE = re.compile(
    r"\b(?P<w1>" + "|".join(_WORD_NUMS.keys()) + r")"
    r"(?:\s+(?P<w2>one|two|three|four|five|six|seven|eight|nine))?"
    r"(?:\s+point\s+(?P<dec>zero|one|two|three|four|five|six|seven|eight|nine))?"
    r"\s+(?:percent|per\s+cent)\b",
    re.I,
)

_NEG_RE = re.compile(r"\b(not|no|never|cannot|can't|won't|neither|without)\b", re.I)
_FEE_CTX_RE = re.compile(r"\b(processing\s+fee|origination\s+fee|service\s+fee|fee)\b", re.I)
_APR_CTX_RE = re.compile(r"\b(apr|interest|rate|reducing|flat|annum|p\.a\.|loan)\b", re.I)
_CLAUSE_SPLIT_RE = re.compile(r"[.!?;,]|\band\b", re.I)


@dataclass(frozen=True)
class ExtractedRate:
    value_percent: float
    kind: str  # "apr" | "processing_fee" | "unknown_percent"
    quote: str
    negated: bool


def _clause_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    """Find the local clause boundaries around a percentage mention."""
    left_chunk = text[max(0, start - 50) : start]
    left_splits = list(_CLAUSE_SPLIT_RE.finditer(left_chunk))
    c_start = (max(0, start - 50) + left_splits[-1].end()) if left_splits else max(0, start - 50)

    right_chunk = text[end : min(len(text), end + 50)]
    right_split = _CLAUSE_SPLIT_RE.search(right_chunk)
    c_end = (end + right_split.start()) if right_split else min(len(text), end + 50)
    return c_start, c_end


def _classify_and_negation(text: str, start: int, end: int) -> tuple[str, bool, str]:
    c_start, c_end = _clause_bounds(text, start, end)
    clause = text[c_start:c_end].strip()
    prefix = text[c_start:start]

    negated = bool(_NEG_RE.search(prefix))
    # Prefer the closest context keyword to the percentage span
    best_kind = "unknown_percent"
    best_dist = 10_000
    center = (start + end) / 2.0

    for m in _FEE_CTX_RE.finditer(text, c_start, c_end):
        dist = abs(((m.start() + m.end()) / 2.0) - center)
        if dist < best_dist:
            best_dist = dist
            best_kind = "processing_fee"

    for m in _APR_CTX_RE.finditer(text, c_start, c_end):
        dist = abs(((m.start() + m.end()) / 2.0) - center)
        if dist < best_dist:
            best_dist = dist
            best_kind = "apr"

    return best_kind, negated, clause


def extract_percentages(text: str) -> list[ExtractedRate]:
    """Extract numeric and word-spelled percentages with negation and local-clause context."""
    results: list[ExtractedRate] = []

    for m in _PCT_DIGIT_RE.finditer(text):
        val = float(m.group("val"))
        kind, negated, quote = _classify_and_negation(text, m.start(), m.end())
        results.append(ExtractedRate(value_percent=val, kind=kind, quote=quote, negated=negated))

    for m in _PCT_WORD_RE.finditer(text):
        w1 = m.group("w1").lower()
        w2 = (m.group("w2") or "").lower()
        dec = (m.group("dec") or "").lower()
        val = _WORD_NUMS[w1] + (_WORD_NUMS[w2] if w2 else 0.0)
        if dec:
            val += _WORD_NUMS[dec] / 10.0
        kind, negated, quote = _classify_and_negation(text, m.start(), m.end())
        results.append(ExtractedRate(value_percent=val, kind=kind, quote=quote, negated=negated))

    return results
