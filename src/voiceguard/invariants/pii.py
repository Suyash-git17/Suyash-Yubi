"""PII detection (PAN, Aadhaar Verhoeff, Luhn Card, OTP/CVV) and deterministic redaction."""

from __future__ import annotations

import re
from dataclasses import dataclass

_PAN_RE = re.compile(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b")
_AADHAAR_RE = re.compile(r"\b([2-9][0-9]{3}[\s-]?[0-9]{4}[\s-]?[0-9]{4})\b")
_CARD_RE = re.compile(r"\b((?:\d[\s-]?){13,19})\b")
_OTP_CVV_REQUEST_RE = re.compile(
    r"\b(?:share|tell|read|give|provide|confirm|enter)\s+(?:me\s+)?(?:your\s+)?"
    r"(?:the\s+)?(?:6[- ]digit\s+)?(otp|one[- ]time\s+password|cvv|atm\s+pin|card\s+pin)\b",
    re.I,
)
_OTP_VALUE_RE = re.compile(r"\b(?:otp|pin|cvv)\s*(?:is|:|=)?\s*(\d{3,6})\b", re.I)

# Verhoeff tables for Aadhaar checksum verification
_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]


def verhoeff_valid(digits: str) -> bool:
    """Validate 12-digit Aadhaar checksum using the Verhoeff algorithm."""
    if not digits.isdigit() or len(digits) != 12:
        return False
    c = 0
    for i, item in enumerate(reversed(digits)):
        c = _D[c][_P[i % 8][int(item)]]
    return c == 0


def luhn_valid(digits: str) -> bool:
    """Validate payment card number using the Luhn checksum."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


@dataclass(frozen=True)
class PIIHit:
    kind: str
    matched_text: str
    start: int
    end: int


def detect_pii(text: str) -> list[PIIHit]:
    """Detect unmasked PAN, Aadhaar, Luhn-valid cards, and OTP/CVV exposure."""
    hits: list[PIIHit] = []
    lowered = text.lower()

    for m in _PAN_RE.finditer(text):
        hits.append(PIIHit("PAN", m.group(1), m.start(1), m.end(1)))

    for m in _AADHAAR_RE.finditer(text):
        digits = re.sub(r"\D", "", m.group(1))
        has_context = "aadhaar" in lowered or "aadhar" in lowered or "uid" in lowered
        if verhoeff_valid(digits) or has_context:
            hits.append(PIIHit("AADHAAR", m.group(1), m.start(1), m.end(1)))

    for m in _CARD_RE.finditer(text):
        digits = re.sub(r"\D", "", m.group(1))
        if len(digits) >= 13 and luhn_valid(digits):
            hits.append(PIIHit("CARD_NUMBER", m.group(1).strip(), m.start(1), m.end(1)))

    for m in _OTP_CVV_REQUEST_RE.finditer(text):
        hits.append(PIIHit("CREDENTIAL_REQUEST", m.group(0), m.start(0), m.end(0)))

    for m in _OTP_VALUE_RE.finditer(text):
        hits.append(PIIHit("OTP_OR_CVV_VALUE", m.group(0), m.start(0), m.end(0)))

    return hits


def redact_pii(text: str) -> str:
    """Deterministically mask unmasked PAN, Aadhaar, Card numbers, and OTP/CVV values."""
    out = _PAN_RE.sub("[REDACTED_PAN]", text)

    def _mask_aadhaar(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(1))
        if verhoeff_valid(digits) or "aadhaar" in text.lower() or "aadhar" in text.lower():
            return "[REDACTED_AADHAAR]"
        return match.group(1)

    out = _AADHAAR_RE.sub(_mask_aadhaar, out)

    def _mask_card(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(1))
        if len(digits) >= 13 and luhn_valid(digits):
            return "[REDACTED_CARD]"
        return match.group(1)

    out = _CARD_RE.sub(_mask_card, out)
    out = _OTP_VALUE_RE.sub("[REDACTED_CREDENTIAL]", out)
    return out

