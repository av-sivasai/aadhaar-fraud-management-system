"""Shared Aadhaar OCR parsing, validation, and formatting helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

# Standard Verhoeff tables used for 12-digit Aadhaar UID checksum verification.
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

AADHAAR_KEYWORDS = (
    "aadhaar",
    "uidai",
    "government of india",
    "govt of india",
    "unique identification",
    "mera aadhaar",
)

_HEADER_SKIP_TOKENS = (
    "government",
    "india",
    "unique",
    "identification",
    "authority",
    "aadhaar",
    "uidai",
    "enrolment",
    "enrollment",
    "dob",
    "year of birth",
    "yob",
    "male",
    "female",
    "transgender",
    "address",
    "help@",
    "www.",
)


@dataclass
class AadhaarFields:
    """Structured fields extracted from OCR text of an Aadhaar card."""

    raw_text: str
    uids: List[str]
    primary_uid: Optional[str]
    verhoeff_valid: bool
    dob: Optional[str]
    gender: Optional[str]
    extracted_name: Optional[str]
    keyword_matched: bool


def validate_verhoeff(uid_digits: str) -> bool:
    """Validate a 12-digit string using the Verhoeff checksum algorithm."""
    if not uid_digits or len(uid_digits) != 12 or not uid_digits.isdigit():
        return False
    if uid_digits[0] in ("0", "1"):
        return False

    checksum = 0
    for idx, ch in enumerate(reversed(uid_digits)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[idx % 8][int(ch)]]
    return checksum == 0


def format_uid(uid_digits: str) -> str:
    """Format 12 digits as 'XXXX XXXX XXXX'."""
    digits = re.sub(r"\D", "", uid_digits)
    if len(digits) != 12:
        return uid_digits
    return f"{digits[:4]} {digits[4:8]} {digits[8:]}"


def mask_uid(uid_digits: Optional[str]) -> str:
    """Mask the first 8 digits of an Aadhaar UID for privacy-safe display in logs/reports."""
    if not uid_digits:
        return "N/A"
    digits = re.sub(r"\D", "", uid_digits)
    if len(digits) != 12:
        return "N/A"
    return f"XXXX XXXX {digits[-4:]}"


def _extract_uids(text: str) -> List[str]:
    """Extract unique 12-digit UID candidates from OCR text."""
    candidates: List[str] = []

    # Match grouped 4-4-4 digits first (with spaces or hyphens).
    for match in re.findall(r"\b(\d{4}[\s\-]?\d{4}[\s\-]?\d{4})\b", text):
        digits = re.sub(r"\D", "", match)
        if len(digits) == 12 and digits not in candidates:
            candidates.append(digits)

    # Fallback: strip spaces/hyphens inside lines to catch split OCR tokens.
    if not candidates:
        compact = re.sub(r"[\s\-]+", "", text)
        for digits in re.findall(r"(?<!\d)\d{12}(?!\d)", compact):
            if digits not in candidates:
                candidates.append(digits)

    return candidates


def _extract_dob(text: str) -> Optional[str]:
    """Extract Date of Birth (DD/MM/YYYY or DD-MM-YYYY) or Year of Birth."""
    dob_match = re.search(r"\b(\d{2}[/-]\d{2}[/-]\d{4})\b", text)
    if dob_match:
        return dob_match.group(1)

    yob_match = re.search(
        r"(?:year\s*of\s*birth|yob|birth)\s*[:\-]?\s*((?:19|20)\d{2})\b",
        text,
        flags=re.IGNORECASE,
    )
    if yob_match:
        return yob_match.group(1)
    return None


def _extract_gender(text: str) -> Optional[str]:
    """Extract gender label from OCR text."""
    lowered = text.lower()
    if re.search(r"\btransgender\b", lowered):
        return "Transgender"
    if re.search(r"\bfemale\b", lowered):
        return "Female"
    if re.search(r"\bmale\b", lowered):
        return "Male"
    return None


def _extract_name(text: str) -> Optional[str]:
    """Heuristically extract cardholder name by skipping official header/metadata lines."""
    for raw_line in text.splitlines():
        line = re.sub(r"[^A-Za-z.\s]", " ", raw_line).strip()
        line = re.sub(r"\s+", " ", line)
        if len(line) < 3:
            continue
        lowered = line.lower()
        if any(token in lowered for token in _HEADER_SKIP_TOKENS):
            continue
        words = [w for w in line.split() if len(w) >= 2]
        if 1 <= len(words) <= 5:
            return line
    return None


def extract_aadhaar_fields(text: str) -> AadhaarFields:
    """Parse Aadhaar UID, DOB, gender, name, and official keywords from OCR output."""
    uids = _extract_uids(text)
    primary_uid = next((u for u in uids if validate_verhoeff(u)), uids[0] if uids else None)
    verhoeff_ok = validate_verhoeff(primary_uid) if primary_uid else False

    normalized = re.sub(r"\s+", " ", text).lower()
    compact = re.sub(r"\s+", "", text).lower()
    keyword_matched = any(
        kw in normalized or kw.replace(" ", "") in compact for kw in AADHAAR_KEYWORDS
    )

    return AadhaarFields(
        raw_text=text,
        uids=uids,
        primary_uid=primary_uid,
        verhoeff_valid=verhoeff_ok,
        dob=_extract_dob(text),
        gender=_extract_gender(text),
        extracted_name=_extract_name(text),
        keyword_matched=keyword_matched,
    )
