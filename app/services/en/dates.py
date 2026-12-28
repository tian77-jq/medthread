"""English date parsing for clinical notes.

Supports absolute dates (ISO, US slash, month-name forms) and relative
expressions (yesterday, 3 days ago, last Tuesday, last week). Every parse is
anchored to an explicit reference date so results are reproducible in tests.
"""
from __future__ import annotations

import re
from datetime import date, timedelta

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_MONTH_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))
_WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}

_ISO_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_SLASH_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b")
_MDY_RE = re.compile(
    rf"\b({_MONTH_ALT})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s*(\d{{4}})?\b", re.I
)
_DMY_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_ALT})\.?,?\s*(\d{{4}})?\b", re.I
)
_AGO_RE = re.compile(r"\b(\d{1,3})\s+(day|days|week|weeks|month|months)\s+ago\b", re.I)
_LAST_WEEKDAY_RE = re.compile(
    r"\blast\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I
)


def _safe_date(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _resolve_yearless(month: int, day: int, ref: date) -> date | None:
    """A date without a year refers to the most recent past occurrence."""
    d = _safe_date(ref.year, month, day)
    if d is None:
        return None
    if d > ref:
        d = _safe_date(ref.year - 1, month, day)
    return d


def find_dates(text: str, reference: date) -> list[tuple[int, int, date]]:
    """Return every date mention as (start, end, date), ordered by position."""
    out: list[tuple[int, int, date]] = []
    if not text:
        return out

    for m in _ISO_RE.finditer(text):
        d = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if d:
            out.append((m.start(), m.end(), d))

    for m in _SLASH_RE.finditer(text):
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000
        if a > 12 and b <= 12:
            month, day = b, a          # day/month (European)
        else:
            month, day = a, b          # month/day (US default)
        d = _safe_date(y, month, day)
        if d:
            out.append((m.start(), m.end(), d))

    for m in _MDY_RE.finditer(text):
        month = _MONTHS[m.group(1).lower()]
        day = int(m.group(2))
        year = int(m.group(3)) if m.group(3) else None
        d = _safe_date(year, month, day) if year else _resolve_yearless(month, day, reference)
        if d:
            out.append((m.start(), m.end(), d))

    for m in _DMY_RE.finditer(text):
        day = int(m.group(1))
        month = _MONTHS[m.group(2).lower()]
        year = int(m.group(3)) if m.group(3) else None
        d = _safe_date(year, month, day) if year else _resolve_yearless(month, day, reference)
        if d:
            out.append((m.start(), m.end(), d))

    for m in _AGO_RE.finditer(text):
        n = int(m.group(1))
        unit = m.group(2).lower()
        delta = n * (1 if unit.startswith("day") else 7 if unit.startswith("week") else 30)
        out.append((m.start(), m.end(), reference - timedelta(days=delta)))

    for m in _LAST_WEEKDAY_RE.finditer(text):
        target = _WEEKDAYS[m.group(1).lower()]
        delta = (reference.weekday() - target) % 7 or 7
        out.append((m.start(), m.end(), reference - timedelta(days=delta)))

    low = text.lower()
    for word, delta in (("yesterday", 1), ("last week", 7), ("last month", 30)):
        for m in re.finditer(rf"\b{word}\b", low):
            out.append((m.start(), m.end(), reference - timedelta(days=delta)))

    out.sort(key=lambda x: (x[0], -x[1]))
    return out


def parse_first_date(text: str, reference: date) -> date | None:
    """First date mentioned in the text, or None."""
    found = find_dates(text, reference)
    return found[0][2] if found else None


def strip_dates(text: str, reference: date) -> str:
    """Remove date spans so their digits are not mistaken for doses or vitals."""
    spans = find_dates(text, reference)
    if not spans:
        return text
    chars = list(text)
    for start, end, _ in spans:
        for i in range(start, end):
            chars[i] = " "
    return "".join(chars)
