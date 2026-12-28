"""Crisis screening that runs before any model call.

Clinical notes frequently contain negated risk statements ("denies suicidal
ideation", "no thoughts of self-harm"). Naive keyword matching would flag
those as crises, so each match is checked against a negation window.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

EMERGENCY_NUMBERS = (
    "911 (US/Canada), 999 (UK/Hong Kong), 112 (EU), 120 (mainland China)"
)
CRISIS_LINES = (
    "988 Suicide & Crisis Lifeline (US), Samaritans 116 123 (UK & Ireland), "
    "Lifeline 13 11 14 (Australia), 12356 (mainland China)"
)

_NEGATION = re.compile(
    r"\b(?:denies|denied|denying|no|not|without|negative\s+for|ruled\s+out|"
    r"never|hasn't|has\s+not|hadn't|had\s+not|doesn't|does\s+not|don't|do\s+not|"
    r"isn't|is\s+not|wasn't|was\s+not|free\s+of|absent)\b",
    re.I,
)

_PATTERNS: list[tuple[str, list[re.Pattern[str]]]] = [
    (
        "self_harm",
        [
            re.compile(p, re.I)
            for p in (
                r"\bkill(?:ing)?\s+(?:myself|herself|himself|themselves)\b",
                r"\bend(?:ing)?\s+(?:my|her|his|their)\s+(?:own\s+)?life\b",
                r"\btak(?:e|ing)\s+(?:my|her|his|their)\s+own\s+life\b",
                r"\bwant(?:s|ing)?\s+to\s+die\b",
                r"\bwish(?:es|ing)?\s+(?:i|she|he|they)\s+(?:was|were)\s+dead\b",
                r"\bbetter\s+off\s+dead\b",
                r"\b(?:suicidal(?:\s+ideation|\s+thoughts?|\s+intent)?|suicidality|suicide\s+attempt|attempted\s+suicide)\b",
                r"\bself[-\s]?harm(?:ing)?\b",
                r"\bhurt(?:ing)?\s+(?:myself|herself|himself|themselves)\b",
                r"\bcut(?:ting)?\s+(?:myself|herself|himself|themselves)\b",
                r"\bno\s+reason\s+to\s+live\b",
                r"\b(?:don't|do\s+not|doesn't|does\s+not)\s+want\s+to\s+live\b",
                r"\bcan(?:'t|not)\s+go\s+on\s+living\b",
            )
        ],
    ),
    (
        "overdose",
        [
            re.compile(p, re.I)
            for p in (
                r"\boverdos(?:e|ed|ing)\b",
                r"\btook\s+too\s+many\s+(?:pills|tablets|capsules)\b",
                r"\bswallowed\s+(?:a\s+)?(?:whole|entire|full)\s+bottle\b",
                r"\btook\s+(?:a\s+)?(?:whole|entire|full)\s+bottle\b",
            )
        ],
    ),
    (
        "poisoning",
        [
            re.compile(p, re.I)
            for p in (
                r"\b(?:drank|swallowed|ingested)\s+(?:bleach|antifreeze|rat\s+poison|weed\s+killer|kerosene|drain\s+cleaner)\b",
                r"\bpoison(?:ed|ing)\b",
            )
        ],
    ),
]


@dataclass(frozen=True)
class CrisisScreen:
    hit: bool
    kind: str | None
    matched: str | None


def _negated(text: str, start: int) -> bool:
    """True when a negation cue governs the match position."""
    window = text[max(0, start - 45):start]
    # Stop at clause boundaries so "no fever. He wants to die" is not negated.
    for sep in (".", ";", " but ", " however ", " although "):
        idx = window.lower().rfind(sep)
        if idx != -1:
            window = window[idx + len(sep):]
    return bool(_NEGATION.search(window))


def screen(text: str) -> CrisisScreen:
    for kind, patterns in _PATTERNS:
        for pattern in patterns:
            for m in pattern.finditer(text or ""):
                if not _negated(text, m.start()):
                    return CrisisScreen(hit=True, kind=kind, matched=m.group(0))
    return CrisisScreen(hit=False, kind=None, matched=None)


def crisis_response(kind: str) -> str:
    """Fixed, non-LLM response. Shown verbatim when a crisis phrase is hit."""
    if kind == "self_harm":
        return (
            "Your safety comes first. If you are thinking about ending your life or hurting "
            "yourself, please reach out right now — you do not have to handle this alone.\n\n"
            f"- Emergency services: {EMERGENCY_NUMBERS}\n"
            f"- Crisis lines: {CRISIS_LINES}\n\n"
            "Move medicines or sharp objects away, contact someone you trust, and stay with "
            "them until help arrives. This tool cannot provide crisis support; a trained person can."
        )
    return (
        "This may be a medical emergency. Call emergency services immediately — do not wait "
        "for symptoms to improve.\n\n"
        f"- Emergency services: {EMERGENCY_NUMBERS}\n\n"
        "Bring the medicine bottle or substance container with you, and do not make the person "
        "vomit unless a poison control professional tells you to."
    )
