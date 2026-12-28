"""MedThread English engine: fixed pipeline, no model in the loop.

    crisis screen -> sentence extraction -> date-ordered timeline -> conflict checks

The language model never computes a date or decides a conflict. It only
narrates the structured output produced here.
"""
from __future__ import annotations

from datetime import date
from typing import Any

from .crisis import crisis_response, screen
from .extract import Event, extract_events
from .reconcile import reconcile

ENGINE_VERSION = "en-rules-1.0"


def _as_date(value: Any) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _sort_events(events: list[Event]) -> list[Event]:
    """Dated events ascending; undated events go last in document order."""
    indexed = list(enumerate(events))
    indexed.sort(key=lambda pair: (pair[1].event_date is None,
                                   pair[1].event_date or "",
                                   pair[0]))
    return [ev for _, ev in indexed]


def analyze(
    documents: list[dict[str, Any]],
    *,
    current_medications: list[str] | None = None,
    allergies: list[str] | None = None,
    as_of: date | str | None = None,
    question: str = "",
) -> dict[str, Any]:
    """Run the full deterministic pipeline over a set of clinical documents."""
    ref = _as_date(as_of) or date.today()

    # 1. Crisis screening runs first and short-circuits everything else.
    for text in [question] + [d.get("text", "") for d in documents]:
        hit = screen(text)
        if hit.hit:
            return {
                "as_of": ref.isoformat(),
                "short_circuited": True,
                "crisis": {
                    "hit": True,
                    "kind": hit.kind,
                    "matched": hit.matched,
                    "message": crisis_response(hit.kind or "overdose"),
                },
                "documents": [],
                "events": [],
                "conflicts": [],
                "counts": {"documents": 0, "events": 0, "conflicts": 0},
                "meta": {"engine": ENGINE_VERSION, "model_in_loop": False},
            }

    # 2. Sentence-level extraction, one document at a time.
    all_events: list[Event] = []
    doc_meta: list[dict[str, Any]] = []
    for idx, doc in enumerate(documents or []):
        doc_id = str(doc.get("id") or f"doc-{idx + 1}")
        title = str(doc.get("title") or f"Document {idx + 1}")
        doc_date = _as_date(doc.get("date"))
        events = extract_events(
            doc.get("text", ""),
            doc_id=doc_id,
            doc_title=title,
            doc_date=doc_date,
            reference_date=doc_date or ref,
        )
        all_events.extend(events)
        doc_meta.append({
            "id": doc_id,
            "title": title,
            "date": doc_date.isoformat() if doc_date else None,
            "events": len(events),
        })

    # 3. Timeline ordered by when things happened, not when they were written.
    timeline = _sort_events(all_events)

    # 4. Conflict checks against the current list and documented allergies.
    conflicts = reconcile(timeline, current_medications, allergies)

    by_severity: dict[str, int] = {}
    for c in conflicts:
        by_severity[c["severity"]] = by_severity.get(c["severity"], 0) + 1

    return {
        "as_of": ref.isoformat(),
        "short_circuited": False,
        "crisis": {"hit": False, "kind": None, "matched": None, "message": None},
        "documents": doc_meta,
        "events": [e.to_dict() for e in timeline],
        "conflicts": conflicts,
        "counts": {
            "documents": len(doc_meta),
            "events": len(timeline),
            "conflicts": len(conflicts),
            "by_severity": by_severity,
        },
        "meta": {"engine": ENGINE_VERSION, "model_in_loop": False},
    }
