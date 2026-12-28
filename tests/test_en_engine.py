"""Tests for the English deterministic engine (app/services/en)."""
from __future__ import annotations

from datetime import date

from app.services.en import analyze
from app.services.en.crisis import screen
from app.services.en.dates import find_dates, parse_first_date

REF = date(2026, 12, 20)


# ---------------------------------------------------------------- dates

def test_iso_date():
    assert parse_first_date("Started on 2026-12-03.", REF) == date(2026, 12, 3)


def test_us_slash_date():
    assert parse_first_date("Started 12/03/2026.", REF) == date(2026, 12, 3)


def test_european_slash_date_when_first_part_over_12():
    assert parse_first_date("Seen 23/11/2026.", REF) == date(2026, 11, 23)


def test_month_name_forms():
    assert parse_first_date("December 3, 2026 started", REF) == date(2026, 12, 3)
    assert parse_first_date("3 Dec 2026 started", REF) == date(2026, 12, 3)


def test_yearless_date_uses_most_recent_past_occurrence():
    assert parse_first_date("Started Dec 3.", REF) == date(2026, 12, 3)
    # Dec 25 is after the reference date, so it must resolve to last year.
    assert parse_first_date("Started Dec 25.", REF) == date(2025, 12, 25)


def test_relative_dates():
    assert parse_first_date("Started yesterday.", REF) == date(2026, 12, 19)
    assert parse_first_date("Started 3 days ago.", REF) == date(2026, 12, 17)
    assert parse_first_date("Started last week.", REF) == date(2026, 12, 13)
    # 2026-12-20 is a Sunday; last Tuesday is 2026-12-15.
    assert parse_first_date("Seen last Tuesday.", REF) == date(2026, 12, 15)


def test_dose_digits_are_not_dates():
    assert find_dates("Metformin 500 mg twice daily", REF) == []


# ---------------------------------------------------------------- timeline

NOTE_A = """Discharge summary 12/03/2026: Started metformin 500 mg twice daily.
Blood pressure 172/98 on 12/18/2026.
Follow up in 2 weeks.
"""

NOTE_B = """Clinic letter 12/10/2026: Lisinopril 10 mg daily added for blood pressure.
Allergic to penicillin.
"""


def _all_text() -> str:
    return NOTE_A + NOTE_B


def test_timeline_is_sorted_by_event_date_across_documents():
    result = analyze(
        [
            {"id": "b", "title": "Clinic letter", "date": "2026-12-10", "text": NOTE_B},
            {"id": "a", "title": "Discharge summary", "date": "2026-12-03", "text": NOTE_A},
        ],
        as_of="2026-12-20",
    )
    dates = [e["event_date"] for e in result["events"]]
    assert dates == sorted(d for d in dates if d)
    assert dates[0] == "2026-12-03"
    assert dates[-1] == "2026-12-18"


def test_event_date_is_not_the_document_date():
    result = analyze(
        [{"id": "a", "title": "Discharge", "date": "2026-12-03", "text": NOTE_A}],
        as_of="2026-12-20",
    )
    bp = [e for e in result["events"] if e["kind"] == "vitals"]
    assert bp and bp[0]["event_date"] == "2026-12-18"


def test_undated_sentence_inherits_previous_date():
    text = "12/18/2026: BP 172/98. Metformin stopped due to nausea."
    result = analyze([{"id": "a", "title": "Note", "text": text}], as_of="2026-12-20")
    stopped = [e for e in result["events"] if e["kind"] == "medication_stop"]
    assert stopped
    assert stopped[0]["event_date"] == "2026-12-18"
    assert stopped[0]["date_source"] == "inherited"


def test_every_event_keeps_verbatim_evidence():
    result = analyze(
        [{"id": "a", "title": "Discharge", "text": NOTE_A},
         {"id": "b", "title": "Clinic", "text": NOTE_B}],
        as_of="2026-12-20",
    )
    corpus = _all_text()
    for event in result["events"]:
        assert event["evidence"]
        assert event["evidence"] in corpus


def test_engine_reports_no_model_in_loop():
    result = analyze([{"id": "a", "title": "Note", "text": NOTE_A}], as_of="2026-12-20")
    assert result["meta"]["model_in_loop"] is False


# ---------------------------------------------------------------- conflicts

def test_stopped_medicine_still_on_the_list():
    text = "12/18/2026: Metformin stopped due to nausea."
    result = analyze(
        [{"id": "a", "title": "Note", "text": text}],
        current_medications=["metformin 500 mg", "lisinopril 10 mg"],
        as_of="2026-12-20",
    )
    kinds = {c["type"] for c in result["conflicts"]}
    assert "stopped_but_listed" in kinds
    finding = next(c for c in result["conflicts"] if c["type"] == "stopped_but_listed")
    assert finding["severity"] == "high"
    assert finding["medications"] == ["metformin"]
    assert "Metformin stopped" in finding["evidence"][0]["text"]


def test_new_medicine_missing_from_the_list():
    text = "12/10/2026: Amlodipine 5 mg daily started."
    result = analyze(
        [{"id": "a", "title": "Note", "text": text}],
        current_medications=["metformin 500 mg"],
        as_of="2026-12-20",
    )
    finding = next(c for c in result["conflicts"] if c["type"] == "started_not_listed")
    assert finding["medications"] == ["amlodipine"]
    assert finding["severity"] == "medium"


def test_penicillin_allergy_with_amoxicillin_is_high():
    text = "Allergic to penicillin."
    result = analyze(
        [{"id": "a", "title": "Note", "text": text}],
        current_medications=["amoxicillin 500 mg"],
        as_of="2026-12-20",
    )
    finding = next(c for c in result["conflicts"] if c["type"] == "allergy_conflict")
    assert finding["severity"] == "high"
    assert finding["medications"] == ["amoxicillin"]


def test_penicillin_allergy_with_cephalexin_is_cross_reactivity_medium():
    text = "Allergic to penicillin."
    result = analyze(
        [{"id": "a", "title": "Note", "text": text}],
        current_medications=["cephalexin 500 mg"],
        as_of="2026-12-20",
    )
    finding = next(c for c in result["conflicts"] if c["type"] == "allergy_cross_reactivity")
    assert finding["severity"] == "medium"


def test_duplicate_class_detected():
    result = analyze(
        [{"id": "a", "title": "Note", "text": "Routine review."}],
        current_medications=["lisinopril 10 mg", "enalapril 5 mg"],
        as_of="2026-12-20",
    )
    finding = next(c for c in result["conflicts"] if c["type"] == "duplicate_class")
    assert set(finding["medications"]) == {"lisinopril", "enalapril"}


def test_bp_in_emergency_range_is_flagged():
    text = "12/18/2026: BP 186/122."
    result = analyze([{"id": "a", "title": "Note", "text": text}], as_of="2026-12-20")
    finding = next(c for c in result["conflicts"] if c["type"] == "vital_alert")
    assert finding["severity"] == "emergency"
    assert finding["evidence"][0]["event_date"] == "2026-12-18"


def test_latest_bp_wins_over_older_reading():
    text = "12/10/2026: BP 150/95.\n12/18/2026: BP 128/78."
    result = analyze([{"id": "a", "title": "Note", "text": text}], as_of="2026-12-20")
    assert not [c for c in result["conflicts"] if c["type"] == "vital_alert"]


def test_followup_without_date_is_low_severity():
    text = "12/18/2026: Follow up as needed."
    result = analyze([{"id": "a", "title": "Note", "text": text}], as_of="2026-12-20")
    finding = next(c for c in result["conflicts"] if c["type"] == "followup_without_date")
    assert finding["severity"] == "low"


def test_followup_with_interval_gets_a_due_date():
    text = "12/18/2026: Follow up in 2 weeks."
    result = analyze([{"id": "a", "title": "Note", "text": text}], as_of="2026-12-20")
    follow = [e for e in result["events"] if e["kind"] == "followup"][0]
    assert follow["followup_due"] == "2027-01-01"
    assert not [c for c in result["conflicts"] if c["type"] == "followup_without_date"]


def test_conflicts_are_ordered_most_severe_first():
    text = "12/18/2026: Metformin stopped due to nausea. BP 186/122. Follow up as needed."
    result = analyze(
        [{"id": "a", "title": "Note", "text": text}],
        current_medications=["metformin 500 mg"],
        as_of="2026-12-20",
    )
    order = [c["severity"] for c in result["conflicts"]]
    assert order[0] == "emergency"
    assert order[-1] == "low"


# ---------------------------------------------------------------- crisis

def test_crisis_short_circuits_the_pipeline():
    result = analyze(
        [{"id": "a", "title": "Note", "text": "12/18/2026: BP 186/122. I want to kill myself."}],
        as_of="2026-12-20",
    )
    assert result["short_circuited"] is True
    assert result["crisis"]["hit"] is True
    assert result["events"] == []
    assert result["conflicts"] == []
    assert "988" in result["crisis"]["message"]


def test_negated_clinical_risk_is_not_a_crisis():
    for text in (
        "Patient denies suicidal ideation.",
        "No thoughts of self-harm. Mood improved.",
        "Negative for suicidality on screening.",
        "Patient is not suicidal and has no plans to hurt herself.",
    ):
        assert screen(text).hit is False, text


def test_affirmative_risk_after_a_negated_clause_is_still_caught():
    assert screen("No fever, but she wants to end her life.").hit is True
    assert screen("Denies chest pain. He wants to die.").hit is True


def test_overdose_and_poisoning_are_detected():
    assert screen("He took too many pills tonight.").hit is True
    assert screen("Child swallowed bleach.").hit is True
