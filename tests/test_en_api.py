"""API tests for the English engine endpoint and the /en page."""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _demo_body() -> dict:
    return {
        "documents": [
            {
                "id": "doc-1",
                "title": "Discharge summary",
                "date": "2026-12-03",
                "text": (
                    "Discharge summary 12/03/2026: Started metformin 500 mg twice daily.\n"
                    "12/18/2026: Metformin stopped due to nausea. Blood pressure 186/122 on 12/18/2026.\n"
                    "Follow up as needed."
                ),
            },
            {
                "id": "doc-2",
                "title": "Clinic letter",
                "date": "2026-12-10",
                "text": "Clinic letter 12/10/2026: Amlodipine 5 mg daily started for blood pressure.\nAllergic to penicillin.",
            },
        ],
        "current_medications": ["metformin 500 mg", "lisinopril 10 mg", "amoxicillin 500 mg"],
        "allergies": ["penicillin"],
        "as_of": "2026-12-20",
    }


def test_en_analyze_returns_dated_timeline_and_conflicts():
    r = client.post("/api/v1/en/analyze", json=_demo_body())
    assert r.status_code == 200
    data = r.json()
    assert data["short_circuited"] is False
    assert data["meta"]["model_in_loop"] is False
    dates = [e["event_date"] for e in data["events"]]
    assert dates == sorted(d for d in dates if d)
    types = {c["type"] for c in data["conflicts"]}
    assert {"vital_alert", "stopped_but_listed", "allergy_conflict",
            "started_not_listed", "followup_without_date"} <= types


def test_en_analyze_crisis_short_circuits():
    body = _demo_body()
    body["question"] = "I want to end my life"
    r = client.post("/api/v1/en/analyze", json=body)
    assert r.status_code == 200
    data = r.json()
    assert data["short_circuited"] is True
    assert data["crisis"]["hit"] is True
    assert data["conflicts"] == []


def test_en_analyze_rejects_malformed_body():
    r = client.post("/api/v1/en/analyze", json={"documents": "not-a-list"})
    assert r.status_code == 422


def test_en_page_is_served():
    r = client.get("/en")
    assert r.status_code == 200
    assert "MedThread" in r.text
    assert "/api/v1/en/analyze" in r.text
