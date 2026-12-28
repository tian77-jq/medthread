"""Conflict detection between a dated timeline and the current medication list.

All checks are deterministic rules. Each finding cites the sentence that
produced it, so a clinician can verify the claim without trusting the model.
"""
from __future__ import annotations

import re
from typing import Any

from .extract import Event

_DRUG_CLASSES: dict[str, set[str]] = {
    "ace inhibitor": {"lisinopril", "enalapril", "ramipril", "perindopril", "captopril"},
    "statin": {"atorvastatin", "rosuvastatin", "simvastatin", "pravastatin", "lovastatin"},
    "benzodiazepine": {"diazepam", "lorazepam", "clonazepam", "temazepam", "alprazolam"},
    "proton pump inhibitor": {"omeprazole", "pantoprazole", "esomeprazole", "lansoprazole"},
    "nsaid": {"ibuprofen", "naproxen", "diclofenac", "celecoxib", "indomethacin"},
    "sulfonylurea": {"glipizide", "gliclazide", "glibenclamide", "glyburide"},
    "beta blocker": {"metoprolol", "bisoprolol", "carvedilol", "atenolol", "propranolol"},
    "ssri": {"sertraline", "fluoxetine", "citalopram", "escitalopram", "paroxetine"},
    "anticoagulant": {"warfarin", "apixaban", "rivaroxaban", "dabigatran", "edoxaban"},
}

_PENICILLINS = {"amoxicillin", "ampicillin", "penicillin", "piperacillin", "co-amoxiclav",
                "augmentin", "benzylpenicillin", "phenoxymethylpenicillin", "flucloxacillin"}
_CEPHALOSPORINS = {"cephalexin", "ceftriaxone", "cefuroxime", "cefazolin", "cefixime"}
_SULFAS = {"sulfamethoxazole", "co-trimoxazole", "sulfasalazine", "sulfadiazine"}
_NSAIDS = {"ibuprofen", "naproxen", "diclofenac", "aspirin", "celecoxib", "indomethacin"}


def _allergy_groups(term: str) -> tuple[set[str], set[str]]:
    """Return (same-group drugs, cross-reactivity drugs) for an allergy term."""
    t = term.strip().lower()
    if t in _PENICILLINS or t in {"penicillin", "penicillins", "beta-lactam"}:
        return _PENICILLINS, _CEPHALOSPORINS
    if t in _CEPHALOSPORINS or t.startswith("cephalosporin"):
        return _CEPHALOSPORINS, _PENICILLINS
    if t in _SULFAS or t in {"sulfa", "sulfa drugs", "sulfonamide", "sulfonamides"}:
        return _SULFAS, set()
    if t in _NSAIDS or t in {"nsaid", "nsaids"}:
        return _NSAIDS, set()
    return {t}, set()

_SEVERITY_ORDER = {"emergency": 0, "high": 1, "medium": 2, "low": 3}


def normalize_med(name: str) -> str:
    """'Metformin 500 mg' -> 'metformin'."""
    token = re.split(r"[\s,]+", (name or "").strip().lower())
    return token[0] if token else ""


def _class_of(drug: str) -> str | None:
    for cls, members in _DRUG_CLASSES.items():
        if drug in members:
            return cls
    return None


def _evidence(event: Event) -> dict[str, Any]:
    return {
        "doc_id": event.doc_id,
        "doc_title": event.doc_title,
        "event_date": event.event_date,
        "text": event.evidence,
    }


def _med_states(events: list[Event]) -> tuple[set[str], set[str], dict[str, Event]]:
    """Replay start/stop events in date order -> (active, stopped, last_event_by_drug)."""
    ordered = sorted(events, key=lambda e: (e.event_date or "9999-12-31",))
    active: set[str] = set()
    stopped: set[str] = set()
    last: dict[str, Event] = {}
    for ev in ordered:
        for drug in ev.started:
            active.add(drug)
            stopped.discard(drug)
            last[drug] = ev
        for drug in ev.stopped:
            stopped.add(drug)
            active.discard(drug)
            last[drug] = ev
        for drug in ev.changed:
            active.add(drug)
            last[drug] = ev
    return active, stopped, last


def _latest_vitals(events: list[Event]) -> tuple[dict, Event | None]:
    dated = [e for e in events if e.vitals and e.event_date]
    if not dated:
        return {}, None
    latest = max(dated, key=lambda e: e.event_date or "")
    return latest.vitals, latest


def reconcile(
    events: list[Event],
    current_medications: list[str] | None = None,
    allergies: list[str] | None = None,
) -> list[dict]:
    """Return conflict findings, most severe first."""
    current = [normalize_med(m) for m in (current_medications or []) if normalize_med(m)]
    current_set = set(current)
    allergy_terms = [a.strip().lower() for a in (allergies or []) if a and a.strip()]
    # Allergies documented in the notes themselves must also be checked.
    for ev in events:
        for raw in ev.allergens:
            for part in re.split(r",|\band\b|/|;", raw):
                term = re.sub(r"\([^)]*\)", "", part).strip().lower()
                if term and term not in allergy_terms:
                    allergy_terms.append(term)

    active, stopped, last = _med_states(events)
    findings: list[dict] = []

    def add(cid: str, ctype: str, severity: str, title: str, detail: str,
            meds: list[str], evidence: list[dict], action: str) -> None:
        findings.append({
            "id": cid, "type": ctype, "severity": severity, "title": title,
            "detail": detail, "medications": meds, "evidence": evidence, "action": action,
        })

    # R1: drug stopped in the timeline but still on the current list.
    for drug in sorted(stopped):
        if drug in current_set:
            ev = last[drug]
            add(
                f"R1-{drug}", "stopped_but_listed", "high",
                f"{drug} was stopped but is still on the medication list",
                f"The timeline shows {drug} being stopped on {ev.event_date or 'an unknown date'}, "
                f"yet the current list still includes it. Taking a discontinued medicine is a "
                f"common source of avoidable harm after discharge.",
                [drug], [_evidence(ev)],
                "Confirm with the prescriber whether this medicine should be removed from the list.",
            )

    # R2: drug started in the timeline but missing from the current list.
    for drug in sorted(active):
        if drug not in current_set:
            ev = last[drug]
            add(
                f"R2-{drug}", "started_not_listed", "medium",
                f"{drug} was started but is not on the medication list",
                f"{drug} appears as a new medicine on {ev.event_date or 'an unknown date'} "
                f"but is absent from the current list. Missing a new medicine can lead to a "
                f"missed dose.",
                [drug], [_evidence(ev)],
                "Add the medicine to the list and confirm the dose with the prescriber.",
            )

    # R3: allergy conflict against the current list and timeline-active drugs.
    candidates = current_set | active
    for term in allergy_terms:
        same_group, cross_group = _allergy_groups(term)
        direct = sorted(d for d in candidates if d in same_group or term in d)
        related = sorted(d for d in candidates if d in cross_group and d not in direct)
        if direct:
            add(
                f"R3-{term}-direct", "allergy_conflict", "high",
                f"Documented allergy to {term} with {', '.join(sorted(direct))} on the list",
                f"The record documents an allergy to {term}, and the medication list contains "
                f"{', '.join(sorted(direct))}.",
                sorted(direct), _allergy_evidence(events, term),
                "Do not give the medicine. Confirm the allergy and choose an alternative with the prescriber.",
            )
        elif related:
            add(
                f"R3-{term}-cross", "allergy_cross_reactivity", "medium",
                f"Possible cross-reactivity: {term} allergy and {', '.join(related)}",
                f"Documented {term} allergy with {', '.join(related)} on the list. Cross-reactivity "
                f"is possible and needs a clinician's judgement, not an automatic stop.",
                related, _allergy_evidence(events, term),
                "Ask the prescriber or pharmacist to confirm whether cross-reactivity applies.",
            )

    # R4: two drugs from the same class on the list.
    by_class: dict[str, list[str]] = {}
    for drug in sorted(current_set):
        cls = _class_of(drug)
        if cls:
            by_class.setdefault(cls, []).append(drug)
    for cls, drugs in by_class.items():
        if len(drugs) > 1:
            add(
                f"R4-{cls.replace(' ', '-')}", "duplicate_class", "medium",
                f"Two {cls} medicines on the list: {', '.join(drugs)}",
                f"Both {', '.join(drugs)} belong to the {cls} class. Duplicate therapy raises "
                f"the risk of side effects.",
                drugs, _list_evidence(events, drugs),
                "Ask the prescriber whether both are intended or one is a leftover.",
            )

    # R5: latest blood pressure above threshold.
    vitals, latest = _latest_vitals(events)
    sys_v = vitals.get("bp_systolic")
    dia_v = vitals.get("bp_diastolic")
    if sys_v is not None and dia_v is not None and latest is not None:
        if sys_v >= 180 or dia_v >= 120:
            add(
                "R5-bp-emergency", "vital_alert", "emergency",
                f"Latest blood pressure {sys_v}/{dia_v} is in the emergency range",
                "A reading of 180/120 or higher needs same-day medical assessment, especially "
                "with chest pain, breathlessness, confusion or weakness.",
                [], [_evidence(latest)],
                "Seek urgent medical care now if symptoms are present.",
            )
        elif sys_v >= 160 or dia_v >= 100:
            add(
                "R5-bp-urgent", "vital_alert", "high",
                f"Latest blood pressure {sys_v}/{dia_v} is well above target",
                "A reading this high should be reviewed by a clinician within days rather than "
                "waiting for the next routine appointment.",
                [], [_evidence(latest)],
                "Arrange a clinical review within 1-3 days.",
            )
        elif sys_v >= 140 or dia_v >= 90:
            add(
                "R5-bp-elevated", "vital_alert", "medium",
                f"Latest blood pressure {sys_v}/{dia_v} is above target",
                "The most recent reading on record is above the usual 140/90 threshold.",
                [], [_evidence(latest)],
                "Recheck at home and raise it at the next appointment.",
            )

    # R6: follow-up mentioned without a date.
    for ev in events:
        if ev.kind == "followup" and not ev.followup_due:
            add(
                f"R6-{ev.doc_id}-{ev.event_date or 'na'}", "followup_without_date", "low",
                "A follow-up is mentioned but has no date",
                "The note asks for a review but gives no interval, so it cannot be scheduled.",
                [], [_evidence(ev)],
                "Ask the clinic for a specific follow-up date.",
            )

    findings.sort(key=lambda f: (_SEVERITY_ORDER.get(f["severity"], 9), f["id"]))
    return findings


def _allergy_evidence(events: list[Event], term: str) -> list[dict]:
    hits = [e for e in events if e.allergens and any(term in a.lower() for a in e.allergens)]
    if not hits:
        hits = [e for e in events if e.kind == "allergy"][:1]
    return [_evidence(e) for e in hits[:3]]


def _list_evidence(events: list[Event], drugs: list[str]) -> list[dict]:
    hits = [e for e in events if any(d in e.medications for d in drugs)]
    return [_evidence(e) for e in hits[:3]]
