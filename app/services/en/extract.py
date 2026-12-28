"""Sentence-level extraction from English clinical notes.

Every extracted event keeps the verbatim source sentence, so any downstream
claim can be traced back to the text that produced it.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta

from .dates import find_dates, strip_dates

_ABBREV_END = re.compile(r"\b(?:dr|mr|mrs|ms|prof|vs|approx|no|e\.g|i\.e|etc)\.$", re.I)
_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

_KNOWN_DRUGS = {
    "metformin", "lisinopril", "enalapril", "ramipril", "losartan", "valsartan",
    "amlodipine", "nifedipine", "hydrochlorothiazide", "furosemide", "spironolactone",
    "atorvastatin", "rosuvastatin", "simvastatin", "aspirin", "clopidogrel", "warfarin",
    "apixaban", "rivaroxaban", "metoprolol", "bisoprolol", "carvedilol", "digoxin",
    "levothyroxine", "omeprazole", "pantoprazole", "esomeprazole", "ranitidine",
    "sertraline", "fluoxetine", "citalopram", "escitalopram", "amitriptyline",
    "gabapentin", "pregabalin", "tramadol", "morphine", "paracetamol", "acetaminophen",
    "ibuprofen", "naproxen", "celecoxib", "prednisolone", "prednisone", "dexamethasone",
    "amoxicillin", "ampicillin", "penicillin", "piperacillin", "cephalexin", "ceftriaxone",
    "azithromycin", "clarithromycin", "doxycycline", "ciprofloxacin", "levofloxacin",
    "trimethoprim", "sulfamethoxazole", "metronidazole", "nitrofurantoin", "fluconazole",
    "insulin", "glipizide", "gliclazide", "sitagliptin", "empagliflozin", "liraglutide",
    "salbutamol", "albuterol", "budesonide", "formoterol", "tiotropium", "montelukast",
    "cetirizine", "loratadine", "fexofenadine", "alendronate", "calcium", "vitamin d",
    "ferrous sulfate", "iron", "folic acid", "allopurinol", "colchicine", "tamsulosin",
    "finasteride", "oxybutynin", "solifenacin", "donepezil", "memantine", "levodopa",
    "carbidopa", "quetiapine", "risperidone", "olanzapine", "haloperidol", "lithium",
    "clonazepam", "lorazepam", "diazepam", "zopiclone", "melatonin",
}

_DOSE_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9\-]{2,})\s*(\d+(?:\.\d+)?)\s*(mg|mcg|µg|ug|g|ml|units?|iu)\b",
    re.I,
)
_FREQ_RE = re.compile(
    r"\b(once|twice|three\s+times|four\s+times)\s+(?:a|per)\s+day\b"
    r"|\b(?:qd|od|bid|tid|qid|qhs|prn|q\d+h)\b"
    r"|\bevery\s+(\d+)\s*(?:hours?|h)\b"
    r"|\b(?:daily|nightly|weekly|every\s+morning|every\s+evening|at\s+bedtime)\b",
    re.I,
)
_BP_RE = re.compile(r"\b(\d{2,3})\s*/\s*(\d{2,3})\b")
_HR_RE = re.compile(r"\b(?:hr|heart\s+rate|pulse)\D{0,12}(\d{2,3})\b", re.I)
_TEMP_RE = re.compile(
    r"\b(?:temp(?:erature)?\s*[:=]?\s*)?(\d{2}(?:\.\d)?)\s*(?:°\s*c|degrees?\s+c)\b", re.I
)
_SPO2_RE = re.compile(
    r"\b(?:spo2|sao2|o2\s+sat(?:uration)?|oxygen\s+saturation)\D{0,12}(\d{2,3})\b", re.I
)
_GLU_RE = re.compile(
    r"\b(?:glucose|blood\s+sugar|hba1c|a1c)\D{0,12}(\d{1,3}(?:\.\d)?)\s*(?:mg/dl|mmol/l|%)?",
    re.I,
)

_STOP_RE = re.compile(
    r"\b(?:stop(?:ped)?|discontinu(?:e|ed)|ceased|withdrawn?|held|no\s+longer\s+take)\b", re.I
)
_CHANGE_RE = re.compile(
    r"\b(?:increas(?:e|ed)|decreas(?:e|ed)|reduc(?:e|ed)|titrat(?:e|ed)|"
    r"dose\s+(?:was\s+)?(?:changed|adjusted)|switch(?:ed)?)\b", re.I
)
_START_RE = re.compile(
    r"\b(?:start(?:ed)?|initiat(?:e|ed)|began|begin|added|commenc(?:e|ed)|"
    r"prescrib(?:e|ed)|new\s+medication|put\s+on)\b", re.I
)
_ALLERGY_RE = re.compile(r"\b(?:allergic\s+to|allergy\s+to|intoleran(?:t|ce)\s+to)\s+([^.;\n]+)", re.I)
_DIAG_RE = re.compile(
    r"\b(?:diagnos(?:ed|is)\s+(?:with|of)?|impression|assessment|found\s+to\s+have)\b", re.I
)
_FOLLOWUP_RE = re.compile(
    r"\b(?:follow[\s-]?up|review\s+in|return\s+in|seen\s+in|appointment\s+in|recheck\s+in)\b", re.I
)
_PROCEDURE_RE = re.compile(
    r"\b(?:surgery|biopsy|endoscop\w*|colonoscop\w*|x-?ray|ct\s+scan|mri|ultrasound|ecg|ekg)\b",
    re.I,
)
_SYMPTOMS = (
    "nausea", "vomiting", "chest pain", "shortness of breath", "dyspnea", "dizziness",
    "headache", "fatigue", "rash", "swelling", "edema", "bleeding", "confusion", "fever",
    "palpitations", "blurred vision", "weakness", "abdominal pain", "diarrhea",
    "constipation", "insomnia", "cough", "sore throat", "numbness", "tingling",
    "weight loss", "weight gain", "loss of appetite", "chills", "sweating", "tremor",
)
_SYMPTOM_RE = re.compile(r"\b(?:" + "|".join(s.replace(" ", r"\s+") for s in _SYMPTOMS) + r")\b", re.I)
_INTERVAL_RE = re.compile(r"\b(?:in|after)\s+(\d+)\s*(day|days|week|weeks|month|months)\b", re.I)


@dataclass
class Event:
    doc_id: str
    doc_title: str
    doc_date: str | None
    event_date: str | None
    date_source: str          # explicit | inherited | document | unknown
    kind: str
    summary: str
    evidence: str
    medications: list[str] = field(default_factory=list)
    stopped: list[str] = field(default_factory=list)
    started: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    allergens: list[str] = field(default_factory=list)
    doses: list[str] = field(default_factory=list)
    frequency: str | None = None
    vitals: dict = field(default_factory=dict)
    symptoms: list[str] = field(default_factory=list)
    followup_due: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def split_sentences(text: str) -> list[str]:
    """Split into sentences while keeping abbreviations such as 'Dr.' intact."""
    out: list[str] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = _SPLIT_RE.split(line)
        buf = ""
        for part in parts:
            buf = f"{buf} {part}".strip() if buf else part
            if _ABBREV_END.search(buf):
                continue
            out.append(buf)
            buf = ""
        if buf:
            out.append(buf)
    return out


def _extract_meds(sentence: str, cleaned: str) -> tuple[list[str], list[str]]:
    """Return (medication names, dose strings). Doses anchor the drug names."""
    meds: list[str] = []
    doses: list[str] = []
    for m in _DOSE_RE.finditer(cleaned):
        name = m.group(1).lower()
        if name in {"take", "took", "dose", "total", "daily", "per", "up", "over", "after",
                    "before", "with", "for", "and", "plus", "tablet", "tablets", "capsule",
                    "capsules", "of", "the", "at", "about", "around", "than", "level", "score"}:
            continue
        if name not in meds:
            meds.append(name)
        doses.append(f"{m.group(2)} {m.group(3).lower()}")
    low = sentence.lower()
    for drug in _KNOWN_DRUGS:
        if re.search(rf"\b{re.escape(drug)}\b", low) and drug not in meds:
            meds.append(drug)
    return meds, doses


def _extract_vitals(cleaned: str) -> dict:
    vitals: dict = {}
    m = _BP_RE.search(cleaned)
    if m:
        vitals["bp_systolic"] = int(m.group(1))
        vitals["bp_diastolic"] = int(m.group(2))
    m = _HR_RE.search(cleaned)
    if m:
        vitals["heart_rate"] = int(m.group(1))
    m = _TEMP_RE.search(cleaned)
    if m:
        vitals["temperature_c"] = float(m.group(1))
    m = _SPO2_RE.search(cleaned)
    if m:
        vitals["spo2"] = int(m.group(1))
    m = _GLU_RE.search(cleaned)
    if m:
        vitals["glucose"] = float(m.group(1))
    return vitals


def _followup_due(sentence: str, event_date: date | None) -> str | None:
    if not _FOLLOWUP_RE.search(sentence):
        return None
    m = _INTERVAL_RE.search(sentence)
    if not m or event_date is None:
        return None
    n = int(m.group(1))
    unit = m.group(2).lower()
    delta = n * (1 if unit.startswith("day") else 7 if unit.startswith("week") else 30)
    return (event_date + timedelta(days=delta)).isoformat()


def _classify(sentence: str, cleaned: str, meds: list[str], vitals: dict) -> str:
    if _ALLERGY_RE.search(sentence):
        return "allergy"
    if _STOP_RE.search(cleaned) and meds:
        return "medication_stop"
    if _CHANGE_RE.search(cleaned) and meds:
        return "medication_change"
    if _START_RE.search(cleaned) and meds:
        return "medication_start"
    if vitals:
        return "vitals"
    if _DIAG_RE.search(sentence):
        return "diagnosis"
    if _FOLLOWUP_RE.search(sentence):
        return "followup"
    if _PROCEDURE_RE.search(sentence):
        return "procedure"
    if _SYMPTOM_RE.search(sentence):
        return "symptom"
    return "note"


def _summary(kind: str, meds: list[str], doses: list[str], vitals: dict,
             symptoms: list[str], sentence: str, followup_due: str | None,
             allergens: list[str]) -> str:
    if kind == "allergy" and allergens:
        return "Allergy: " + ", ".join(allergens)
    if kind == "medication_stop":
        return "Stopped " + ", ".join(meds)
    if kind == "medication_start":
        dose = f" {doses[0]}" if doses else ""
        return f"Started {', '.join(meds)}{dose}"
    if kind == "medication_change":
        dose = f" {doses[0]}" if doses else ""
        return f"Changed {', '.join(meds)}{dose}"
    if kind == "vitals":
        bits = []
        if "bp_systolic" in vitals:
            bits.append(f"BP {vitals['bp_systolic']}/{vitals['bp_diastolic']}")
        if "heart_rate" in vitals:
            bits.append(f"HR {vitals['heart_rate']}")
        if "temperature_c" in vitals:
            bits.append(f"Temp {vitals['temperature_c']} C")
        if "spo2" in vitals:
            bits.append(f"SpO2 {vitals['spo2']}%")
        if "glucose" in vitals:
            bits.append(f"Glucose {vitals['glucose']}")
        if symptoms:
            bits.append(", ".join(symptoms))
        return "; ".join(bits) or sentence[:100]
    if kind == "followup":
        return f"Follow-up due {followup_due}" if followup_due else "Follow-up mentioned (no date)"
    if kind == "symptom":
        return "Symptom: " + ", ".join(symptoms)
    return sentence[:110]


def extract_events(
    text: str,
    *,
    doc_id: str = "doc-1",
    doc_title: str = "Clinical note",
    doc_date: date | None = None,
    reference_date: date,
) -> list[Event]:
    """Extract dated events from one document, inheriting dates sentence by sentence."""
    events: list[Event] = []
    carried: date | None = None
    for sentence in split_sentences(text):
        found = find_dates(sentence, reference_date)
        cleaned = strip_dates(sentence, reference_date)
        if found:
            event_date, source = found[0][2], "explicit"
            carried = event_date
        elif carried:
            event_date, source = carried, "inherited"
        elif doc_date:
            event_date, source = doc_date, "document"
        else:
            event_date, source = None, "unknown"

        meds, doses = _extract_meds(sentence, cleaned)
        vitals = _extract_vitals(cleaned)
        allergens = [a.strip(" ,") for a in _ALLERGY_RE.findall(sentence)] if _ALLERGY_RE.search(sentence) else []
        allergens = [a for a in allergens if a]
        symptoms = [s.lower() for s in _SYMPTOM_RE.findall(sentence)]
        kind = _classify(sentence, cleaned, meds, vitals)
        freq_m = _FREQ_RE.search(cleaned)
        frequency = freq_m.group(0).lower() if freq_m else None
        due = _followup_due(sentence, event_date)

        if kind == "note" and not (meds or vitals or symptoms or allergens or due):
            continue

        events.append(
            Event(
                doc_id=doc_id,
                doc_title=doc_title,
                doc_date=doc_date.isoformat() if doc_date else None,
                event_date=event_date.isoformat() if event_date else None,
                date_source=source,
                kind=kind,
                summary=_summary(kind, meds, doses, vitals, symptoms, sentence, due, allergens),
                evidence=sentence,
                medications=meds,
                stopped=meds if kind == "medication_stop" else [],
                started=meds if kind == "medication_start" else [],
                changed=meds if kind == "medication_change" else [],
                allergens=allergens,
                doses=doses,
                frequency=frequency,
                vitals=vitals,
                symptoms=symptoms,
                followup_due=due,
            )
        )
    return events
