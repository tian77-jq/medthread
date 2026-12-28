# MedThread

**A deterministic medication timeline and conflict checker for family caregivers.**

Submission for the **AWS Amplify Your Ideas** hackathon — category `#social-good`.

MedThread is the standalone English-first edition derived from an internal prototype
engine. This repository is self-contained: new name, new English engine, new interface,
global emergency numbers. The prototype itself is not included here and is not part of
this submission.

## What it does

1. **Crisis screen first.** Self-harm, overdose and poisoning phrases are caught by code
   *before* any model is called; the reply is fixed and carries local emergency numbers.
2. **Dated timeline.** Sentences are dated by the event date written in the text
   ("Dec 10, 2026", "12月10日", "yesterday", "上周三"), not by when the note was filed.
3. **Medication reconciliation.** Fixed rules compare the medication list with what the
   documents say happened: stopped-but-listed, started-but-not-recorded, allergy conflicts,
   drug–drug interactions, duplicate therapy, and a most-recent blood pressure still high.
4. **The model only narrates.** A language model phrases the findings in plain language;
   it never computes a date, never decides a conflict, and never sees a crisis message.

## Status

| Area | State |
|---|---|
| English deterministic engine (`app/services/en/`) | working — 30 tests: dates, timeline, reconciliation R1–R6, crisis screen |
| English-first UI (`/en`) | working — `?demo=1` loads a worked example |
| Global emergency numbers | working on the English path (911/999/112/120, 988/116 123/13 11 14/12356) |
| Chinese-language path (legacy prototype) | kept unchanged — 387 baseline tests pass |
| Bedrock narration adapter | pending |
| Amplify Gen 3 deployment | pending |

## Run locally

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt httpx
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m uvicorn app.main:app --port 8000
# open http://127.0.0.1:8000/en?demo=1
```

API: `POST /api/v1/en/analyze` takes `documents[]`, `current_medications[]`,
`allergies[]`, `as_of`, `question` and returns the dated timeline plus conflict
findings with verbatim evidence.

Environment variables for the model layer are documented in `app/services/llm.py`.

## Docs

- `docs/aws/01_执行计划与AWS清单.md` — deadline plan, AWS account checklist, 8 required materials
- `docs/aws/02_演示脚本.md` — 3-minute demo script
- `docs/archive/README_pre_aws.md` — the prototype README kept for reference
