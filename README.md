# MedThread

**A deterministic medication timeline and conflict checker for family caregivers.**

Submission for the **AWS Amplify Your Ideas** hackathon — category `#social-good`.

MedThread is the standalone English-first edition derived from an internal prototype
engine. This repository is self-contained: new name, new English engine, new interface,
global emergency numbers. The prototype itself is not included here and is not part of
this submission.

- **Live app (AWS Amplify, production):** https://hyz214mxp9--medthread.amplify.app/?demo=1
  (previous deployment, still serving the earlier build: https://ypono2dvhn--medthread.amplify.app/?demo=1)
- **Source:** https://github.com/tian77-jq/medthread — MIT License (see `LICENSE`)
- **Demo video:** https://v.youku.com/v_show/id_XNjYzMzYxOTkyOA==.html (Youku; public once platform review completes)
- **Article (AWS Builder Center):** https://builder.aws.com/project/3O6Sf1Q98s6Zaqc6dOXn6ajPIPB/medthread-a-deterministic-medication-timeline-a-family-caregiver-can-actually-check

## What it does

1. **Crisis screen first.** Self-harm, overdose and poisoning phrases are caught by code
   *before* any model is called; the reply is fixed and carries local emergency numbers.
2. **Dated timeline.** Sentences are dated by the event date written in the text
   ("Dec 10, 2026", "12月10日", "yesterday", "上周三"), not by when the note was filed.
3. **Medication reconciliation.** Fixed rules compare the medication list with what the
   documents say happened: stopped-but-listed, started-but-not-recorded, allergy conflicts,
   drug–drug interactions, duplicate therapy, and a most-recent blood pressure still high.
4. **Handoff summary.** Up to six documents (discharge summary, clinic letter, pharmacy printout)
   can be titled and combined. Any result can be copied as plain text or printed / saved as PDF
   as a one-page summary for the next appointment, with every conflict and its evidence.
5. **The model only narrates.** When Bedrock access is available, a language model phrases the
   findings in plain language; it never computes a date, never decides a conflict, and never sees
   a crisis message. On the current AWS account Bedrock is not approved (see Status), so the
   deployed app returns `narration: null` and shows the deterministic findings only.

## Status

| Area | State |
|---|---|
| English deterministic engine, Python (`app/services/en/`) | working — 30 tests: dates, timeline, reconciliation R1–R6, crisis screen |
| English deterministic engine, TypeScript (`web/src/lib/engine/`) | working — 26 equivalent tests, same rule IDs and output shape |
| Next.js single app (`web/`) | working — `/` UI + `POST /api/analyze`, `next build` passes; 34 tests (26 engine, 3 handler, 5 report); named multi-document input, copy summary and print/PDF handoff sheet |
| English-first UI on FastAPI (`/en`) | working — `?demo=1` loads a worked example |
| Global emergency numbers | working on the English path (911/999/112/120, 988/116 123/13 11 14/12356) |
| Chinese-language path (legacy prototype) | kept unchanged — 387 baseline tests pass |
| Bedrock narration adapter (`web/src/lib/narrate.ts`) | implemented, off by default; **Bedrock access declined 2026-12-28** (case 179846665000007 — account-level corporate verification blocks every model probed: Nova, DeepSeek, Titan; Anthropic also region-blocked) — live app runs deterministic-only with `narration: null` |
| Amplify Gen 3 deployment | live — app `medthread`, production https://hyz214mxp9--medthread.amplify.app (HTTP 200, `POST /api/analyze` verified: 5 conflicts / 6 events / 2 documents, `narration: null`, `model_in_loop: false`) |

## Architecture

```
web/                         Next.js 15 app (the Amplify target, single deployable)
  src/lib/engine/            TypeScript port of the Python engine (no model in the loop)
  src/lib/handle.ts          framework-free POST /api/analyze handler
  src/lib/narrate.ts         optional Bedrock DeepSeek-V3.2 narration layer
  src/app/                   English UI + /api/analyze route
app/services/en/             Python reference engine (same rules, same tests)
app/                         legacy Chinese prototype kept for the 387 baseline tests
```

## Run locally

Next.js app (the submission target):

```bash
cd web
npm install
npm test            # 34 tests: 26 engine + 3 handler + 5 report
npm run build
npm run dev         # http://127.0.0.1:3000/?demo=1
```

Python reference engine:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt httpx
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m uvicorn app.main:app --port 8000
# open http://127.0.0.1:8000/en?demo=1
```

## Model layer (Bedrock)

`web/src/lib/narrate.ts` calls Amazon Bedrock with the Converse API. Defaults:
`BEDROCK_MODEL_ID=deepseek.v3.2`, `AWS_REGION=us-east-1`. Status: AWS Support declined the
model-access request for this account on 2026-12-28 (case 179846665000007 — corporate
verification required; the same error is returned for `amazon.nova-micro-v1:0`,
`amazon.nova-lite-v1:0`, `amazon.nova-2-lite-v1:0`, `deepseek.r1-v1:0`, `deepseek.v3.2`;
Anthropic models are blocked for the region as well). The live deployment therefore runs with
narration disabled; the code path stays ready for an account that is approved. The call is skipped
unless `BEDROCK_ENABLED=1` or AWS credentials are present, and any error degrades
to `narration: null` so the rule output is always shown. The model only rewrites
the structured findings; it never computes dates or severities.

Environment variables for the legacy Python model layer are documented in
`app/services/llm.py`.

## Docs

- `docs/aws/01_执行计划与AWS清单.md` — deadline plan, AWS account checklist, 8 required materials
- `docs/aws/02_演示脚本.md` — 3-minute demo script
- `docs/aws/03_副本适配清单.md` — brand, engine and file changes applied to this standalone edition
- `docs/aws/04_submission_article.md` — 500+ word English submission article with running-cost estimate
- `docs/archive/README_pre_aws.md` — the prototype README kept for reference
