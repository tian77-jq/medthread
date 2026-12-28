# MedThread: a medication timeline that a family caregiver can actually check

**Category:** `#social-good`
**Track:** AWS Amplify Your Ideas
**Live app:** https://ypono2dvhn--medthread.amplify.app/?demo=1
**Code repository:** https://github.com/tian77-jq/medthread (MIT License)
**Demo video:** https://v.youku.com/v_show/id_XNjYzMzYxOTkyOA==.html

## The problem

When an older parent comes home from hospital, the family does not receive one clean medication list. They receive a discharge summary dated one day, a clinic letter dated another, a handwritten list on the fridge, and a verbal instruction from a nurse. Nobody has reconciled them. In our own family, a medicine that had been stopped at discharge was still sitting on the fridge list two weeks later, while a new blood-pressure drug was missing from it entirely.

General-purpose chatbots are a poor fit for this moment. Given the same notes twice, they can produce two different timelines, attach the wrong date to a sentence, or soften a serious interaction into vague reassurance. A caregiver needs the opposite: the same input must always produce the same dated timeline, the same flags, and the exact sentence that justifies each flag.

## What MedThread does

MedThread is an English-first web app deployed on AWS Amplify. A caregiver pastes up to two clinical documents, types the current medication list and known allergies, and clicks **Analyze**. The app returns:

1. A **dated timeline** in which each sentence is placed on the day the event actually happened — `"12/18/2026: Metformin stopped due to nausea"` lands on December 18, not on the day the note was uploaded. Dates are parsed from ISO, US and European formats, month names and relative references; a line without its own date inherits the last explicit date and marks its source as `inherited`.
2. A set of **conflict cards** with severity (`emergency`, `high`, `medium`, `low`), plain-language action text, and verbatim evidence quotes from the source documents. Six fixed rules cover stopped-but-listed medication, newly started medication missing from the list, allergy-class and cross-class conflicts, duplicate therapy, a most-recent blood-pressure reading that remains elevated, and follow-up instructions without a date.
3. A **crisis screen that runs before any model call**. Self-harm, overdose and poisoning phrases short-circuit to a fixed help card containing real emergency and crisis lines (911, 999, 112, 120, 988, 116 123, 13 11 14, 12356). Negated phrasing such as `"denies suicidal ideation"` is explicitly excluded.

The built-in demo uses two synthetic documents and produces six events and five conflicts — including a stopped drug still on the list and an antibiotic in the same class as a recorded penicillin allergy. No real patient data is used anywhere in the repository.

## The aha: keep the model out of the loop

The architectural decision that defines MedThread is that **the language model never computes a date, never decides a conflict, and never sees a crisis message**. A deterministic TypeScript engine (`web/src/lib/engine/`) performs parsing, timeline construction and rule evaluation. An optional narration adapter (`web/src/lib/narrate.ts`) then calls Amazon Bedrock's Converse API with `deepseek.v3.2` in `us-east-1`, giving the model only a slim JSON summary of the already-computed findings and a strict prompt: add no facts, change no severity, invent no conflicts, give no diagnosis, and always tell the reader to confirm with a prescriber or pharmacist. In the deployed build this adapter is switched off: our Bedrock model-access request for this account was declined by AWS Support (case 179846665000007, 28 Dec 2026), and every Bedrock model we probed (Amazon Nova, DeepSeek, Titan) returns the same account-level verification error. The live app therefore returns `narration: null` and shows the deterministic findings only — which, by design, is already a complete answer.

This gives the product two properties that matter in a health-adjacent setting. First, **reproducibility**: 26 TypeScript engine tests and an equivalent 30-test Python reference implementation assert the same rule IDs and output shape, so the same notes generate the same flags every time. Second, **graceful degradation**: if Bedrock is not configured, lacks model access, or returns an error, the narration is simply `null` and the full rule output remains available. The app works without the model; the model only makes the result easier to read.

## Techniques worth sharing

- **Evidence-first output.** Every conflict carries the original sentence and its event date. A caregiver can check the claim against the paper in their hand instead of trusting a black box.
- **Date provenance.** Each timeline event records whether its date came from the sentence, was inherited from the previous line, came from the document header, or was absent. Ambiguity is shown, not hidden.
- **Negation-aware crisis screening.** A simple keyword filter would flag `"denies suicidal ideation"`. MedThread checks the surrounding negation window before short-circuiting.
- **Rule portability.** The Python reference engine and the TypeScript production engine share rule IDs (R1–R6) and data contracts, which made it possible to test the clinical logic independently of the web framework.

## What we learned and what comes next

Building the same rules twice taught us that date inheritance and allergy-class matching are where implementations drift; explicit shared fixtures caught the drift immediately. We also learned that a "safe" LLM prompt is not a safety mechanism — safety belongs in code that runs before the prompt.

Next we want to add per-user saved histories with Amplify Auth and a managed Postgres backend, so a caregiver can accumulate notes over weeks rather than pasting them afresh, plus clinician-reviewed rule sets and multi-language document parsing. MedThread is not a diagnostic tool and makes no claim to be one.

## Running cost

MedThread is designed for the **AWS Amplify free Basic plan**: hosting, build and CDN delivery stay within the free tier for a hackathon-scale demo, so the baseline monthly infrastructure cost is **USD 0** within the included allowances. The only variable cost is optional Bedrock narration. In `us-east-1`, Amazon Bedrock on-demand pricing for DeepSeek v3.2 is **USD 0.62 per 1M input tokens** and **USD 1.85 per 1M output tokens**. One narration request sends roughly 600 input tokens and is capped at 400 output tokens, or about **USD 0.0011 per analysis**. At 1,000 analyses per month that is approximately **USD 1.10**; even at 5,000 analyses it stays near **USD 5.50**. A **USD 5 monthly AWS Budget alarm** is configured on the account as a guardrail, and crisis messages never reach Bedrock, so they incur zero inference cost. Inference is also skipped entirely when narration is disabled, keeping deterministic analysis free. Because narration is currently switched off on the deployed app (Bedrock access not approved), the actual inference cost today is **USD 0**; the DeepSeek figures above are the projected cost if the narration layer is turned on.
