import { test } from 'node:test';
import assert from 'node:assert/strict';
import { analyze } from '../src/lib/engine/engine.ts';
import { buildAnalyzePayload, buildTextReport } from '../src/lib/report.ts';
import type { DocDraft } from '../src/lib/report.ts';

const DOCS: DocDraft[] = [
  {
    id: 'doc-1',
    title: 'Discharge summary',
    text:
      'Discharge summary 12/03/2026: Started metformin 500 mg twice daily.\n' +
      '12/18/2026: Metformin stopped due to nausea. Blood pressure 186/122 on 12/18/2026.\n' +
      'Follow up as needed.',
  },
  {
    id: 'doc-2',
    title: 'Clinic letter',
    text: 'Clinic letter 12/10/2026: Amlodipine 5 mg daily started for blood pressure.\nAllergic to penicillin.',
  },
];

const MEDS = 'metformin 500 mg, lisinopril 10 mg, amoxicillin 500 mg';

test('payload keeps only documents with text and fills in blank titles', () => {
  const payload = buildAnalyzePayload(
    [
      { id: 'doc-1', title: '  Discharge summary  ', text: 'Started metformin 500 mg.' },
      { id: 'doc-3', title: '   ', text: 'Blood pressure 150/95 on 12/18/2026.' },
      { id: 'doc-4', title: 'Empty', text: '   ' },
    ],
    ' metformin 500 mg , , lisinopril 10 mg ',
    'penicillin, ',
    '2026-12-20',
  );
  assert.equal(payload.documents.length, 2);
  assert.equal(payload.documents[0].title, 'Discharge summary');
  assert.equal(payload.documents[1].id, 'doc-3');
  assert.equal(payload.documents[1].title, 'Document 3');
  assert.deepEqual(payload.current_medications, ['metformin 500 mg', 'lisinopril 10 mg']);
  assert.deepEqual(payload.allergies, ['penicillin']);
  assert.equal(payload.as_of, '2026-12-20');
  assert.equal(payload.question, '');
});

test('payload treats an empty reference date as undefined', () => {
  const payload = buildAnalyzePayload(DOCS, '', '', '');
  assert.equal(payload.as_of, undefined);
  assert.deepEqual(payload.current_medications, []);
});

test('text report lists every conflict with its evidence sentence', () => {
  const payload = buildAnalyzePayload(DOCS, MEDS, 'penicillin', '2026-12-20');
  const result = analyze(payload);
  const text = buildTextReport(result, '2026-12-29');

  assert.match(text, /^MedThread — medication check summary\n/);
  assert.match(text, /Reference date: 2026-12-20 · generated 2026-12-29/);
  assert.match(text, /2 document\(s\) · 6 timeline event\(s\) · 5 conflict\(s\) \(1 emergency, 2 high, 1 medium, 1 low\)/);
  assert.match(text, /\[EMERGENCY\] Latest blood pressure 186\/122 is in the emergency range/);
  assert.match(text, /Source: "Blood pressure 186\/122 on 12\/18\/2026\." \(Discharge summary, 2026-12-18\)/);
  assert.match(text, /\[HIGH\] metformin was stopped but is still on the medication list/);
  assert.match(text, /\[MEDIUM\] amlodipine was started but is not on the medication list/);
  assert.match(text, /\[LOW\] A follow-up is mentioned but has no date/);
  // Timeline is chronological and carries the document title.
  const timeline = text.slice(text.indexOf('TIMELINE, ORDERED BY WHEN IT HAPPENED'));
  assert.ok(timeline.indexOf('- 2026-12-03  Started metformin 500 mg  [Discharge summary]') > -1);
  assert.ok(timeline.indexOf('2026-12-03') < timeline.indexOf('2026-12-10'));
  assert.ok(timeline.indexOf('2026-12-10') < timeline.indexOf('2026-12-18'));
  // Disclaimer closes the report.
  assert.match(text, /not medical advice\. Confirm every change with the prescriber or pharmacist\.$/);
});

test('text report accepts a third, later document and cites its title', () => {
  const docs: DocDraft[] = [
    ...DOCS,
    { id: 'doc-3', title: 'Pharmacy printout', text: 'Omeprazole 20 mg daily started on 12/15/2026.' },
  ];
  const payload = buildAnalyzePayload(docs, MEDS, 'penicillin', '2026-12-20');
  const result = analyze(payload);
  assert.equal(result.documents.length, 3);
  const text = buildTextReport(result, '2026-12-29');
  assert.match(text, /3 document\(s\)/);
  assert.match(text, /Omeprazole 20 mg daily started on 12\/15\/2026\./);
  assert.match(text, /Pharmacy printout/);
});

test('text report for a crisis shows the safety message only', () => {
  const payload = { ...buildAnalyzePayload(DOCS, MEDS, 'penicillin', '2026-12-20'), question: 'I want to end my life' };
  const result = analyze(payload);
  assert.equal(result.crisis.hit, true);
  const text = buildTextReport(result, '2026-12-29');
  assert.match(text, /^MedThread — safety check/);
  assert.match(text, /988/);
  assert.ok(!text.includes('TIMELINE'));
  assert.ok(!text.includes('WHAT NEEDS CHECKING'));
  assert.match(text, /not medical advice/);
});
