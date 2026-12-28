import { test } from 'node:test';
import assert from 'node:assert/strict';
import { analyze } from '../src/lib/engine/engine.ts';
import { screen } from '../src/lib/engine/crisis.ts';
import { findDates, parseFirstDate } from '../src/lib/engine/dates.ts';

const REF = '2026-12-20';

// ---------------------------------------------------------------- dates

test('iso date', () => {
  assert.equal(parseFirstDate('Started on 2026-12-03.', REF), '2026-12-03');
});

test('us slash date', () => {
  assert.equal(parseFirstDate('Started 12/03/2026.', REF), '2026-12-03');
});

test('european slash date when first part over 12', () => {
  assert.equal(parseFirstDate('Seen 23/11/2026.', REF), '2026-11-23');
});

test('month name forms', () => {
  assert.equal(parseFirstDate('December 3, 2026 started', REF), '2026-12-03');
  assert.equal(parseFirstDate('3 Dec 2026 started', REF), '2026-12-03');
});

test('yearless date uses most recent past occurrence', () => {
  assert.equal(parseFirstDate('Started Dec 3.', REF), '2026-12-03');
  assert.equal(parseFirstDate('Started Dec 25.', REF), '2025-12-25');
});

test('relative dates', () => {
  assert.equal(parseFirstDate('Started yesterday.', REF), '2026-12-19');
  assert.equal(parseFirstDate('Started 3 days ago.', REF), '2026-12-17');
  assert.equal(parseFirstDate('Started last week.', REF), '2026-12-13');
  // 2026-12-20 is a Sunday; last Tuesday is 2026-12-15.
  assert.equal(parseFirstDate('Seen last Tuesday.', REF), '2026-12-15');
});

test('dose digits are not dates', () => {
  assert.deepEqual(findDates('Metformin 500 mg twice daily', REF), []);
});

// ---------------------------------------------------------------- timeline

const NOTE_A = `Discharge summary 12/03/2026: Started metformin 500 mg twice daily.
Blood pressure 172/98 on 12/18/2026.
Follow up in 2 weeks.
`;

const NOTE_B = `Clinic letter 12/10/2026: Lisinopril 10 mg daily added for blood pressure.
Allergic to penicillin.
`;

function allText(): string {
  return NOTE_A + NOTE_B;
}

test('timeline is sorted by event date across documents', () => {
  const result = analyze({
    documents: [
      { id: 'b', title: 'Clinic letter', date: '2026-12-10', text: NOTE_B },
      { id: 'a', title: 'Discharge summary', date: '2026-12-03', text: NOTE_A },
    ],
    as_of: REF,
  });
  const dates = result.events.map((e) => e.event_date);
  assert.equal(dates[0], '2026-12-03');
  assert.equal(dates[dates.length - 1], '2026-12-18');
  const dated = dates.filter(Boolean) as string[];
  assert.deepEqual(dated, [...dated].sort());
});

test('event date is not the document date', () => {
  const result = analyze({
    documents: [{ id: 'a', title: 'Discharge', date: '2026-12-03', text: NOTE_A }],
    as_of: REF,
  });
  const bp = result.events.filter((e) => e.kind === 'vitals');
  assert.equal(bp.length, 1);
  assert.equal(bp[0].event_date, '2026-12-18');
});

test('undated sentence inherits previous date', () => {
  const text = '12/18/2026: BP 172/98. Metformin stopped due to nausea.';
  const result = analyze({ documents: [{ id: 'a', title: 'Note', text }], as_of: REF });
  const stopped = result.events.filter((e) => e.kind === 'medication_stop');
  assert.equal(stopped.length, 1);
  assert.equal(stopped[0].event_date, '2026-12-18');
  assert.equal(stopped[0].date_source, 'inherited');
});

test('every event keeps verbatim evidence', () => {
  const result = analyze({
    documents: [
      { id: 'a', title: 'Discharge', text: NOTE_A },
      { id: 'b', title: 'Clinic', text: NOTE_B },
    ],
    as_of: REF,
  });
  const corpus = allText();
  for (const event of result.events) {
    assert.ok(event.evidence.length > 0);
    assert.ok(corpus.includes(event.evidence), event.evidence);
  }
});

test('engine reports no model in loop', () => {
  const result = analyze({ documents: [{ id: 'a', title: 'Note', text: NOTE_A }], as_of: REF });
  assert.equal(result.meta.model_in_loop, false);
});

// ---------------------------------------------------------------- conflicts

test('stopped medicine still on the list', () => {
  const text = '12/18/2026: Metformin stopped due to nausea.';
  const result = analyze({
    documents: [{ id: 'a', title: 'Note', text }],
    current_medications: ['metformin 500 mg', 'lisinopril 10 mg'],
    as_of: REF,
  });
  const finding = result.conflicts.find((c) => c.type === 'stopped_but_listed');
  assert.ok(finding);
  assert.equal(finding.severity, 'high');
  assert.deepEqual(finding.medications, ['metformin']);
  assert.ok(finding.evidence[0].text.includes('Metformin stopped'));
});

test('new medicine missing from the list', () => {
  const text = '12/10/2026: Amlodipine 5 mg daily started.';
  const result = analyze({
    documents: [{ id: 'a', title: 'Note', text }],
    current_medications: ['metformin 500 mg'],
    as_of: REF,
  });
  const finding = result.conflicts.find((c) => c.type === 'started_not_listed');
  assert.ok(finding);
  assert.deepEqual(finding.medications, ['amlodipine']);
  assert.equal(finding.severity, 'medium');
});

test('penicillin allergy with amoxicillin is high', () => {
  const result = analyze({
    documents: [{ id: 'a', title: 'Note', text: 'Allergic to penicillin.' }],
    current_medications: ['amoxicillin 500 mg'],
    as_of: REF,
  });
  const finding = result.conflicts.find((c) => c.type === 'allergy_conflict');
  assert.ok(finding);
  assert.equal(finding.severity, 'high');
  assert.deepEqual(finding.medications, ['amoxicillin']);
});

test('penicillin allergy with cephalexin is cross reactivity medium', () => {
  const result = analyze({
    documents: [{ id: 'a', title: 'Note', text: 'Allergic to penicillin.' }],
    current_medications: ['cephalexin 500 mg'],
    as_of: REF,
  });
  const finding = result.conflicts.find((c) => c.type === 'allergy_cross_reactivity');
  assert.ok(finding);
  assert.equal(finding.severity, 'medium');
});

test('duplicate class detected', () => {
  const result = analyze({
    documents: [{ id: 'a', title: 'Note', text: 'Routine review.' }],
    current_medications: ['lisinopril 10 mg', 'enalapril 5 mg'],
    as_of: REF,
  });
  const finding = result.conflicts.find((c) => c.type === 'duplicate_class');
  assert.ok(finding);
  assert.deepEqual([...finding.medications].sort(), ['enalapril', 'lisinopril']);
});

test('bp in emergency range is flagged', () => {
  const result = analyze({
    documents: [{ id: 'a', title: 'Note', text: '12/18/2026: BP 186/122.' }],
    as_of: REF,
  });
  const finding = result.conflicts.find((c) => c.type === 'vital_alert');
  assert.ok(finding);
  assert.equal(finding.severity, 'emergency');
  assert.equal(finding.evidence[0].event_date, '2026-12-18');
});

test('latest bp wins over older reading', () => {
  const text = '12/10/2026: BP 150/95.\n12/18/2026: BP 128/78.';
  const result = analyze({ documents: [{ id: 'a', title: 'Note', text }], as_of: REF });
  assert.equal(result.conflicts.filter((c) => c.type === 'vital_alert').length, 0);
});

test('followup without date is low severity', () => {
  const result = analyze({
    documents: [{ id: 'a', title: 'Note', text: '12/18/2026: Follow up as needed.' }],
    as_of: REF,
  });
  const finding = result.conflicts.find((c) => c.type === 'followup_without_date');
  assert.ok(finding);
  assert.equal(finding.severity, 'low');
});

test('followup with interval gets a due date', () => {
  const result = analyze({
    documents: [{ id: 'a', title: 'Note', text: '12/18/2026: Follow up in 2 weeks.' }],
    as_of: REF,
  });
  const follow = result.events.find((e) => e.kind === 'followup');
  assert.ok(follow);
  assert.equal(follow.followup_due, '2027-01-01');
  assert.equal(result.conflicts.filter((c) => c.type === 'followup_without_date').length, 0);
});

test('conflicts are ordered most severe first', () => {
  const text = '12/18/2026: Metformin stopped due to nausea. BP 186/122. Follow up as needed.';
  const result = analyze({
    documents: [{ id: 'a', title: 'Note', text }],
    current_medications: ['metformin 500 mg'],
    as_of: REF,
  });
  assert.equal(result.conflicts[0].severity, 'emergency');
  assert.equal(result.conflicts[result.conflicts.length - 1].severity, 'low');
});

// ---------------------------------------------------------------- crisis

test('crisis short circuits the pipeline', () => {
  const result = analyze({
    documents: [{ id: 'a', title: 'Note', text: '12/18/2026: BP 186/122. I want to kill myself.' }],
    as_of: REF,
  });
  assert.equal(result.short_circuited, true);
  assert.equal(result.crisis.hit, true);
  assert.equal(result.events.length, 0);
  assert.equal(result.conflicts.length, 0);
  assert.ok((result.crisis.message || '').includes('988'));
});

test('negated clinical risk is not a crisis', () => {
  for (const text of [
    'Patient denies suicidal ideation.',
    'No thoughts of self-harm. Mood improved.',
    'Negative for suicidality on screening.',
    'Patient is not suicidal and has no plans to hurt herself.',
  ]) {
    assert.equal(screen(text).hit, false, text);
  }
});

test('affirmative risk after a negated clause is still caught', () => {
  assert.equal(screen('No fever, but she wants to end her life.').hit, true);
  assert.equal(screen('Denies chest pain. He wants to die.').hit, true);
});

test('overdose and poisoning are detected', () => {
  assert.equal(screen('He took too many pills tonight.').hit, true);
  assert.equal(screen('Child swallowed bleach.').hit, true);
});
