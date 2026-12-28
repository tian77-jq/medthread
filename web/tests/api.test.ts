import { test } from 'node:test';
import assert from 'node:assert/strict';
import { handleAnalyze } from '../src/lib/handle.ts';

const BODY = {
  documents: [
    {
      id: 'doc-1',
      title: 'Discharge summary',
      date: '2026-12-03',
      text:
        'Discharge summary 12/03/2026: Started metformin 500 mg twice daily.\n' +
        '12/18/2026: Metformin stopped due to nausea. Blood pressure 186/122 on 12/18/2026.\n' +
        'Follow up as needed.',
    },
    {
      id: 'doc-2',
      title: 'Clinic letter',
      date: '2026-12-10',
      text: 'Clinic letter 12/10/2026: Amlodipine 5 mg daily started for blood pressure.\nAllergic to penicillin.',
    },
  ],
  current_medications: ['metformin 500 mg', 'lisinopril 10 mg', 'amoxicillin 500 mg'],
  allergies: ['penicillin'],
  as_of: '2026-12-20',
};

test('analyze handler returns dated timeline and conflicts', async () => {
  const { status, body } = await handleAnalyze(BODY);
  assert.equal(status, 200);
  const data = body as Record<string, any>;
  assert.equal(data.short_circuited, false);
  assert.equal(data.meta.model_in_loop, false);
  assert.equal(data.events[0].event_date, '2026-12-03');
  const types = new Set(data.conflicts.map((c: { type: string }) => c.type));
  for (const t of ['vital_alert', 'stopped_but_listed', 'allergy_conflict', 'started_not_listed', 'followup_without_date']) {
    assert.ok(types.has(t), t);
  }
  // Bedrock is not configured in tests, so narration degrades to null.
  assert.equal(data.narration, null);
});

test('analyze handler short-circuits on a crisis phrase', async () => {
  const { status, body } = await handleAnalyze({ ...BODY, question: 'I want to end my life' });
  assert.equal(status, 200);
  const data = body as Record<string, any>;
  assert.equal(data.short_circuited, true);
  assert.equal(data.crisis.hit, true);
  assert.equal(data.conflicts.length, 0);
  assert.equal(data.narration, null);
});

test('analyze handler rejects malformed bodies', async () => {
  const { status, body } = await handleAnalyze({ documents: 'not-a-list' });
  assert.equal(status, 422);
  assert.ok('error' in (body as object));
});
