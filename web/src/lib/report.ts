/**
 * Payload normalisation and the plain-text handoff report for the MedThread UI.
 *
 * Framework-free on purpose: the page uses it for "Copy summary"/"Print" and the
 * same functions are unit-tested with plain Node (node --test).
 */
import type { AnalyzeResult, Conflict, Evidence } from './engine/types.ts';

export interface DocDraft {
  id: string;
  title: string;
  text: string;
}

export interface AnalyzePayload {
  documents: Array<{ id: string; title: string; text: string }>;
  current_medications: string[];
  allergies: string[];
  as_of: string | undefined;
  question: string;
}

export function splitList(value: string): string[] {
  return value.split(',').map((s) => s.trim()).filter(Boolean);
}

/** 'doc-3' -> 3, so a blank title still reads "Document 3" after rows are removed. */
function docNumber(id: string, fallback: number): number {
  const n = Number(id.split('-')[1]);
  return Number.isFinite(n) && n > 0 ? n : fallback;
}

/**
 * Turn the form state into the POST /api/analyze body.
 * Blank documents are dropped; a blank title falls back to "Document N".
 */
export function buildAnalyzePayload(
  docs: DocDraft[],
  meds: string,
  allergies: string,
  asof: string,
): AnalyzePayload {
  const documents = docs
    .filter((d) => d.text.trim().length > 0)
    .map((d, i) => ({
      id: d.id,
      title: d.title.trim() || `Document ${docNumber(d.id, i + 1)}`,
      text: d.text,
    }));
  return {
    documents,
    current_medications: splitList(meds),
    allergies: splitList(allergies),
    as_of: asof || undefined,
    question: '',
  };
}

const SEVERITY_ORDER = ['emergency', 'high', 'medium', 'low'] as const;

const DISCLAIMER =
  'This summary comes from MedThread, a rule-based demonstration tool. ' +
  'It is not medical advice. Confirm every change with the prescriber or pharmacist.';

function evidenceLine(ev: Evidence): string {
  const where = ev.event_date ? `${ev.doc_title}, ${ev.event_date}` : ev.doc_title;
  return `      Source: "${ev.text}" (${where})`;
}

function conflictBlock(c: Conflict, index: number): string[] {
  const lines = [
    `${index + 1}. [${c.severity.toUpperCase()}] ${c.title}`,
    `   Why: ${c.detail}`,
    `   Do: ${c.action}`,
  ];
  for (const ev of c.evidence) lines.push(evidenceLine(ev));
  return lines;
}

function severitySummary(result: AnalyzeResult): string {
  const by = result.counts.by_severity || {};
  const parts = SEVERITY_ORDER.filter((s) => by[s] > 0).map((s) => `${by[s]} ${s}`);
  return parts.length ? ` (${parts.join(', ')})` : '';
}

/**
 * Plain-text version of a result, suitable for pasting into an email, a patient
 * portal message or a note to bring to an appointment.
 */
export function buildTextReport(result: AnalyzeResult, generatedAt?: string): string {
  const generated = generatedAt || new Date().toISOString().slice(0, 10);
  const out: string[] = [];

  if (result.crisis.hit) {
    out.push('MedThread — safety check');
    out.push(`Reference date: ${result.as_of} · generated ${generated}`);
    out.push('');
    out.push(result.crisis.message || 'This message needs urgent attention.');
    out.push('');
    out.push(DISCLAIMER);
    return out.join('\n');
  }

  out.push('MedThread — medication check summary');
  out.push(`Reference date: ${result.as_of} · generated ${generated}`);
  out.push('');
  out.push(
    `${result.counts.documents} document(s) · ${result.counts.events} timeline event(s) · ` +
      `${result.counts.conflicts} conflict(s)${severitySummary(result)}`,
  );
  out.push('');

  out.push('WHAT NEEDS CHECKING');
  if (result.conflicts.length === 0) {
    out.push('No conflicts were found between the timeline and the medication list.');
  } else {
    result.conflicts.forEach((c, i) => {
      out.push(...conflictBlock(c, i));
    });
  }
  out.push('');

  out.push('TIMELINE, ORDERED BY WHEN IT HAPPENED');
  if (result.events.length === 0) {
    out.push('No dated events were found in the text.');
  } else {
    for (const ev of result.events) {
      const when = ev.event_date || 'Undated';
      out.push(`- ${when}  ${ev.summary}  [${ev.doc_title}]`);
    }
  }
  out.push('');
  out.push(DISCLAIMER);
  return out.join('\n');
}
