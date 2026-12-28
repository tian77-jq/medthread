/**
 * MedThread English engine: fixed pipeline, no model in the loop.
 *
 *   crisis screen -> sentence extraction -> date-ordered timeline -> conflict checks
 *
 * Mirrors app/services/en/engine.py. The language model only narrates the
 * structured output produced here.
 */
import { crisisResponse, screen } from './crisis.ts';
import { toReference } from './dates.ts';
import { extractEvents } from './extract.ts';
import { reconcile } from './reconcile.ts';
import type { AnalyzeInput, AnalyzeResult, ClinicalEvent } from './types.ts';

export const ENGINE_VERSION = 'en-rules-1.0';

function sortEvents(events: ClinicalEvent[]): ClinicalEvent[] {
  return events
    .map((ev, i) => ({ ev, i }))
    .sort((a, b) => {
      const au = a.ev.event_date === null ? 1 : 0;
      const bu = b.ev.event_date === null ? 1 : 0;
      if (au !== bu) return au - bu;
      const d = (a.ev.event_date || '').localeCompare(b.ev.event_date || '');
      return d !== 0 ? d : a.i - b.i;
    })
    .map((x) => x.ev);
}

function isoOf(d: Date): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())}`;
}

export function analyze(input: AnalyzeInput): AnalyzeResult {
  const ref = input.as_of ? toReference(input.as_of) : toReference(new Date());
  const refIso = isoOf(ref);
  const documents = input.documents || [];

  // 1. Crisis screening runs first and short-circuits everything else.
  for (const text of [input.question || '', ...documents.map((d) => d.text || '')]) {
    const hit = screen(text);
    if (hit.hit) {
      return {
        as_of: refIso,
        short_circuited: true,
        crisis: {
          hit: true,
          kind: hit.kind,
          matched: hit.matched,
          message: crisisResponse(hit.kind || 'overdose'),
        },
        documents: [],
        events: [],
        conflicts: [],
        counts: { documents: 0, events: 0, conflicts: 0, by_severity: {} },
        meta: { engine: ENGINE_VERSION, model_in_loop: false },
      };
    }
  }

  // 2. Sentence-level extraction, one document at a time.
  const allEvents: ClinicalEvent[] = [];
  const docMeta: AnalyzeResult['documents'] = [];
  documents.forEach((doc, idx) => {
    const docId = String(doc.id || `doc-${idx + 1}`);
    const title = String(doc.title || `Document ${idx + 1}`);
    const docDate = doc.date ? toReference(doc.date) : null;
    const docDateIso = docDate ? isoOf(docDate) : null;
    const events = extractEvents(doc.text || '', {
      docId,
      docTitle: title,
      docDate: docDateIso,
      referenceDate: docDateIso || refIso,
    });
    allEvents.push(...events);
    docMeta.push({ id: docId, title, date: docDateIso, events: events.length });
  });

  // 3. Timeline ordered by when things happened, not when they were written.
  const timeline = sortEvents(allEvents);

  // 4. Conflict checks against the current list and documented allergies.
  const conflicts = reconcile(timeline, input.current_medications || [], input.allergies || []);

  const bySeverity: Record<string, number> = {};
  for (const c of conflicts) bySeverity[c.severity] = (bySeverity[c.severity] || 0) + 1;

  return {
    as_of: refIso,
    short_circuited: false,
    crisis: { hit: false, kind: null, matched: null, message: null },
    documents: docMeta,
    events: timeline,
    conflicts,
    counts: {
      documents: docMeta.length,
      events: timeline.length,
      conflicts: conflicts.length,
      by_severity: bySeverity,
    },
    meta: { engine: ENGINE_VERSION, model_in_loop: false },
  };
}
