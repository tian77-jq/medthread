/**
 * Framework-free request handler for POST /api/analyze.
 *
 * Kept separate from the Next.js route so it can be tested with plain Node
 * (node --test) without the Next runtime.
 */
import { analyze } from './engine/engine.ts';
import { narrate } from './narrate.ts';
import type { AnalyzeInput, AnalyzeResult } from './engine/types.ts';

export interface HandlerResult {
  status: number;
  body: (AnalyzeResult & { narration?: unknown }) | { error: string };
}

function stringList(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value.filter((v): v is string => typeof v === 'string').map((v) => v.trim()).filter(Boolean);
}

export async function handleAnalyze(raw: unknown): Promise<HandlerResult> {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return { status: 422, body: { error: 'documents must be an array' } };
  }
  const body = raw as Record<string, unknown>;
  if (!Array.isArray(body.documents)) {
    return { status: 422, body: { error: 'documents must be an array' } };
  }

  const documents = (body.documents as Array<Record<string, unknown>>).map((d, i) => ({
    id: typeof d?.id === 'string' ? d.id : `doc-${i + 1}`,
    title: typeof d?.title === 'string' ? d.title : `Document ${i + 1}`,
    date: typeof d?.date === 'string' && d.date ? d.date : undefined,
    text: typeof d?.text === 'string' ? d.text : '',
  }));

  const input: AnalyzeInput = {
    documents,
    current_medications: stringList(body.current_medications),
    allergies: stringList(body.allergies),
    as_of: typeof body.as_of === 'string' && body.as_of ? body.as_of : undefined,
    question: typeof body.question === 'string' ? body.question : '',
  };

  const result = analyze(input);
  const narration = result.short_circuited ? null : await narrate(result);
  return { status: 200, body: { ...result, narration } };
}
