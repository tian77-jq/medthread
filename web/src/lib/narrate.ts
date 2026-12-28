/**
 * Optional narration layer: Amazon Bedrock DeepSeek-V3.2.
 *
 * The model only rewrites the structured findings into plain language. It is
 * never asked to compute a date, decide a conflict, or handle a crisis (crisis
 * results short-circuit before this function is called).
 *
 * When Bedrock is not configured (no credentials / BEDROCK_ENABLED != 1), the
 * function returns null and the UI simply shows the rule output.
 */
import { BedrockRuntimeClient, ConverseCommand } from '@aws-sdk/client-bedrock-runtime';
import type { AnalyzeResult } from './engine/types.ts';

export const DEFAULT_MODEL_ID = process.env.BEDROCK_MODEL_ID || 'deepseek.v3.2';
export const DEFAULT_REGION = process.env.AWS_REGION || 'us-east-1';

export interface Narration {
  text: string;
  model: string;
  region: string;
}

export function bedrockConfigured(): boolean {
  if (process.env.BEDROCK_ENABLED === '1') return true;
  return Boolean(process.env.AWS_ACCESS_KEY_ID && process.env.AWS_SECRET_ACCESS_KEY);
}

const SYSTEM_PROMPT = [
  'You are the narration layer of MedThread, a medication timeline checker.',
  'You receive a JSON summary produced by deterministic rules: dated events, conflicts with severity, and evidence sentences.',
  'Rules you must follow:',
  '1. Do not add any fact, date, medicine, dose or number that is not present in the JSON.',
  '2. Do not change severities and do not invent conflicts.',
  '3. Write 2-4 short sentences of plain English a family caregiver can act on: lead with the most severe finding, then what to do next.',
  '4. If there are no conflicts, say so plainly and mention the latest reading or event.',
  '5. Never give a diagnosis. End by telling the reader to confirm with their prescriber or pharmacist.',
].join('\n');

function buildPrompt(result: AnalyzeResult): string {
  const slim = {
    as_of: result.as_of,
    counts: result.counts,
    conflicts: result.conflicts.map((c) => ({
      severity: c.severity,
      title: c.title,
      action: c.action,
      medications: c.medications,
    })),
    latest_events: result.events.slice(-5).map((e) => ({
      event_date: e.event_date,
      kind: e.kind,
      summary: e.summary,
    })),
  };
  return `Summarise these findings for the caregiver:\n${JSON.stringify(slim, null, 2)}`;
}

export async function narrate(result: AnalyzeResult): Promise<Narration | null> {
  if (result.short_circuited || !bedrockConfigured()) return null;
  try {
    const client = new BedrockRuntimeClient({ region: DEFAULT_REGION });
    const res = await client.send(
      new ConverseCommand({
        modelId: DEFAULT_MODEL_ID,
        system: [{ text: SYSTEM_PROMPT }],
        messages: [{ role: 'user', content: [{ text: buildPrompt(result) }] }],
        inferenceConfig: { maxTokens: 400, temperature: 0.2 },
      }),
    );
    const parts = res.output?.message?.content ?? [];
    const text = parts
      .map((p) => ('text' in p && p.text ? p.text : ''))
      .join('')
      .trim();
    if (!text) return null;
    return { text, model: DEFAULT_MODEL_ID, region: DEFAULT_REGION };
  } catch {
    // Narration is optional: the rule output must stay available if Bedrock fails.
    return null;
  }
}
