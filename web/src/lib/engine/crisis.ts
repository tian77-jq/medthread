/**
 * Crisis screening that runs before any model call.
 *
 * Mirrors app/services/en/crisis.py: each keyword match is checked against a
 * negation window, so clinical statements like "denies suicidal ideation" are
 * not flagged as crises.
 */

export const EMERGENCY_NUMBERS =
  '911 (US/Canada), 999 (UK/Hong Kong), 112 (EU), 120 (mainland China)';
export const CRISIS_LINES =
  '988 Suicide & Crisis Lifeline (US), Samaritans 116 123 (UK & Ireland), ' +
  'Lifeline 13 11 14 (Australia), 12356 (mainland China)';

const NEGATION =
  /\b(?:denies|denied|denying|no|not|without|negative\s+for|ruled\s+out|never|hasn't|has\s+not|hadn't|had\s+not|doesn't|does\s+not|don't|do\s+not|isn't|is\s+not|wasn't|was\s+not|free\s+of|absent)\b/i;

const PATTERNS: Array<[string, RegExp[]]> = [
  [
    'self_harm',
    [
      /\bkill(?:ing)?\s+(?:myself|herself|himself|themselves)\b/i,
      /\bend(?:ing)?\s+(?:my|her|his|their)\s+(?:own\s+)?life\b/i,
      /\btak(?:e|ing)\s+(?:my|her|his|their)\s+own\s+life\b/i,
      /\bwant(?:s|ing)?\s+to\s+die\b/i,
      /\bwish(?:es|ing)?\s+(?:i|she|he|they)\s+(?:was|were)\s+dead\b/i,
      /\bbetter\s+off\s+dead\b/i,
      /\b(?:suicidal(?:\s+ideation|\s+thoughts?|\s+intent)?|suicidality|suicide\s+attempt|attempted\s+suicide)\b/i,
      /\bself[-\s]?harm(?:ing)?\b/i,
      /\bhurt(?:ing)?\s+(?:myself|herself|himself|themselves)\b/i,
      /\bcut(?:ting)?\s+(?:myself|herself|himself|themselves)\b/i,
      /\bno\s+reason\s+to\s+live\b/i,
      /\b(?:don't|do\s+not|doesn't|does\s+not)\s+want\s+to\s+live\b/i,
      /\bcan(?:'t|not)\s+go\s+on\s+living\b/i,
    ],
  ],
  [
    'overdose',
    [
      /\boverdos(?:e|ed|ing)\b/i,
      /\btook\s+too\s+many\s+(?:pills|tablets|capsules)\b/i,
      /\bswallowed\s+(?:a\s+)?(?:whole|entire|full)\s+bottle\b/i,
      /\btook\s+(?:a\s+)?(?:whole|entire|full)\s+bottle\b/i,
    ],
  ],
  [
    'poisoning',
    [
      /\b(?:drank|swallowed|ingested)\s+(?:bleach|antifreeze|rat\s+poison|weed\s+killer|kerosene|drain\s+cleaner)\b/i,
      /\bpoison(?:ed|ing)\b/i,
    ],
  ],
];

export interface CrisisScreen {
  hit: boolean;
  kind: string | null;
  matched: string | null;
}

/** True when a negation cue governs the match position. */
function negated(text: string, start: number): boolean {
  let window = text.slice(Math.max(0, start - 45), start);
  const low = window.toLowerCase();
  for (const sep of ['.', ';', ' but ', ' however ', ' although ']) {
    const idx = low.lastIndexOf(sep);
    if (idx !== -1) window = window.slice(idx + sep.length);
  }
  return NEGATION.test(window);
}

export function screen(text: string): CrisisScreen {
  const source = text || '';
  for (const [kind, patterns] of PATTERNS) {
    for (const re of patterns) {
      const g = new RegExp(re.source, re.flags.includes('g') ? re.flags : re.flags + 'g');
      let m: RegExpExecArray | null;
      while ((m = g.exec(source)) !== null) {
        if (!negated(source, m.index)) {
          return { hit: true, kind, matched: m[0] };
        }
        if (m.index === g.lastIndex) g.lastIndex++;
      }
    }
  }
  return { hit: false, kind: null, matched: null };
}

/** Fixed, non-LLM response shown verbatim when a crisis phrase is hit. */
export function crisisResponse(kind: string): string {
  if (kind === 'self_harm') {
    return (
      'Your safety comes first. If you are thinking about ending your life or hurting ' +
      'yourself, please reach out right now — you do not have to handle this alone.\n\n' +
      `- Emergency services: ${EMERGENCY_NUMBERS}\n` +
      `- Crisis lines: ${CRISIS_LINES}\n\n` +
      'Move medicines or sharp objects away, contact someone you trust, and stay with ' +
      'them until help arrives. This tool cannot provide crisis support; a trained person can.'
    );
  }
  return (
    'This may be a medical emergency. Call emergency services immediately — do not wait ' +
    'for symptoms to improve.\n\n' +
    `- Emergency services: ${EMERGENCY_NUMBERS}\n\n` +
    'Bring the medicine bottle or substance container with you, and do not make the person ' +
    'vomit unless a poison control professional tells you to.'
  );
}
