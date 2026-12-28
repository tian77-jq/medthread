/**
 * English date parsing for clinical notes.
 *
 * Mirrors app/services/en/dates.py so the Python and TypeScript engines agree
 * on every case covered by the shared test suite. All arithmetic is UTC so the
 * result never depends on the machine's timezone.
 */

const MONTHS: Record<string, number> = {
  jan: 1, january: 1, feb: 2, february: 2, mar: 3, march: 3, apr: 4, april: 4,
  may: 5, jun: 6, june: 6, jul: 7, july: 7, aug: 8, august: 8, sep: 9, sept: 9,
  september: 9, oct: 10, october: 10, nov: 11, november: 11, dec: 12, december: 12,
};

const MONTH_ALT = Object.keys(MONTHS).sort((a, b) => b.length - a.length).join('|');
const WEEKDAYS: Record<string, number> = {
  monday: 0, tuesday: 1, wednesday: 2, thursday: 3, friday: 4, saturday: 5, sunday: 6,
};

const ISO_RE = /\b(\d{4})-(\d{1,2})-(\d{1,2})\b/g;
const SLASH_RE = /\b(\d{1,2})\/(\d{1,2})\/(\d{2,4})\b/g;
const MDY_RE = new RegExp(`\\b(${MONTH_ALT})\\.?\\s+(\\d{1,2})(?:st|nd|rd|th)?,?\\s*(\\d{4})?\\b`, 'gi');
const DMY_RE = new RegExp(`\\b(\\d{1,2})(?:st|nd|rd|th)?\\s+(${MONTH_ALT})\\.?,?\\s*(\\d{4})?\\b`, 'gi');
const AGO_RE = /\b(\d{1,3})\s+(day|days|week|weeks|month|months)\s+ago\b/gi;
const LAST_WEEKDAY_RE = /\blast\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b/gi;

export interface DateSpan {
  start: number;
  end: number;
  date: string; // YYYY-MM-DD
}

function pad(n: number): string {
  return String(n).padStart(2, '0');
}

function iso(d: Date): string {
  return `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())}`;
}

/** Validate and return a UTC date, or null for impossible calendar days. */
function safeDate(y: number, m: number, d: number): Date | null {
  if (m < 1 || m > 12 || d < 1 || d > 31) return null;
  const dt = new Date(Date.UTC(y, m - 1, d));
  if (dt.getUTCFullYear() !== y || dt.getUTCMonth() !== m - 1 || dt.getUTCDate() !== d) return null;
  return dt;
}

function addDays(dt: Date, days: number): Date {
  const c = new Date(dt.getTime());
  c.setUTCDate(c.getUTCDate() + days);
  return c;
}

/** A date without a year refers to the most recent past occurrence. */
function resolveYearless(month: number, day: number, ref: Date): Date | null {
  let d = safeDate(ref.getUTCFullYear(), month, day);
  if (!d) return null;
  if (d.getTime() > ref.getTime()) d = safeDate(ref.getUTCFullYear() - 1, month, day);
  return d;
}

export function toReference(ref?: string | Date | null): Date {
  if (ref instanceof Date) {
    return new Date(Date.UTC(ref.getUTCFullYear(), ref.getUTCMonth(), ref.getUTCDate()));
  }
  const m = String(ref || '').match(/^(\d{4})-(\d{1,2})-(\d{1,2})/);
  if (m) return new Date(Date.UTC(+m[1], +m[2] - 1, +m[3]));
  const now = new Date();
  return new Date(Date.UTC(now.getFullYear(), now.getMonth(), now.getDate()));
}

export function findDates(text: string, reference: string | Date): DateSpan[] {
  const out: DateSpan[] = [];
  if (!text) return out;
  const ref = toReference(reference);
  const refTime = ref.getTime();
  let m: RegExpExecArray | null;

  ISO_RE.lastIndex = 0;
  while ((m = ISO_RE.exec(text)) !== null) {
    const d = safeDate(+m[1], +m[2], +m[3]);
    if (d) out.push({ start: m.index, end: m.index + m[0].length, date: iso(d) });
  }

  SLASH_RE.lastIndex = 0;
  while ((m = SLASH_RE.exec(text)) !== null) {
    const a = +m[1];
    const b = +m[2];
    let y = +m[3];
    if (y < 100) y += 2000;
    // Day/month when the first field cannot be a month (European style).
    const [month, day] = a > 12 && b <= 12 ? [b, a] : [a, b];
    const d = safeDate(y, month, day);
    if (d) out.push({ start: m.index, end: m.index + m[0].length, date: iso(d) });
  }

  MDY_RE.lastIndex = 0;
  while ((m = MDY_RE.exec(text)) !== null) {
    const month = MONTHS[m[1].toLowerCase()];
    if (!month) continue;
    const day = +m[2];
    const d = m[3] ? safeDate(+m[3], month, day) : resolveYearless(month, day, ref);
    if (d) out.push({ start: m.index, end: m.index + m[0].length, date: iso(d) });
  }

  DMY_RE.lastIndex = 0;
  while ((m = DMY_RE.exec(text)) !== null) {
    const month = MONTHS[m[2].toLowerCase()];
    if (!month) continue;
    const day = +m[1];
    const d = m[3] ? safeDate(+m[3], month, day) : resolveYearless(month, day, ref);
    if (d) out.push({ start: m.index, end: m.index + m[0].length, date: iso(d) });
  }

  AGO_RE.lastIndex = 0;
  while ((m = AGO_RE.exec(text)) !== null) {
    const n = +m[1];
    const unit = m[2].toLowerCase();
    const delta = n * (unit.startsWith('day') ? 1 : unit.startsWith('week') ? 7 : 30);
    out.push({ start: m.index, end: m.index + m[0].length, date: iso(addDays(ref, -delta)) });
  }

  LAST_WEEKDAY_RE.lastIndex = 0;
  while ((m = LAST_WEEKDAY_RE.exec(text)) !== null) {
    const target = WEEKDAYS[m[1].toLowerCase()];
    // JS getUTCDay() is 0=Sunday; WEEKDAYS is Monday=0, so shift to match Python.
    const refDay = (ref.getUTCDay() + 6) % 7;
    const delta = (refDay - target + 7) % 7 || 7;
    out.push({ start: m.index, end: m.index + m[0].length, date: iso(addDays(ref, -delta)) });
  }

  const low = text.toLowerCase();
  for (const [word, delta] of [['yesterday', 1], ['last week', 7], ['last month', 30]] as Array<[string, number]>) {
    const re = new RegExp(`\\b${word}\\b`, 'g');
    let w: RegExpExecArray | null;
    while ((w = re.exec(low)) !== null) {
      out.push({ start: w.index, end: w.index + w[0].length, date: iso(addDays(ref, -delta)) });
    }
  }

  void refTime;
  out.sort((a, b) => (a.start - b.start) || (b.end - a.end));
  return out;
}

export function parseFirstDate(text: string, reference: string | Date): string | null {
  const found = findDates(text, reference);
  return found.length ? found[0].date : null;
}

/** Blank out date spans so their digits are not mistaken for doses or vitals. */
export function stripDates(text: string, reference: string | Date): string {
  const spans = findDates(text, reference);
  if (!spans.length) return text;
  const chars = text.split('');
  for (const s of spans) {
    for (let i = s.start; i < s.end; i++) chars[i] = ' ';
  }
  return chars.join('');
}
