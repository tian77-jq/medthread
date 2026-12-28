/**
 * Sentence-level extraction from English clinical notes.
 *
 * Mirrors app/services/en/extract.py. Every event keeps the verbatim source
 * sentence so any downstream claim can be traced back to the text.
 */
import { findDates, stripDates } from './dates.ts';
import type { ClinicalEvent, DateSource, EventKind } from './types.ts';

const ABBREV_END = /\b(?:dr|mr|mrs|ms|prof|vs|approx|no|e\.g|i\.e|etc)\.$/i;
const SPLIT_RE = /(?<=[.!?])\s+(?=[A-Z0-9])/;

const KNOWN_DRUGS = new Set<string>([
  'metformin', 'lisinopril', 'enalapril', 'ramipril', 'losartan', 'valsartan',
  'amlodipine', 'nifedipine', 'hydrochlorothiazide', 'furosemide', 'spironolactone',
  'atorvastatin', 'rosuvastatin', 'simvastatin', 'aspirin', 'clopidogrel', 'warfarin',
  'apixaban', 'rivaroxaban', 'metoprolol', 'bisoprolol', 'carvedilol', 'digoxin',
  'levothyroxine', 'omeprazole', 'pantoprazole', 'esomeprazole', 'ranitidine',
  'sertraline', 'fluoxetine', 'citalopram', 'escitalopram', 'amitriptyline',
  'gabapentin', 'pregabalin', 'tramadol', 'morphine', 'paracetamol', 'acetaminophen',
  'ibuprofen', 'naproxen', 'celecoxib', 'prednisolone', 'prednisone', 'dexamethasone',
  'amoxicillin', 'ampicillin', 'penicillin', 'piperacillin', 'cephalexin', 'ceftriaxone',
  'azithromycin', 'clarithromycin', 'doxycycline', 'ciprofloxacin', 'levofloxacin',
  'trimethoprim', 'sulfamethoxazole', 'metronidazole', 'nitrofurantoin', 'fluconazole',
  'insulin', 'glipizide', 'gliclazide', 'sitagliptin', 'empagliflozin', 'liraglutide',
  'salbutamol', 'albuterol', 'budesonide', 'formoterol', 'tiotropium', 'montelukast',
  'cetirizine', 'loratadine', 'fexofenadine', 'alendronate', 'calcium', 'vitamin d',
  'ferrous sulfate', 'iron', 'folic acid', 'allopurinol', 'colchicine', 'tamsulosin',
  'finasteride', 'oxybutynin', 'solifenacin', 'donepezil', 'memantine', 'levodopa',
  'carbidopa', 'quetiapine', 'risperidone', 'olanzapine', 'haloperidol', 'lithium',
  'clonazepam', 'lorazepam', 'diazepam', 'zopiclone', 'melatonin',
]);

const DOSE_RE = /\b([A-Za-z][A-Za-z0-9-]{2,})\s*(\d+(?:\.\d+)?)\s*(mg|mcg|µg|ug|g|ml|units?|iu)\b/gi;
const DOSE_STOPWORDS = new Set([
  'take', 'took', 'dose', 'total', 'daily', 'per', 'up', 'over', 'after', 'before',
  'with', 'for', 'and', 'plus', 'tablet', 'tablets', 'capsule', 'capsules', 'of',
  'the', 'at', 'about', 'around', 'than', 'level', 'score',
]);
const FREQ_RE =
  /\b(once|twice|three\s+times|four\s+times)\s+(?:a|per)\s+day\b|\b(?:qd|od|bid|tid|qid|qhs|prn|q\d+h)\b|\bevery\s+(\d+)\s*(?:hours?|h)\b|\b(?:daily|nightly|weekly|every\s+morning|every\s+evening|at\s+bedtime)\b/i;
const BP_RE = /\b(\d{2,3})\s*\/\s*(\d{2,3})\b/;
const HR_RE = /\b(?:hr|heart\s+rate|pulse)\D{0,12}(\d{2,3})\b/i;
const TEMP_RE = /\b(?:temp(?:erature)?\s*[:=]?\s*)?(\d{2}(?:\.\d)?)\s*(?:°\s*c|degrees?\s+c)\b/i;
const SPO2_RE = /\b(?:spo2|sao2|o2\s+sat(?:uration)?|oxygen\s+saturation)\D{0,12}(\d{2,3})\b/i;
const GLU_RE = /\b(?:glucose|blood\s+sugar|hba1c|a1c)\D{0,12}(\d{1,3}(?:\.\d)?)\s*(?:mg\/dl|mmol\/l|%)?/i;

const STOP_RE = /\b(?:stop(?:ped)?|discontinu(?:e|ed)|ceased|withdrawn?|held|no\s+longer\s+take)\b/i;
const CHANGE_RE =
  /\b(?:increas(?:e|ed)|decreas(?:e|ed)|reduc(?:e|ed)|titrat(?:e|ed)|dose\s+(?:was\s+)?(?:changed|adjusted)|switch(?:ed)?)\b/i;
const START_RE =
  /\b(?:start(?:ed)?|initiat(?:e|ed)|began|begin|added|commenc(?:e|ed)|prescrib(?:e|ed)|new\s+medication|put\s+on)\b/i;
const ALLERGY_RE = /\b(?:allergic\s+to|allergy\s+to|intoleran(?:t|ce)\s+to)\s+([^.;\n]+)/gi;
const DIAG_RE = /\b(?:diagnos(?:ed|is)\s+(?:with|of)?|impression|assessment|found\s+to\s+have)\b/i;
const FOLLOWUP_RE = /\b(?:follow[\s-]?up|review\s+in|return\s+in|seen\s+in|appointment\s+in|recheck\s+in)\b/i;
const PROCEDURE_RE = /\b(?:surgery|biopsy|endoscop\w*|colonoscop\w*|x-?ray|ct\s+scan|mri|ultrasound|ecg|ekg)\b/i;
const INTERVAL_RE = /\b(?:in|after)\s+(\d+)\s*(day|days|week|weeks|month|months)\b/i;

const SYMPTOMS = [
  'nausea', 'vomiting', 'chest pain', 'shortness of breath', 'dyspnea', 'dizziness',
  'headache', 'fatigue', 'rash', 'swelling', 'edema', 'bleeding', 'confusion', 'fever',
  'palpitations', 'blurred vision', 'weakness', 'abdominal pain', 'diarrhea',
  'constipation', 'insomnia', 'cough', 'sore throat', 'numbness', 'tingling',
  'weight loss', 'weight gain', 'loss of appetite', 'chills', 'sweating', 'tremor',
];
const SYMPTOM_RE = new RegExp('\\b(?:' + SYMPTOMS.map((s) => s.replace(/ /g, '\\s+')).join('|') + ')\\b', 'gi');

/** Split into sentences while keeping abbreviations such as "Dr." intact. */
export function splitSentences(text: string): string[] {
  const out: string[] = [];
  for (const rawLine of (text || '').split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    const parts = line.split(SPLIT_RE);
    let buf = '';
    for (const part of parts) {
      buf = buf ? `${buf} ${part}`.trim() : part;
      if (ABBREV_END.test(buf)) continue;
      out.push(buf);
      buf = '';
    }
    if (buf) out.push(buf);
  }
  return out;
}

function extractMeds(sentence: string, cleaned: string): { meds: string[]; doses: string[] } {
  const meds: string[] = [];
  const doses: string[] = [];
  const re = new RegExp(DOSE_RE.source, DOSE_RE.flags);
  let m: RegExpExecArray | null;
  while ((m = re.exec(cleaned)) !== null) {
    const name = m[1].toLowerCase();
    if (DOSE_STOPWORDS.has(name)) continue;
    if (!meds.includes(name)) meds.push(name);
    doses.push(`${m[2]} ${m[3].toLowerCase()}`);
  }
  const low = sentence.toLowerCase();
  for (const drug of KNOWN_DRUGS) {
    const re2 = new RegExp(`\\b${drug.replace(/ /g, '\\s+')}\\b`, 'i');
    if (re2.test(low) && !meds.includes(drug)) meds.push(drug);
  }
  return { meds, doses };
}

function extractVitals(cleaned: string): Record<string, number> {
  const vitals: Record<string, number> = {};
  let m = cleaned.match(BP_RE);
  if (m) {
    vitals.bp_systolic = +m[1];
    vitals.bp_diastolic = +m[2];
  }
  m = cleaned.match(HR_RE);
  if (m) vitals.heart_rate = +m[1];
  m = cleaned.match(TEMP_RE);
  if (m) vitals.temperature_c = +m[1];
  m = cleaned.match(SPO2_RE);
  if (m) vitals.spo2 = +m[1];
  m = cleaned.match(GLU_RE);
  if (m) vitals.glucose = +m[1];
  return vitals;
}

function addDaysIso(isoDate: string, days: number): string {
  const [y, mo, d] = isoDate.split('-').map(Number);
  const dt = new Date(Date.UTC(y, mo - 1, d + days));
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${dt.getUTCFullYear()}-${pad(dt.getUTCMonth() + 1)}-${pad(dt.getUTCDate())}`;
}

function followupDue(sentence: string, eventDate: string | null): string | null {
  if (!FOLLOWUP_RE.test(sentence)) return null;
  const m = sentence.match(INTERVAL_RE);
  if (!m || !eventDate) return null;
  const n = +m[1];
  const unit = m[2].toLowerCase();
  const delta = n * (unit.startsWith('day') ? 1 : unit.startsWith('week') ? 7 : 30);
  return addDaysIso(eventDate, delta);
}

function classify(sentence: string, cleaned: string, meds: string[], vitals: Record<string, number>): EventKind {
  ALLERGY_RE.lastIndex = 0;
  if (ALLERGY_RE.test(sentence)) return 'allergy';
  if (STOP_RE.test(cleaned) && meds.length) return 'medication_stop';
  if (CHANGE_RE.test(cleaned) && meds.length) return 'medication_change';
  if (START_RE.test(cleaned) && meds.length) return 'medication_start';
  if (Object.keys(vitals).length) return 'vitals';
  if (DIAG_RE.test(sentence)) return 'diagnosis';
  if (FOLLOWUP_RE.test(sentence)) return 'followup';
  if (PROCEDURE_RE.test(sentence)) return 'procedure';
  if (new RegExp(SYMPTOM_RE.source, 'i').test(sentence)) return 'symptom';
  return 'note';
}

function summarize(
  kind: EventKind, meds: string[], doses: string[], vitals: Record<string, number>,
  symptoms: string[], sentence: string, due: string | null, allergens: string[],
): string {
  if (kind === 'allergy' && allergens.length) return 'Allergy: ' + allergens.join(', ');
  if (kind === 'medication_stop') return 'Stopped ' + meds.join(', ');
  if (kind === 'medication_start') return `Started ${meds.join(', ')}${doses.length ? ' ' + doses[0] : ''}`;
  if (kind === 'medication_change') return `Changed ${meds.join(', ')}${doses.length ? ' ' + doses[0] : ''}`;
  if (kind === 'vitals') {
    const bits: string[] = [];
    if (vitals.bp_systolic !== undefined) bits.push(`BP ${vitals.bp_systolic}/${vitals.bp_diastolic}`);
    if (vitals.heart_rate !== undefined) bits.push(`HR ${vitals.heart_rate}`);
    if (vitals.temperature_c !== undefined) bits.push(`Temp ${vitals.temperature_c} C`);
    if (vitals.spo2 !== undefined) bits.push(`SpO2 ${vitals.spo2}%`);
    if (vitals.glucose !== undefined) bits.push(`Glucose ${vitals.glucose}`);
    if (symptoms.length) bits.push(symptoms.join(', '));
    return bits.join('; ') || sentence.slice(0, 100);
  }
  if (kind === 'followup') return due ? `Follow-up due ${due}` : 'Follow-up mentioned (no date)';
  if (kind === 'symptom') return 'Symptom: ' + symptoms.join(', ');
  return sentence.slice(0, 110);
}

export interface ExtractOptions {
  docId?: string;
  docTitle?: string;
  docDate?: string | null;
  referenceDate: string;
}

export function extractEvents(text: string, opts: ExtractOptions): ClinicalEvent[] {
  const docId = opts.docId || 'doc-1';
  const docTitle = opts.docTitle || 'Clinical note';
  const docDate = opts.docDate || null;
  const events: ClinicalEvent[] = [];
  let carried: string | null = null;

  for (const sentence of splitSentences(text)) {
    const found = findDates(sentence, opts.referenceDate);
    const cleaned = stripDates(sentence, opts.referenceDate);
    let eventDate: string | null;
    let source: DateSource;
    if (found.length) {
      eventDate = found[0].date;
      source = 'explicit';
      carried = eventDate;
    } else if (carried) {
      eventDate = carried;
      source = 'inherited';
    } else if (docDate) {
      eventDate = docDate;
      source = 'document';
    } else {
      eventDate = null;
      source = 'unknown';
    }

    const { meds, doses } = extractMeds(sentence, cleaned);
    const vitals = extractVitals(cleaned);
    const allergens: string[] = [];
    ALLERGY_RE.lastIndex = 0;
    let am: RegExpExecArray | null;
    while ((am = ALLERGY_RE.exec(sentence)) !== null) {
      const a = am[1].replace(/^[ ,]+|[ ,]+$/g, '');
      if (a) allergens.push(a);
    }
    const symptoms = Array.from(sentence.matchAll(new RegExp(SYMPTOM_RE.source, 'gi'))).map((x) => x[0].toLowerCase());
    const kind = classify(sentence, cleaned, meds, vitals);
    const freqMatch = cleaned.match(FREQ_RE);
    const frequency = freqMatch ? freqMatch[0].toLowerCase() : null;
    const due = followupDue(sentence, eventDate);

    if (kind === 'note' && !(meds.length || Object.keys(vitals).length || symptoms.length || allergens.length || due)) {
      continue;
    }

    events.push({
      doc_id: docId,
      doc_title: docTitle,
      doc_date: docDate,
      event_date: eventDate,
      date_source: source,
      kind,
      summary: summarize(kind, meds, doses, vitals, symptoms, sentence, due, allergens),
      evidence: sentence,
      medications: meds,
      stopped: kind === 'medication_stop' ? [...meds] : [],
      started: kind === 'medication_start' ? [...meds] : [],
      changed: kind === 'medication_change' ? [...meds] : [],
      allergens,
      doses,
      frequency,
      vitals,
      symptoms,
      followup_due: due,
    });
  }
  return events;
}
