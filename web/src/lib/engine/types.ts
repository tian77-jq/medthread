export type DateSource = 'explicit' | 'inherited' | 'document' | 'unknown';

export type EventKind =
  | 'allergy'
  | 'medication_stop'
  | 'medication_change'
  | 'medication_start'
  | 'vitals'
  | 'diagnosis'
  | 'followup'
  | 'procedure'
  | 'symptom'
  | 'note';

export type Severity = 'emergency' | 'high' | 'medium' | 'low';

export interface ClinicalEvent {
  doc_id: string;
  doc_title: string;
  doc_date: string | null;
  event_date: string | null;
  date_source: DateSource;
  kind: EventKind;
  summary: string;
  evidence: string;
  medications: string[];
  stopped: string[];
  started: string[];
  changed: string[];
  allergens: string[];
  doses: string[];
  frequency: string | null;
  vitals: Record<string, number>;
  symptoms: string[];
  followup_due: string | null;
}

export interface Evidence {
  doc_id: string;
  doc_title: string;
  event_date: string | null;
  text: string;
}

export interface Conflict {
  id: string;
  type: string;
  severity: Severity;
  title: string;
  detail: string;
  medications: string[];
  evidence: Evidence[];
  action: string;
}

export interface CrisisInfo {
  hit: boolean;
  kind: string | null;
  matched: string | null;
  message: string | null;
}

export interface AnalyzeInput {
  documents: Array<{ id?: string; title?: string; date?: string; text: string }>;
  current_medications?: string[];
  allergies?: string[];
  as_of?: string;
  question?: string;
}

export interface AnalyzeResult {
  as_of: string;
  short_circuited: boolean;
  crisis: CrisisInfo;
  documents: Array<{ id: string; title: string; date: string | null; events: number }>;
  events: ClinicalEvent[];
  conflicts: Conflict[];
  counts: {
    documents: number;
    events: number;
    conflicts: number;
    by_severity: Record<string, number>;
  };
  meta: { engine: string; model_in_loop: boolean };
}
