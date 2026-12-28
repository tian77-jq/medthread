/**
 * Conflict detection between a dated timeline and the current medication list.
 *
 * Mirrors app/services/en/reconcile.py (rules R1-R6). Each finding cites the
 * sentence that produced it.
 */
import type { ClinicalEvent, Conflict, Evidence, Severity } from './types.ts';

const DRUG_CLASSES: Record<string, Set<string>> = {
  'ace inhibitor': new Set(['lisinopril', 'enalapril', 'ramipril', 'perindopril', 'captopril']),
  statin: new Set(['atorvastatin', 'rosuvastatin', 'simvastatin', 'pravastatin', 'lovastatin']),
  benzodiazepine: new Set(['diazepam', 'lorazepam', 'clonazepam', 'temazepam', 'alprazolam']),
  'proton pump inhibitor': new Set(['omeprazole', 'pantoprazole', 'esomeprazole', 'lansoprazole']),
  nsaid: new Set(['ibuprofen', 'naproxen', 'diclofenac', 'celecoxib', 'indomethacin']),
  sulfonylurea: new Set(['glipizide', 'gliclazide', 'glibenclamide', 'glyburide']),
  'beta blocker': new Set(['metoprolol', 'bisoprolol', 'carvedilol', 'atenolol', 'propranolol']),
  ssri: new Set(['sertraline', 'fluoxetine', 'citalopram', 'escitalopram', 'paroxetine']),
  anticoagulant: new Set(['warfarin', 'apixaban', 'rivaroxaban', 'dabigatran', 'edoxaban']),
};

const PENICILLINS = new Set(['amoxicillin', 'ampicillin', 'penicillin', 'piperacillin', 'co-amoxiclav', 'augmentin', 'benzylpenicillin', 'phenoxymethylpenicillin', 'flucloxacillin']);
const CEPHALOSPORINS = new Set(['cephalexin', 'ceftriaxone', 'cefuroxime', 'cefazolin', 'cefixime']);
const SULFAS = new Set(['sulfamethoxazole', 'co-trimoxazole', 'sulfasalazine', 'sulfadiazine']);
const NSAIDS = new Set(['ibuprofen', 'naproxen', 'diclofenac', 'aspirin', 'celecoxib', 'indomethacin']);

const SEVERITY_ORDER: Record<string, number> = { emergency: 0, high: 1, medium: 2, low: 3 };

/** 'Metformin 500 mg' -> 'metformin' */
export function normalizeMed(name: string): string {
  const token = (name || '').trim().toLowerCase().split(/[\s,]+/);
  return token[0] || '';
}

function classOf(drug: string): string | null {
  for (const [cls, members] of Object.entries(DRUG_CLASSES)) {
    if (members.has(drug)) return cls;
  }
  return null;
}

function allergyGroups(term: string): [Set<string>, Set<string>] {
  const t = term.trim().toLowerCase();
  if (PENICILLINS.has(t) || t === 'penicillin' || t === 'penicillins' || t === 'beta-lactam') {
    return [PENICILLINS, CEPHALOSPORINS];
  }
  if (CEPHALOSPORINS.has(t) || t.startsWith('cephalosporin')) return [CEPHALOSPORINS, PENICILLINS];
  if (SULFAS.has(t) || ['sulfa', 'sulfa drugs', 'sulfonamide', 'sulfonamides'].includes(t)) return [SULFAS, new Set()];
  if (NSAIDS.has(t) || t === 'nsaid' || t === 'nsaids') return [NSAIDS, new Set()];
  return [new Set([t]), new Set()];
}

function evidenceOf(e: ClinicalEvent): Evidence {
  return { doc_id: e.doc_id, doc_title: e.doc_title, event_date: e.event_date, text: e.evidence };
}

/** Replay start/stop events in date order. */
function medStates(events: ClinicalEvent[]): { active: Set<string>; stopped: Set<string>; last: Map<string, ClinicalEvent> } {
  const ordered = [...events].sort((a, b) => (a.event_date || '9999-12-31').localeCompare(b.event_date || '9999-12-31'));
  const active = new Set<string>();
  const stopped = new Set<string>();
  const last = new Map<string, ClinicalEvent>();
  for (const ev of ordered) {
    for (const drug of ev.started) {
      active.add(drug);
      stopped.delete(drug);
      last.set(drug, ev);
    }
    for (const drug of ev.stopped) {
      stopped.add(drug);
      active.delete(drug);
      last.set(drug, ev);
    }
    for (const drug of ev.changed) {
      active.add(drug);
      last.set(drug, ev);
    }
  }
  return { active, stopped, last };
}

function latestVitals(events: ClinicalEvent[]): { vitals: Record<string, number>; event: ClinicalEvent | null } {
  const dated = events.filter((e) => Object.keys(e.vitals).length && e.event_date);
  if (!dated.length) return { vitals: {}, event: null };
  const latest = dated.reduce((best, e) => ((e.event_date || '') > (best.event_date || '') ? e : best));
  return { vitals: latest.vitals, event: latest };
}

function allergyEvidence(events: ClinicalEvent[], term: string): Evidence[] {
  let hits = events.filter((e) => e.allergens.some((a) => a.toLowerCase().includes(term)));
  if (!hits.length) hits = events.filter((e) => e.kind === 'allergy').slice(0, 1);
  return hits.slice(0, 3).map(evidenceOf);
}

function listEvidence(events: ClinicalEvent[], drugs: string[]): Evidence[] {
  const hits = events.filter((e) => e.medications.some((d) => drugs.includes(d)));
  return hits.slice(0, 3).map(evidenceOf);
}

export function reconcile(
  events: ClinicalEvent[],
  currentMedications: string[] = [],
  allergies: string[] = [],
): Conflict[] {
  const current = currentMedications.map(normalizeMed).filter(Boolean);
  const currentSet = new Set(current);
  const allergyTerms: string[] = allergies.map((a) => a.trim().toLowerCase()).filter(Boolean);
  for (const ev of events) {
    for (const raw of ev.allergens) {
      for (const part of raw.split(/,|\band\b|\/|;/)) {
        const term = part.replace(/\([^)]*\)/g, '').trim().toLowerCase();
        if (term && !allergyTerms.includes(term)) allergyTerms.push(term);
      }
    }
  }

  const { active, stopped, last } = medStates(events);
  const findings: Conflict[] = [];

  const add = (
    id: string, type: string, severity: Severity, title: string,
    detail: string, medications: string[], evidence: Evidence[], action: string,
  ) => {
    findings.push({ id, type, severity, title, detail, medications, evidence, action });
  };

  // R1: drug stopped in the timeline but still on the current list.
  for (const drug of Array.from(stopped).sort()) {
    if (currentSet.has(drug)) {
      const ev = last.get(drug)!;
      add(
        `R1-${drug}`, 'stopped_but_listed', 'high',
        `${drug} was stopped but is still on the medication list`,
        `The timeline shows ${drug} being stopped on ${ev.event_date || 'an unknown date'}, yet the current list still includes it. Taking a discontinued medicine is a common source of avoidable harm after discharge.`,
        [drug], [evidenceOf(ev)],
        'Confirm with the prescriber whether this medicine should be removed from the list.',
      );
    }
  }

  // R2: drug started in the timeline but missing from the current list.
  for (const drug of Array.from(active).sort()) {
    if (!currentSet.has(drug)) {
      const ev = last.get(drug)!;
      add(
        `R2-${drug}`, 'started_not_listed', 'medium',
        `${drug} was started but is not on the medication list`,
        `${drug} appears as a new medicine on ${ev.event_date || 'an unknown date'} but is absent from the current list. Missing a new medicine can lead to a missed dose.`,
        [drug], [evidenceOf(ev)],
        'Add the medicine to the list and confirm the dose with the prescriber.',
      );
    }
  }

  // R3: allergy conflict against the current list and timeline-active drugs.
  const candidates = new Set<string>([...currentSet, ...active]);
  for (const term of allergyTerms) {
    const [sameGroup, crossGroup] = allergyGroups(term);
    const direct = Array.from(candidates).filter((d) => sameGroup.has(d) || d.includes(term)).sort();
    const related = Array.from(candidates).filter((d) => crossGroup.has(d) && !direct.includes(d)).sort();
    if (direct.length) {
      add(
        `R3-${term}-direct`, 'allergy_conflict', 'high',
        `Documented allergy to ${term} with ${direct.join(', ')} on the list`,
        `The record documents an allergy to ${term}, and the medication list contains ${direct.join(', ')}.`,
        direct, allergyEvidence(events, term),
        'Do not give the medicine. Confirm the allergy and choose an alternative with the prescriber.',
      );
    } else if (related.length) {
      add(
        `R3-${term}-cross`, 'allergy_cross_reactivity', 'medium',
        `Possible cross-reactivity: ${term} allergy and ${related.join(', ')}`,
        `Documented ${term} allergy with ${related.join(', ')} on the list. Cross-reactivity is possible and needs a clinician's judgement, not an automatic stop.`,
        related, allergyEvidence(events, term),
        'Ask the prescriber or pharmacist to confirm whether cross-reactivity applies.',
      );
    }
  }

  // R4: two drugs from the same class on the list.
  const byClass = new Map<string, string[]>();
  for (const drug of Array.from(currentSet).sort()) {
    const cls = classOf(drug);
    if (cls) byClass.set(cls, [...(byClass.get(cls) || []), drug]);
  }
  for (const [cls, drugs] of byClass) {
    if (drugs.length > 1) {
      add(
        `R4-${cls.replace(/ /g, '-')}`, 'duplicate_class', 'medium',
        `Two ${cls} medicines on the list: ${drugs.join(', ')}`,
        `Both ${drugs.join(', ')} belong to the ${cls} class. Duplicate therapy raises the risk of side effects.`,
        drugs, listEvidence(events, drugs),
        'Ask the prescriber whether both are intended or one is a leftover.',
      );
    }
  }

  // R5: latest blood pressure above threshold.
  const { vitals, event: latest } = latestVitals(events);
  const sys = vitals.bp_systolic;
  const dia = vitals.bp_diastolic;
  if (sys !== undefined && dia !== undefined && latest) {
    if (sys >= 180 || dia >= 120) {
      add(
        'R5-bp-emergency', 'vital_alert', 'emergency',
        `Latest blood pressure ${sys}/${dia} is in the emergency range`,
        'A reading of 180/120 or higher needs same-day medical assessment, especially with chest pain, breathlessness, confusion or weakness.',
        [], [evidenceOf(latest)],
        'Seek urgent medical care now if symptoms are present.',
      );
    } else if (sys >= 160 || dia >= 100) {
      add(
        'R5-bp-urgent', 'vital_alert', 'high',
        `Latest blood pressure ${sys}/${dia} is well above target`,
        'A reading this high should be reviewed by a clinician within days rather than waiting for the next routine appointment.',
        [], [evidenceOf(latest)],
        'Arrange a clinical review within 1-3 days.',
      );
    } else if (sys >= 140 || dia >= 90) {
      add(
        'R5-bp-elevated', 'vital_alert', 'medium',
        `Latest blood pressure ${sys}/${dia} is above target`,
        'The most recent reading on record is above the usual 140/90 threshold.',
        [], [evidenceOf(latest)],
        'Recheck at home and raise it at the next appointment.',
      );
    }
  }

  // R6: follow-up mentioned without a date.
  for (const ev of events) {
    if (ev.kind === 'followup' && !ev.followup_due) {
      add(
        `R6-${ev.doc_id}-${ev.event_date || 'na'}`, 'followup_without_date', 'low',
        'A follow-up is mentioned but has no date',
        'The note asks for a review but gives no interval, so it cannot be scheduled.',
        [], [evidenceOf(ev)],
        'Ask the clinic for a specific follow-up date.',
      );
    }
  }

  findings.sort((a, b) => {
    const d = (SEVERITY_ORDER[a.severity] ?? 9) - (SEVERITY_ORDER[b.severity] ?? 9);
    return d !== 0 ? d : a.id.localeCompare(b.id);
  });
  return findings;
}
