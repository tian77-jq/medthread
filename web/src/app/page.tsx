'use client';

import { useEffect, useRef, useState } from 'react';
import type { AnalyzeResult, Conflict, ClinicalEvent } from '../lib/engine/types.ts';
import { buildAnalyzePayload, buildTextReport } from '../lib/report.ts';
import type { DocDraft } from '../lib/report.ts';

interface Narration {
  text: string;
  model: string;
  region: string;
}

interface AnalyzeResponse extends AnalyzeResult {
  narration?: Narration | null;
}

interface FormState {
  docs: DocDraft[];
  meds: string;
  allergies: string;
  asof: string;
}

const MAX_DOCS = 6;

const DEMO: FormState = {
  docs: [
    {
      id: 'doc-1',
      title: 'Discharge summary',
      text:
        'Discharge summary 12/03/2026: Started metformin 500 mg twice daily.\n' +
        '12/18/2026: Metformin stopped due to nausea. Blood pressure 186/122 on 12/18/2026.\n' +
        'Follow up as needed.',
    },
    {
      id: 'doc-2',
      title: 'Clinic letter',
      text:
        'Clinic letter 12/10/2026: Amlodipine 5 mg daily started for blood pressure.\n' +
        'Allergic to penicillin.',
    },
  ],
  meds: 'metformin 500 mg, lisinopril 10 mg, amoxicillin 500 mg',
  allergies: 'penicillin',
  asof: '2026-12-20',
};

function emptyDocs(): DocDraft[] {
  return [
    { id: 'doc-1', title: '', text: '' },
    { id: 'doc-2', title: '', text: '' },
  ];
}

function fmtDate(iso: string | null): string {
  if (!iso) return 'Undated';
  const p = iso.split('-');
  if (p.length !== 3) return iso;
  const d = new Date(Number(p[0]), Number(p[1]) - 1, Number(p[2]));
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
}

function sourceLabel(s: string): string {
  if (s === 'explicit') return 'from the sentence';
  if (s === 'inherited') return 'inherited from previous line';
  if (s === 'document') return 'document date';
  return 'no date';
}

function ConflictCard({ c }: { c: Conflict }) {
  return (
    <article className={`conflict ${c.severity}`}>
      <span className="badge">{c.severity}</span>
      <h3>{c.title}</h3>
      <p>{c.detail}</p>
      <p className="action">{c.action}</p>
      {c.evidence.map((ev, i) => (
        <blockquote key={i}>
          {ev.text}
          <cite>
            {ev.doc_title}
            {ev.event_date ? ` · ${fmtDate(ev.event_date)}` : ''}
          </cite>
        </blockquote>
      ))}
    </article>
  );
}

function TimelineItem({ e }: { e: ClinicalEvent }) {
  return (
    <li>
      <time>{fmtDate(e.event_date)}</time>
      <span className="src">{sourceLabel(e.date_source)}</span>
      <div className="sum">{e.summary}</div>
      <div className="ev">{e.evidence}</div>
    </li>
  );
}

export default function Home() {
  const [docs, setDocs] = useState<DocDraft[]>(emptyDocs);
  const [meds, setMeds] = useState('');
  const [allergies, setAllergies] = useState('');
  const [asof, setAsof] = useState('');
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const nextDoc = useRef(3);

  function updateDoc(id: string, patch: Partial<Pick<DocDraft, 'title' | 'text'>>) {
    setDocs((prev) => prev.map((d) => (d.id === id ? { ...d, ...patch } : d)));
  }

  function addDoc() {
    if (docs.length >= MAX_DOCS) return;
    const id = `doc-${nextDoc.current++}`;
    setDocs((prev) => [...prev, { id, title: '', text: '' }]);
  }

  function removeDoc(id: string) {
    setDocs((prev) => (prev.length > 1 ? prev.filter((d) => d.id !== id) : prev));
  }

  async function run(payload?: FormState) {
    const p = payload ?? { docs, meds, allergies, asof };
    setLoading(true);
    setError(null);
    setCopied(false);
    try {
      const body = buildAnalyzePayload(p.docs, p.meds, p.allergies, p.asof);
      const res = await fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setResult((await res.json()) as AnalyzeResponse);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Request failed');
    } finally {
      setLoading(false);
    }
  }

  function loadDemo() {
    const demo: FormState = {
      docs: DEMO.docs.map((d) => ({ ...d })),
      meds: DEMO.meds,
      allergies: DEMO.allergies,
      asof: DEMO.asof,
    };
    setDocs(demo.docs);
    setMeds(demo.meds);
    setAllergies(demo.allergies);
    setAsof(demo.asof);
    void run(demo);
  }

  async function copySummary() {
    if (!result) return;
    const text = buildTextReport(result, new Date().toISOString().slice(0, 10));
    let ok = false;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        ok = true;
      }
    } catch {
      ok = false;
    }
    if (!ok) {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      try {
        ok = document.execCommand('copy');
      } catch {
        ok = false;
      }
      ta.remove();
    }
    setCopied(ok);
    if (ok) window.setTimeout(() => setCopied(false), 2000);
  }

  useEffect(() => {
    setAsof(new Date().toISOString().slice(0, 10));
    if (new URLSearchParams(window.location.search).get('demo') === '1') {
      loadDemo();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <>
      <header>
        <div className="brand">
          MedThread <span>medication timeline &amp; conflict checker</span>
        </div>
      </header>

      <main>
        <section className="hero">
          <h1>Your discharge papers say one thing. Your pill list says another.</h1>
          <p>
            Paste the notes. MedThread builds a timeline ordered by when things happened, then checks it
            against what you actually take. Every flag cites the sentence it came from.
          </p>
        </section>

        <div className="grid">
          <section className="panel" aria-label="Input">
            {docs.map((d, i) => (
              <div className="doc" key={d.id}>
                <div className="doc-head">
                  <input
                    className="doc-title"
                    aria-label={`Document ${i + 1} title`}
                    placeholder={`Document ${i + 1} title (optional) — e.g. Discharge summary`}
                    value={d.title}
                    maxLength={80}
                    onChange={(e) => updateDoc(d.id, { title: e.target.value })}
                  />
                  {docs.length > 1 && (
                    <button
                      type="button"
                      className="ghost small"
                      aria-label={`Remove document ${i + 1}`}
                      onClick={() => removeDoc(d.id)}
                      disabled={loading}
                    >
                      Remove
                    </button>
                  )}
                </div>
                <textarea
                  aria-label={`Document ${i + 1} text`}
                  value={d.text}
                  onChange={(e) => updateDoc(d.id, { text: e.target.value })}
                  placeholder={
                    i === 0
                      ? '12/03/2026: Started metformin 500 mg twice daily...'
                      : 'Clinic letter, pharmacy printout, or discharge note...'
                  }
                />
              </div>
            ))}
            <button
              type="button"
              className="ghost small add-doc"
              onClick={addDoc}
              disabled={loading || docs.length >= MAX_DOCS}
            >
              + Add another document
            </button>

            <div className="row">
              <label>
                Current medication list
                <input value={meds} onChange={(e) => setMeds(e.target.value)} placeholder="metformin 500 mg, lisinopril 10 mg" />
              </label>
              <label>
                Known allergies
                <input value={allergies} onChange={(e) => setAllergies(e.target.value)} placeholder="penicillin" />
              </label>
            </div>
            <label>
              Reference date
              <input type="date" value={asof} onChange={(e) => setAsof(e.target.value)} />
            </label>
            <div className="actions">
              <button type="button" onClick={() => void run()} disabled={loading}>
                {loading ? 'Checking…' : 'Check my medications'}
              </button>
              <button type="button" className="ghost" onClick={loadDemo} disabled={loading}>
                Load example
              </button>
            </div>
            <p className="hint">
              Everything is checked by deterministic rules. No language model touches your dates or your doses.
            </p>
          </section>

          <section className="panel" aria-label="Result" aria-live="polite">
            {!result && !error && (
              <p className="placeholder">Paste a note or load the example to see the timeline and conflicts.</p>
            )}
            {error && <p className="empty">Could not run the check: {error}</p>}

            {result && result.crisis.hit && (
              <div className="crisis">
                <h2>Safety check</h2>
                <p>{result.crisis.message}</p>
              </div>
            )}

            {result && !result.crisis.hit && (
              <>
                <div className="print-head">
                  <strong>MedThread — medication check summary</strong>
                  <span>
                    Reference date {fmtDate(result.as_of)} · {result.counts.conflicts} conflicts ·{' '}
                    {result.counts.events} timeline events · {result.counts.documents} documents
                  </span>
                </div>

                <div className="summary no-print">
                  <div>
                    <b>{result.conflicts.length}</b>
                    <span>conflicts</span>
                  </div>
                  <div>
                    <b>{result.events.length}</b>
                    <span>timeline events</span>
                  </div>
                  <div>
                    <b>{result.documents.length}</b>
                    <span>documents</span>
                  </div>
                </div>

                <div className="result-actions no-print">
                  <button type="button" className="ghost small" onClick={() => void copySummary()}>
                    {copied ? 'Copied to clipboard' : 'Copy summary'}
                  </button>
                  <button type="button" className="ghost small" onClick={() => window.print()}>
                    Print / save as PDF
                  </button>
                  <span className="action-hint">One-page summary for the next appointment.</span>
                </div>

                {result.narration && (
                  <div className="narration">
                    <h2>Plain-language summary</h2>
                    <p>{result.narration.text}</p>
                    <small>
                      narrated by Bedrock {result.narration.model} · {result.narration.region}
                    </small>
                  </div>
                )}

                <div className="section-title">What needs checking</div>
                {result.conflicts.length === 0 ? (
                  <p className="empty">No conflicts found between the timeline and the medication list.</p>
                ) : (
                  result.conflicts.map((c) => <ConflictCard key={c.id} c={c} />)
                )}

                <div className="section-title">Timeline, ordered by when it happened</div>
                {result.events.length === 0 ? (
                  <p className="empty">No dated events were found in the text.</p>
                ) : (
                  <ul className="timeline">
                    {result.events.map((e, i) => (
                      <TimelineItem key={i} e={e} />
                    ))}
                  </ul>
                )}

                <p className="hint">
                  Rules {result.meta.engine} · model in the loop: {result.meta.model_in_loop ? 'yes' : 'no'}
                </p>
              </>
            )}
          </section>
        </div>
      </main>

      <footer>
        <strong>MedThread</strong> is a demonstration tool, not medical advice. Always confirm changes with your
        prescriber or pharmacist.
      </footer>
    </>
  );
}
