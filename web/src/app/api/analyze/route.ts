import { NextResponse } from 'next/server';
import { handleAnalyze } from '../../../lib/handle.ts';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

export async function POST(req: Request) {
  let raw: unknown;
  try {
    raw = await req.json();
  } catch {
    return NextResponse.json({ error: 'INVALID_JSON' }, { status: 400 });
  }
  const result = await handleAnalyze(raw);
  return NextResponse.json(result.body, { status: result.status });
}
