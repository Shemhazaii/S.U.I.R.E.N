import { NextRequest, NextResponse } from 'next/server';
import { promises as fs } from 'fs';
import path from 'path';

export interface JobRecord {
  jobId: string;
  kind: 'batch' | 'single';
  name: string;
  sourceLang: string;
  targetLang: string;
  translator: string;
  createdAt: number;
}

const DB_PATH = path.join(process.cwd(), '.data', 'jobs.json');

async function readJobs(): Promise<JobRecord[]> {
  try {
    const raw = await fs.readFile(DB_PATH, 'utf8');
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

async function writeJobs(jobs: JobRecord[]): Promise<void> {
  await fs.mkdir(path.dirname(DB_PATH), { recursive: true });
  await fs.writeFile(DB_PATH, JSON.stringify(jobs, null, 2));
}

export async function GET() {
  const jobs = await readJobs();
  jobs.sort((a, b) => b.createdAt - a.createdAt);
  return NextResponse.json({ jobs });
}

export async function POST(req: NextRequest) {
  const body = (await req.json().catch(() => null)) as JobRecord | null;
  if (!body?.jobId || !body.kind) {
    return NextResponse.json({ error: 'jobId dan kind wajib ada' }, { status: 400 });
  }
  const jobs = await readJobs();
  if (!jobs.some((j) => j.jobId === body.jobId)) {
    jobs.push({
      jobId: body.jobId,
      kind: body.kind,
      name: body.name || body.jobId,
      sourceLang: body.sourceLang || 'ja',
      targetLang: body.targetLang || 'id',
      translator: body.translator || 'custom_openai',
      createdAt: body.createdAt || Date.now(),
    });
    await writeJobs(jobs);
  }
  return NextResponse.json({ ok: true });
}

export async function DELETE(req: NextRequest) {
  const jobId = req.nextUrl.searchParams.get('jobId');
  if (!jobId) {
    return NextResponse.json({ error: 'jobId wajib ada' }, { status: 400 });
  }
  const jobs = await readJobs();
  await writeJobs(jobs.filter((j) => j.jobId !== jobId));
  return NextResponse.json({ ok: true });
}
