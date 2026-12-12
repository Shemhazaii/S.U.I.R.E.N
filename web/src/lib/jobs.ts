export type BatchStatus = {
  jobId: string;
  originalFilename?: string;
  sourceLang: string;
  targetLang: string;
  translator: string;
  status: string;
  createdAt: string;
  updatedAt: string;
  totalImages: number;
  completedImages: number;
  failedImages: number;
  currentImageIndex: number;
  currentImagePath?: string | null;
  currentStage?: string | null;
  progressDetail?: string | null;
  errorMessage?: string | null;
};

export type JobRecord = {
  jobId: string;
  kind: 'batch' | 'single';
  name: string;
  sourceLang: string;
  targetLang: string;
  translator: string;
  createdAt: number;
};

import { apiUrl, jobsListUrl, isDesktop } from './api';

export function statusUrl(job: JobRecord): string {
  return job.kind === 'batch'
    ? apiUrl(`/translations/batch/${job.jobId}`)
    : apiUrl(`/translations/${job.jobId}`);
}

// A job record shape that also carries live status fields, used by the
// desktop build where the service registry is the single source of truth.
export type LiveJob = JobRecord & Partial<BatchStatus>;

// Desktop build reads the job list straight from the service registry;
// the browser build keeps the Next.js local store.
export async function listJobs(): Promise<JobRecord[]> {
  const res = await fetch(jobsListUrl());
  if (!res.ok) return [];
  const data = await res.json();
  const raw = data.jobs || [];
  if (!isDesktop) return raw as JobRecord[];
  return (raw as Record<string, unknown>[]).map((j) => ({
    jobId: String(j.jobId),
    kind: j.kind === 'single' ? 'single' : 'batch',
    name: (j.originalFilename as string) || String(j.jobId).slice(0, 8),
    sourceLang: String(j.sourceLang ?? ''),
    targetLang: String(j.targetLang ?? ''),
    translator: String(j.translator ?? ''),
    createdAt: Date.parse(String(j.createdAt ?? '')) || 0,
  }));
}

export async function fetchStatus(job: JobRecord): Promise<BatchStatus | null> {
  const res = await fetch(statusUrl(job));
  return res.ok ? res.json() : null;
}

export const LANGS = [
  { code: 'ja', label: 'Jepang' },
  { code: 'zh', label: 'Mandarin' },
  { code: 'en', label: 'Inggris' },
  { code: 'ko', label: 'Korea' },
];

export const TARGETS = [
  { code: 'id', label: 'Indonesia' },
  { code: 'en', label: 'Inggris' },
  { code: 'ja', label: 'Jepang' },
];

export const TRANSLATORS = [
  { code: 'custom_openai', label: 'Hy-MT3 (lokal, terbaik)' },
  { code: 'local_llama', label: 'Hy-MT3 (in-engine)' },
  { code: 'offline', label: 'Offline (model lama)' },
  { code: 'byok', label: 'Cloud (BYOK)' },
];

export function isDone(s: string) {
  return s === 'COMPLETED' || s === 'FAILED';
}

export function fmtAge(ts: number, locale = 'id-ID'): string {
  const d = new Date(ts);
  return d.toLocaleString(locale, { dateStyle: 'medium', timeStyle: 'short' });
}
