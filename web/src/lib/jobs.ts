import { retryOverrideBody } from './pipeline';
import type { TKey } from './i18n';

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
  currentStep?: number | null;
  currentTotalSteps?: number | null;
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

// Optional content tags (menu-triggered auto-tag; never runs by itself).
export type TagEntry = {
  tag: string;
  score?: number | null;
  pages?: number | null;
  kind?: string | null; // wd-tagger category: general/character/copyright
  libraryTag?: string | null;
};
export type TagsDoc = {
  source: string; // 'archive_meta' | 'wd_tagger'
  model?: string | null;
  generatedAt?: string;
  pagesSampled?: number | null;
  tags: TagEntry[];
} | null;

export async function fetchTags(job: JobRecord): Promise<TagsDoc> {
  try {
    const res = await fetch(apiUrl(`/translations/${job.jobId}/tags`));
    if (!res.ok) return null;
    const data = await res.json();
    return (data?.tags ?? null) as TagsDoc;
  } catch {
    return null;
  }
}

export type TagLaneCfg = { libraryUrl?: string; libraryKey?: string };

function laneBody(cfg?: TagLaneCfg): Record<string, string> {
  const b: Record<string, string> = {};
  if (cfg?.libraryUrl) b.libraryUrl = cfg.libraryUrl;
  if (cfg?.libraryKey) b.libraryKey = cfg.libraryKey;
  return b;
}

export async function autoTag(
  job: JobRecord,
  cfg?: TagLaneCfg
): Promise<{ ok: boolean; tags?: TagsDoc; error?: string }> {
  try {
    const res = await fetch(apiUrl(`/translations/${job.jobId}/tags`), {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(laneBody(cfg)),
    });
    const data = await res.json().catch(() => null);
    if (!res.ok) return { ok: false, error: data?.error || `HTTP ${res.status}` };
    return { ok: true, tags: (data?.tags ?? null) as TagsDoc };
  } catch (e) {
    return { ok: false, error: String(e) };
  }
}

export type CompareRow = {
  tag: string;
  state: 'exact' | 'fuzzy' | 'new';
  libraryTag?: string | null;
  libraryKind?: string | null;
};
export type VocabEntry = { name: string; kind?: string | null };

/** How tags relate to the connected library vocabulary (exact/fuzzy/new). */
export async function compareTags(
  job: JobRecord,
  tags: string[],
  cfg?: TagLaneCfg
): Promise<{ connected: boolean; vocabSize?: number; vocab: VocabEntry[]; tags: CompareRow[] }> {
  try {
    const res = await fetch(apiUrl(`/translations/${job.jobId}/tags/compare`), {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ tags, ...laneBody(cfg) }),
    });
    const data = await res.json().catch(() => null);
    if (!res.ok) return { connected: false, vocab: [], tags: [] };
    return {
      connected: !!data?.connected,
      vocabSize: data?.vocabSize,
      vocab: (data?.vocab ?? []) as VocabEntry[],
      tags: (data?.tags ?? []) as CompareRow[],
    };
  } catch {
    return { connected: false, vocab: [], tags: [] };
  }
}

/** Replace the job's tag list (manual curation); re-syncs to the library. */
export async function editTags(
  job: JobRecord,
  tags: TagEntry[],
  cfg?: TagLaneCfg
): Promise<{ ok: boolean; tags?: TagsDoc; error?: string }> {
  try {
    const res = await fetch(apiUrl(`/translations/${job.jobId}/tags`), {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ tags, ...laneBody(cfg) }),
    });
    const data = await res.json().catch(() => null);
    if (!res.ok) return { ok: false, error: data?.error || `HTTP ${res.status}` };
    return { ok: true, tags: (data?.tags ?? null) as TagsDoc };
  } catch (e) {
    return { ok: false, error: String(e) };
  }
}

/** Fetch tags from an external source URL (nhentai/MangaDex/booru/any JSON). */
export async function externalTags(
  job: JobRecord,
  url: string,
  cfg?: TagLaneCfg
): Promise<{ ok: boolean; tags?: TagsDoc; error?: string }> {
  try {
    const res = await fetch(apiUrl(`/translations/${job.jobId}/tags/external`), {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ url, ...laneBody(cfg) }),
    });
    const data = await res.json().catch(() => null);
    if (!res.ok) return { ok: false, error: data?.error || `HTTP ${res.status}` };
    return { ok: true, tags: (data?.tags ?? null) as TagsDoc };
  } catch (e) {
    return { ok: false, error: String(e) };
  }
}

// Job-level actions served by translation-service: re-run everything,
// resume only the missing/failed pages, or delete the job + its files.
export async function jobAction(
  job: JobRecord,
  action: 'retry' | 'continue' | 'delete' | 'run'
): Promise<{ ok: boolean; error?: string }> {
  const base = job.kind === 'batch'
    ? apiUrl(`/translations/batch/${job.jobId}`)
    : apiUrl(`/translations/${job.jobId}`);
  // "run" = start a DRAFT project's full pipeline (same endpoint as retry:
  // it wipes any previous output and dispatches the folder pass).
  const url = action === 'delete' ? base : action === 'run' ? `${base}/retry` : `${base}/${action}`;
  try {
    const res = await fetch(url, {
      method: action === 'delete' ? 'DELETE' : 'POST',
      ...(action === 'retry' || action === 'run'
        ? { headers: { 'content-type': 'application/json' }, body: retryOverrideBody() }
        : {}),
    });
    const data = await res.json().catch(() => null);
    if (!res.ok) return { ok: false, error: data?.error || `HTTP ${res.status}` };
    if (!isDesktop) {
      // browser build also keeps a local job list — keep it in sync
      if (action === 'delete') {
        await fetch(`/api/jobs?jobId=${encodeURIComponent(job.jobId)}`, { method: 'DELETE' }).catch(() => undefined);
      }
    }
    return { ok: true };
  } catch (e) {
    return { ok: false, error: String(e) };
  }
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

// The service reports the live stage as a raw id ("detect", "model_download",
// ...). Both the dashboard queue and the project header used to print that id
// verbatim, which reads like a stack trace to anyone not in the codebase.
export const STAGE_KEYS: Record<string, TKey> = {
  preprocess: 'jobs.runningPreprocess',
  detect: 'jobs.runningDetect',
  ocr: 'jobs.runningOcr',
  proofread: 'jobs.runningProofread',
  inpaint: 'jobs.runningInpaint',
  translate: 'jobs.runningTranslate',
  render: 'jobs.runningRender',
  letter: 'jobs.runningRender',
  lettering: 'jobs.runningRender',
};

export function stageLabelKey(stage?: string | null): TKey | undefined {
  if (!stage || stage === 'model_download') return undefined;
  return STAGE_KEYS[stage];
}

export function isDone(s: string) {
  return s === 'COMPLETED' || s === 'FAILED';
}

// DRAFT projects are idle by design (nothing dispatched, stages run on
// demand): they are never "running", and they carry full action buttons
// (run / delete / tags) like finished projects do.
export function isIdle(s: string) {
  return isDone(s) || s === 'DRAFT';
}

export function fmtAge(ts: number, locale = 'id-ID'): string {
  const d = new Date(ts);
  return d.toLocaleString(locale, { dateStyle: 'medium', timeStyle: 'short' });
}
