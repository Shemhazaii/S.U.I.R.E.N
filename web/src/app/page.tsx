'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import Link from 'next/link';
import {
  BookOpenText,
  CheckCircle2,
  Download,
  Clock,
  FileArchive,
  FileImage,
  Languages,
  Loader2,
  Send,
  Cpu,
  Sparkles,
  Type,
  UploadCloud,
  XCircle,
} from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Progress } from '@/components/ui/progress';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { fmtAge, fetchStatus, isDone, listJobs, LANGS, TARGETS, TRANSLATORS } from '@/lib/jobs';
import { apiUrl, isDesktop } from '@/lib/api';
import { useI18n } from '@/lib/i18n';
import type { TKey } from '@/lib/i18n';
import { LangToggle } from '@/components/LangToggle';
import { ConnectionStatus } from '@/components/ConnectionStatus';
import { SetupWizard } from '@/components/SetupWizard';
import { ModelInfo, startModelDownload, useModels } from '@/lib/models';
import { getEngineGpu, getLlamaCpu, onNativeDrop, onNativeOpen, pickNativeFile, setEngineGpu, setLlamaCpu } from '@/lib/native';
import type { BatchStatus, JobRecord } from '@/lib/jobs';

const FONTS: { code: string; key: TKey; css?: string }[] = [
  { code: 'none', key: 'form.font.default' },
  { code: 'Anime Ace v05', key: 'form.font.manga', css: '300 15px "Anime Ace v05", sans-serif' },
  { code: 'Comic Shanns', key: 'form.font.western', css: '15px "Comic Shanns", sans-serif' },
];

export default function Dashboard() {
  const { t, lang } = useI18n();
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [statuses, setStatuses] = useState<Record<string, BatchStatus>>({});
  const [file, setFile] = useState<File | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [src, setSrc] = useState('ja');
  const [tgt, setTgt] = useState('id');
  const [trans, setTrans] = useState('custom_openai');
  const [byok, setByok] = useState({ apiBase: '', apiKey: '', model: '' });
  const [font, setFont] = useState('none');
  const [proofread, setProofread] = useState(false);
  const [busy, setBusy] = useState(false);
  const { models: catalog, reload: reloadCatalog } = useModels();

  useEffect(() => {
    try {
      const raw = localStorage.getItem('suiren.byok');
      if (raw) setByok((v) => ({ ...v, ...JSON.parse(raw) }));
    } catch {
      /* ignore corrupt storage */
    }
  }, []);
  const [error, setError] = useState('');
  const [filter, setFilter] = useState<'all' | 'running' | 'done'>('all');
  const fileInput = useRef<HTMLInputElement>(null);

  const loadJobs = useCallback(async () => {
    setJobs(await listJobs());
  }, []);

  useEffect(() => {
    loadJobs();
  }, [loadJobs]);

  // poll live status for all jobs; faster while anything is running
  useEffect(() => {
    let stop = false;
    async function tick() {
      const entries = await Promise.all(
        jobs.map(async (j) => [j.jobId, await fetchStatus(j)] as const)
      );
      if (stop) return;
      const next: Record<string, BatchStatus> = {};
      for (const [id, st] of entries) if (st) next[id] = st;
      setStatuses(next);
    }
    tick();
    const anyRunning = jobs.some((j) => {
      const st = statuses[j.jobId];
      return st ? !isDone(st.status) : true;
    });
    const timer = setInterval(tick, anyRunning ? 2500 : 15000);
    return () => {
      stop = true;
      clearInterval(timer);
    };
  }, [jobs]); // eslint-disable-line react-hooks/exhaustive-deps

  // On desktop, browse routes through the native OS dialog; the hidden
  // <input type=file> remains the browser fallback (and drag-drop path).
  async function openFilePicker() {
    if (isDesktop) {
      const f = await pickNativeFile();
      if (f) pickFile(f);
    } else {
      fileInput.current?.click();
    }
  }

  useEffect(() => {
    if (!isDesktop) return;
    let un: (() => void) | undefined;
    void onNativeOpen(() => void openFilePicker()).then((u) => { un = u; });
    return () => un?.();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // OS file drops: Tauri intercepts them (dragDropEnabled=true), so the
  // HTML5 onDrop only ever works in the browser build; on desktop we get
  // the file through Tauri's drag-drop event instead.
  useEffect(() => {
    if (!isDesktop) return;
    let un: (() => void) | undefined;
    void onNativeDrop((f) => pickFile(f)).then((u) => { un = u; });
    return () => un?.();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function pickFile(f: File | null) {
    if (!f) return;
    const ok = /\.(zip|cbz)$/.test(f.name.toLowerCase()) || f.type.startsWith('image/');
    if (!ok) {
      setError(t('form.err.format'));
      return;
    }
    setError('');
    setFile(f);
  }

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!file) {
      setError(t('form.err.nofile'));
      return;
    }
    setBusy(true);
    setError('');
    const isZip = /\.(zip|cbz)$/.test(file.name.toLowerCase());
    const form = new FormData();
    form.append('file', file);
    form.append('sourceLang', src);
    form.append('targetLang', tgt);
    if (trans === 'byok' && !byok.apiBase.trim()) {
      setError(t('form.err.byok'));
      setBusy(false);
      return;
    }
    form.append('translator', trans === 'byok' ? 'custom_openai' : trans);
    if (trans === 'byok') {
      form.append(
        'customOpenAi',
        JSON.stringify({
          apiBase: byok.apiBase.trim(),
          apiKey: byok.apiKey.trim(),
          model: byok.model.trim(),
        }),
      );
      try {
        localStorage.setItem('suiren.byok', JSON.stringify(byok));
      } catch {
        /* non-fatal */
      }
    }
    if (font && font !== 'none') form.append('fontFamily', font);
    if (proofread) form.append('proofread', 'true');
    const url = isZip ? apiUrl('/translations/batch') : apiUrl('/translations');
    const res = await fetch(url, { method: 'POST', body: form });
    const data = await res.json().catch(() => null);
    if (!res.ok || !data?.jobId) {
      setError(data?.error || `${t('form.err.submit')} (HTTP ${res.status})`);
      setBusy(false);
      return;
    }
    // Browser build records the job in the Next.js store; the desktop build
    // reads it back from the service registry, so there is nothing to write.
    if (!isDesktop) {
      await fetch('/api/jobs', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        jobId: data.jobId,
        kind: isZip ? 'batch' : 'single',
        name: file.name,
        sourceLang: src,
        targetLang: tgt,
        translator: trans,
        createdAt: Date.now(),
      }),
      });
    }
    setFile(null);
    if (fileInput.current) fileInput.current.value = '';
    setBusy(false);
    await loadJobs();
  }

  const runningCount = jobs.filter((j) => {
    const st = statuses[j.jobId];
    return st ? !isDone(st.status) : true;
  }).length;
  const visibleJobs = jobs.filter((j) => {
    if (filter === 'all') return true;
    const st = statuses[j.jobId];
    const done = st ? isDone(st.status) : false;
    return filter === 'done' ? done : !done;
  });

  // first-run setup: engine ONNX files or a translator GGUF still missing
  const setupNeeded =
    !!catalog &&
    (catalog.some((m) => m.id.startsWith('engine-') && !m.present) ||
      (catalog.some((m) => !m.id.startsWith('engine-')) &&
        !catalog.some((m) => !m.id.startsWith('engine-') && m.present)));

  return (
    <div className="h-dvh flex flex-col">
      {/* app toolbar (replaces the web hero header) */}
      <header className="h-12 shrink-0 border-b bg-card/50 px-4 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <BookOpenText className="size-4 text-primary" />
          <span className="text-sm font-semibold">{t('app.title')}</span>
        </div>
        <div className="flex items-center gap-3">
          {runningCount > 0 && (
            <span className="text-xs text-muted-foreground flex items-center gap-1.5">
              <Loader2 className="size-3 animate-spin text-sky-400" />
              {runningCount} {t('jobs.running')}
            </span>
          )}
          <LangToggle />
        </div>
      </header>

      {/* two panes: task composer (left) + queue (right) */}
      <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-[minmax(360px,400px)_minmax(0,1fr)]">
        <section className="lg:border-r p-4 grid gap-4 content-start overflow-y-auto">
          {setupNeeded && catalog && (
            <SetupWizard models={catalog} reload={reloadCatalog} />
          )}

      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-sm">{t('form.new')}</CardTitle>
        </CardHeader>
        <CardContent>
          <form onSubmit={submit} className="grid gap-3">
            {/* drop zone */}
            <div
              role="button"
              tabIndex={0}
              aria-label={t("form.drop.title")}
              onClick={() => void openFilePicker()}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') void openFilePicker();
              }}
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                pickFile(e.dataTransfer.files?.[0] || null);
              }}
              className={`rounded-lg border-2 border-dashed p-4 text-center cursor-pointer transition-colors ${
                dragOver
                  ? 'border-primary bg-primary/5'
                  : file
                    ? 'border-green-600/60'
                    : 'hover:border-primary/60'
              }`}
            >
              <input
                ref={fileInput}
                type="file"
                accept="image/*,.zip,.cbz,application/zip,application/x-cbz,application/vnd.comicbook+zip"
                className="hidden"
                onChange={(e) => pickFile(e.target.files?.[0] || null)}
              />
              {file ? (
                <div className="grid gap-1 justify-items-center">
                  <p className="font-medium text-sm break-all flex items-center gap-2">
                    {/\.(zip|cbz)$/.test(file.name.toLowerCase())
                      ? <FileArchive className="size-4 shrink-0 text-green-500" />
                      : <FileImage className="size-4 shrink-0 text-green-500" />}
                    {file.name}
                  </p>
                  <p className="text-xs text-muted-foreground">
                    {(file.size / 1024 / 1024).toFixed(1)} MB ·{' '}
                    {/\.(zip|cbz)$/.test(file.name.toLowerCase()) ? t('form.batch') : t('form.single')}
                    {t('form.change')}
                  </p>
                </div>
              ) : (
                <div className="grid gap-1 justify-items-center">
                  <UploadCloud className="size-6 text-primary mb-1" />
                  <p className="text-sm font-medium">{t('form.drop.title')}</p>
                  <p className="text-xs text-muted-foreground">{t('form.drop.hint')}</p>
                </div>
              )}
            </div>

            {/* options */}
            {/* pane-relative layout: breakpoint utilities track the window,
                not this column, so pin 2x2 explicitly for the composer. */}
            <div className="grid gap-3">
            <div className="grid grid-cols-2 gap-3">
              <div className="grid gap-1.5">
                <Label className="flex items-center gap-1.5"><Languages className="size-3.5 text-muted-foreground" /> {t("form.from")}</Label>
                <Select value={src} onValueChange={setSrc}>
                  <SelectTrigger className="w-full"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    {LANGS.map((l) => (
                      <SelectItem key={l.code} value={l.code}>{t(('opt.' + l.code) as TKey)}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <div className="grid gap-1.5">
                <Label className="flex items-center gap-1.5"><Languages className="size-3.5 text-muted-foreground" /> {t("form.to")}</Label>
                <Select value={tgt} onValueChange={setTgt}>
                  <SelectTrigger className="w-full"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    {TARGETS.map((l) => (
                      <SelectItem key={l.code} value={l.code}>{t(('opt.' + l.code) as TKey)}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            </div>
              <div className="grid gap-1.5">
                <Label className="flex items-center gap-1.5"><Sparkles className="size-3.5 text-muted-foreground" /> {t("form.translator")}</Label>
                <Select value={trans} onValueChange={setTrans}>
                  <SelectTrigger className="w-full"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    {TRANSLATORS.map((l) => (
                      <SelectItem key={l.code} value={l.code}>{t(('opt.' + l.code) as TKey)}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                {trans === 'byok' && (
                  <div className="grid gap-1.5 pt-1">
                    <Input
                      placeholder={t('form.byok.base')}
                      value={byok.apiBase}
                      onChange={(e) => setByok((v) => ({ ...v, apiBase: e.target.value }))}
                    />
                    <Input
                      type="password"
                      placeholder={t('form.byok.key')}
                      value={byok.apiKey}
                      onChange={(e) => setByok((v) => ({ ...v, apiKey: e.target.value }))}
                    />
                    <Input
                      placeholder={t('form.byok.model')}
                      value={byok.model}
                      onChange={(e) => setByok((v) => ({ ...v, model: e.target.value }))}
                    />
                  </div>
                )}
              </div>
              <div className="grid gap-1.5">
                <Label className="flex items-center gap-1.5"><Type className="size-3.5 text-muted-foreground" /> {t("form.font")}</Label>
                <Select value={font} onValueChange={setFont}>
                  <SelectTrigger className="w-full"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    {FONTS.map((f) => (
                      <SelectItem key={f.code} value={f.code}>
                        <span style={f.css ? { fontFamily: f.css } : undefined}>{t(f.key)}</span>
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <label className="flex items-center gap-2 text-sm text-muted-foreground">
                <input
                  type="checkbox"
                  checked={proofread}
                  onChange={(e) => setProofread(e.target.checked)}
                />
                {t('form.proofread')}
              </label>
            </div>

            <div className="flex items-center gap-3">
              <Button type="submit" disabled={busy || !file}>
                {busy ? (
                  <><Loader2 className="size-4 animate-spin" /> {t('form.sending')}</>
                ) : (
                  <><Send className="size-4" /> {t('form.submit')}</>
                )}
              </Button>
              {error && <p className="text-sm text-red-500">{error}</p>}
            </div>
          </form>

          <ModelCard show={trans !== 'byok' && !setupNeeded} models={catalog} reload={reloadCatalog} />
          <DeviceToggle models={catalog} />
          <EngineDeviceToggle models={catalog} />
        </CardContent>
      </Card>
        </section>

        <section className="p-4 min-h-0 grid gap-2.5 content-start overflow-y-auto">
          <div className="flex items-center justify-between gap-2 pb-1 border-b sticky top-0 bg-background z-10">
            <h2 className="text-sm font-semibold flex items-center gap-2">
              {t('jobs.title')}
              <span className="text-xs font-normal text-muted-foreground">
                {runningCount > 0 ? `${runningCount} ${t('jobs.running')}` : t('jobs.allDone')}
              </span>
            </h2>
            <div className="flex gap-0.5 rounded-md border p-0.5">
              {(['all', 'running', 'done'] as const).map((f) => (
                <button
                  key={f}
                  type="button"
                  onClick={() => setFilter(f)}
                  className={`px-2.5 py-1 rounded text-xs transition-colors ${
                    filter === f ? 'bg-accent text-foreground' : 'text-muted-foreground hover:text-foreground'
                  }`}
                >
                  {f === 'all' ? t('jobs.filter.all') : f === 'running' ? t('jobs.filter.running') : t('jobs.filter.done')}
                </button>
              ))}
            </div>
          </div>
          {jobs.length === 0 && (
            <p className="text-sm text-muted-foreground">{t("jobs.empty")}</p>
          )}
          {jobs.length > 0 && visibleJobs.length === 0 && (
            <p className="text-sm text-muted-foreground">{t("jobs.emptyFilter")}</p>
          )}
          {visibleJobs.map((j) => {
            const st = statuses[j.jobId];
            const donePct =
              st && st.totalImages > 0
                ? Math.round(((st.completedImages + st.failedImages) / st.totalImages) * 100)
                : 0;
            const isFinished = st ? isDone(st.status) : false;
            return (
              <div key={j.jobId} className="rounded-md p-3 grid gap-2 border border-transparent hover:bg-accent/40 transition-colors">
                <div className="flex items-center justify-between gap-2">
                  <Link href={`/jobs?id=${encodeURIComponent(j.jobId)}`} className="font-medium hover:underline break-words min-w-0 flex items-center gap-2">
                    {j.kind === 'batch'
                      ? <FileArchive className="size-4 shrink-0 text-muted-foreground" />
                      : <FileImage className="size-4 shrink-0 text-muted-foreground" />}
                    {j.name}
                  </Link>
                  <div className="flex items-center gap-2 shrink-0">
                    <Badge variant="secondary">{j.sourceLang}→{j.targetLang}</Badge>
                    <StatusBadge status={st?.status || 'QUEUED'} />
                  </div>
                </div>
                {!isFinished && <Progress value={donePct} />}
                <p className="text-xs text-muted-foreground">
                  {st
                    ? (typeof st.completedImages === 'number' && typeof st.totalImages === 'number'
                        ? `${st.completedImages}/${st.totalImages} ${t('jobs.pages')}` +
                          (st.failedImages ? ` (${st.failedImages} ${t('jobs.failed')})` : '')
                        : (st.status || t('jobs.waiting'))) +
                      (st.currentStage ? ` · ${st.currentStage}` : '')
                    : t('jobs.waiting')}
                  {' · '}
                  {fmtAge(j.createdAt, lang === 'id' ? 'id-ID' : 'en-US')}
                </p>
              </div>
            );
          })}
        </section>
      </div>

      {/* bottom status bar, like a desktop app */}
      <footer className="h-7 shrink-0 border-t bg-card/50 px-3 flex items-center gap-4 text-xs text-muted-foreground">
        <ConnectionStatus />
        <span className="ml-auto tabular-nums">{jobs.length} {t('footer.jobs')}</span>
      </footer>
    </div>
  );
}

function StatusBadge({ status }: { status: string }) {
  const map: Record<string, string> = {
    COMPLETED: 'bg-emerald-700 text-white',
    FAILED: 'bg-red-600 text-white',
    TRANSLATING: 'bg-sky-700 text-white',
    QUEUED: 'bg-neutral-500 text-white',
    PREPROCESS: 'bg-amber-700 text-white',
  };
  const Icon =
    status === 'COMPLETED' ? CheckCircle2
    : status === 'FAILED' ? XCircle
    : status === 'QUEUED' ? Clock
    : Loader2;
  const spin = status !== 'COMPLETED' && status !== 'FAILED' && status !== 'QUEUED';
  return (
    <span className={`text-xs px-2 py-0.5 rounded-full inline-flex items-center gap-1 ${map[status] || 'bg-neutral-700 text-white'}`}>
      <Icon className={`size-3 ${spin ? 'animate-spin' : ''}`} />
      {status}
    </span>
  );
}

// Desktop-only: pick the translator's inference device (llama-server
// GPU layers vs CPU). Flipping it restarts the llama sidecar immediately.
function DeviceToggle({ models }: { models: ModelInfo[] | null }) {
  const { t } = useI18n();
  const [cpu, setCpu] = useState(false);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    if (!isDesktop) return;
    void getLlamaCpu().then(setCpu).catch(() => {});
  }, []);
  const hasGguf = !!models?.some((m) => !m.id.startsWith('engine-') && m.present);
  if (!isDesktop || !hasGguf) return null;

  async function pick(next: boolean) {
    if (next === cpu || busy) return;
    setBusy(true);
    try {
      await setLlamaCpu(next);
      setCpu(next);
    } catch {
      /* status dots will show the translator going back up */
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mt-4 rounded-lg border border-border/60 bg-muted/30 p-3 flex items-center justify-between gap-3">
      <div className="min-w-0">
        <div className="text-sm flex items-center gap-1.5">
          <Cpu className="size-4 text-muted-foreground" /> {t('model.device')}
        </div>
        <p className="text-xs text-muted-foreground mt-0.5">{t('model.deviceHint')}</p>
      </div>
      <div className={`flex gap-0.5 rounded-md border p-0.5 shrink-0 ${busy ? 'opacity-60' : ''}`}>
        {[
          { on: false, label: t('model.gpu') },
          { on: true, label: t('model.cpu') },
        ].map((o) => (
          <button
            key={o.label}
            type="button"
            disabled={busy}
            onClick={() => void pick(o.on)}
            className={`px-3 py-1 rounded text-xs transition-colors ${
              cpu === o.on ? 'bg-accent text-foreground' : 'text-muted-foreground hover:text-foreground'
            }`}
          >
            {o.label}
          </button>
        ))}
      </div>
    </div>
  );
}

// Desktop-only: engine ONNX EP (detect/OCR/inpaint). GPU here competes with
// the translator for VRAM; flipping it restarts the engine sidecar.
function EngineDeviceToggle({ models }: { models: ModelInfo[] | null }) {
  const { t } = useI18n();
  const [gpu, setGpu] = useState(false);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    if (!isDesktop) return;
    void getEngineGpu().then(setGpu).catch(() => {});
  }, []);
  const hasEngineModels = !!models?.some((m) => m.id.startsWith('engine-') && m.present);
  if (!isDesktop || !hasEngineModels) return null;

  async function pick(next: boolean) {
    if (next === gpu || busy) return;
    setBusy(true);
    try {
      await setEngineGpu(next);
      setGpu(next);
    } catch {
      /* the engine status dot shows it coming back up */
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mt-4 rounded-lg border border-border/60 bg-muted/30 p-3 flex items-center justify-between gap-3">
      <div className="min-w-0">
        <div className="text-sm flex items-center gap-1.5">
          <Cpu className="size-4 text-muted-foreground" /> {t('engine.device')}
        </div>
        <p className="text-xs text-muted-foreground mt-0.5">{t('engine.deviceHint')}</p>
      </div>
      <div className={`flex gap-0.5 rounded-md border p-0.5 shrink-0 ${busy ? 'opacity-60' : ''}`}>
        {[
          { on: false, label: t('model.cpu') },
          { on: true, label: t('model.gpu') },
        ].map((o) => (
          <button
            key={o.label}
            type="button"
            disabled={busy}
            onClick={() => void pick(o.on)}
            className={`px-3 py-1 rounded text-xs transition-colors ${
              gpu === o.on ? 'bg-accent text-foreground' : 'text-muted-foreground hover:text-foreground'
            }`}
          >
            {o.label}
          </button>
        ))}
      </div>
    </div>
  );
}

function ModelCard({
  show,
  models,
  reload,
}: {
  show: boolean;
  models: ModelInfo[] | null;
  reload: () => void;
}) {
  const { t } = useI18n();

  // keep polling while a download is in flight
  useEffect(() => {
    if (!models?.some((m) => m.download?.status === 'downloading')) return;
    const iv = setInterval(reload, 1500);
    return () => clearInterval(iv);
  }, [models, reload]);

  async function startDownload(id: string) {
    await startModelDownload(id);
    reload();
  }

  if (!show || !models) return null;
  const missing = models.filter((m) => !m.present);
  if (missing.length === 0) return null;

  return (
    <div className="mt-5 rounded-lg border border-border/60 bg-muted/30 p-4">
      <div className="mb-1 flex items-center gap-1.5 text-sm font-medium">
        <Download className="size-4 text-muted-foreground" /> {t('models.title')}
      </div>
      <p className="mb-3 text-xs text-muted-foreground">{t('models.hint')}</p>
      <div className="grid gap-3">
        {missing.map((m) => {
          const dl = m.download;
          const pct =
            dl && dl.total > 0 ? Math.min(100, Math.round((dl.downloaded / dl.total) * 100)) : 0;
          return (
            <div key={m.id} className="grid gap-1.5">
              <div className="flex items-center justify-between gap-2 text-sm">
                <span>{m.label}</span>
                {dl?.status === 'downloading' ? (
                  <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
                    <Loader2 className="size-3.5 animate-spin" />
                    {t('models.downloading')} {pct}%
                  </span>
                ) : dl?.status === 'error' ? (
                  <Button size="sm" variant="outline" onClick={() => startDownload(m.id)}>
                    {t('models.retry')}
                  </Button>
                ) : (
                  <Button size="sm" variant="outline" onClick={() => startDownload(m.id)}>
                    <Download className="size-3.5" /> {t('models.download')}
                  </Button>
                )}
              </div>
              {dl && dl.status !== 'done' && <Progress value={pct} />}
              {dl?.status === 'error' && dl.error && (
                <p className="text-xs text-red-500">{dl.error}</p>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
