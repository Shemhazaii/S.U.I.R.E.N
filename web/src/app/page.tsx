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
  Play,
  RotateCcw,
  Send,
  Sparkles,
  ScanText,
  Frame,
  Pencil,
  Tag,
  Link2,
  Trash2,
  Type,
  UploadCloud,
  XCircle,
  CircleSlash,
} from 'lucide-react';
import { Button } from '@/components/ui/button';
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
import { autoTag, externalTags, fetchStatus, fetchTags, fmtAge, isIdle, jobAction, listJobs, stageLabelKey, LANGS, TARGETS, TRANSLATORS } from '@/lib/jobs';
import { TagsEditDialog } from '@/components/TagsEditDialog';
import { apiUrl, isDesktop } from '@/lib/api';
import { useI18n } from '@/lib/i18n';
import type { TKey } from '@/lib/i18n';
import { LangToggle } from '@/components/LangToggle';
import { ConnectionStatus } from '@/components/ConnectionStatus';
import { SetupWizard } from '@/components/SetupWizard';
import { ModelInfo, startModelDownload, useModels } from '@/lib/models';
import { confirmAction, onNativeDrop, onNativeOpen, pickNativeFile } from '@/lib/native';
import { FONTS, loadFontDefault } from '@/lib/fonts';
import { SettingsDialog } from '@/components/SettingsDialog';
import { loadPipeline, type Pipeline } from '@/lib/pipeline';
import { loadByok, saveByok, type Byok } from '@/lib/byok';
import type { BatchStatus, JobRecord, TagsDoc } from '@/lib/jobs';

// value -> i18n label for the OCR badge on the composer
const OCR_KEYS: Record<string, TKey> = {
  auto: 'form.ocr.auto',
  mangaocr: 'form.ocr.manga',
  baberu: 'form.ocr.baberu',
  hayai: 'form.ocr.hayai',
  tesseract: 'form.ocr.tesseract',
  master: 'form.ocr.master',
};


export default function Dashboard() {
  const { t, lang } = useI18n();
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [statuses, setStatuses] = useState<Record<string, BatchStatus>>({});
  const [file, setFile] = useState<File | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [src, setSrc] = useState('ja');
  const [tgt, setTgt] = useState('id');
  const [trans, setTrans] = useState(() => loadPipeline().translator);
  const [byok, setByok] = useState<Byok>(() => loadByok());
  // The settings dialog writes BYOK to storage; re-read it when the form
  // switches to BYOK so values typed in Settings appear without a reload.
  useEffect(() => {
    if (trans === 'byok') setByok(loadByok());
  }, [trans]);
  const [font, setFont] = useState('none');
  useEffect(() => {
    setFont(loadFontDefault());
  }, []);
  // pipeline model picks + options live in the Settings dialog (Koharu-style)
  const [pipe, setPipe] = useState<Pipeline>(() => loadPipeline());
  const [busy, setBusy] = useState(false);
  // Everything is a project now (Koharu-style): import always creates a
  // project, there is no separate job queue submission. autoRun = kick the
  // full pipeline right after import; off = the project lands as DRAFT and
  // stages are driven from the editor.
  const [autoRun, setAutoRun] = useState(true);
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
  // optional content tags per job (auto-tag is menu-triggered, never automatic)
  const [tagsMap, setTagsMap] = useState<Record<string, NonNullable<TagsDoc>>>({});
  const [tagEdit, setTagEdit] = useState<JobRecord | null>(null);
  const [tagsOpen, setTagsOpen] = useState<Record<string, boolean>>({});
  const [tagBusy, setTagBusy] = useState<Record<string, boolean>>({});
  const [extJob, setExtJob] = useState<string | null>(null);
  const [extUrl, setExtUrl] = useState('');
  const [extBusy, setExtBusy] = useState<Record<string, boolean>>({});
  // run/retry/continue/delete are network calls that take seconds on a big
  // project; without a flag the row looked free to re-click the whole time.
  const [actBusy, setActBusy] = useState<Record<string, boolean>>({});
  // The confirm is awaited (see lib/native confirmAction), which opens a gap
  // where a second click could otherwise start a second delete.
  const actPending = useRef<Set<string>>(new Set());
  const fileInput = useRef<HTMLInputElement>(null);

  const loadJobs = useCallback(async () => {
    const js = await listJobs();
    setJobs(js);
    // restore stored content tags alongside the job list
    const entries = await Promise.all(
      js.map(async (j) => [j.jobId, await fetchTags(j)] as const)
    );
    setTagsMap(
      Object.fromEntries(
        entries
          .filter(([, tg]) => tg != null)
          .map(([id, tg]) => [id, tg as NonNullable<TagsDoc>])
      )
    );
  }, []);

  // project-level actions: run = start a DRAFT pipeline, continue = resume
  // failed/missing pages, retry = re-run everything, delete = remove it all.
  async function actOnJob(j: JobRecord, action: 'run' | 'retry' | 'continue' | 'delete') {
    // Synchronous check-and-claim: the awaited confirm below yields to the
    // event loop, and a second click during that gap must not start a second
    // run of the same action on the same project.
    const key = `${j.jobId}:${action}`;
    if (actPending.current.has(key)) return;
    actPending.current.add(key);
    try {
      // Awaiting is the point: window.confirm() in the Tauri webview showed the
      // popup after the delete had already gone through (2026-12-29).
      if (action === 'delete' && !(await confirmAction(t('jobs.deleteConfirm')))) return;
      // retry re-dispatches the folder pass and overwrites detect/OCR/inpaint/
      // translation/coloring already on disk for this project.
      if (action === 'retry' && !(await confirmAction(t('jobs.retryWarn')))) return;
      setError('');
      setActBusy((m) => ({ ...m, [j.jobId]: true }));
      const r = await jobAction(j, action);
      setActBusy((m) => {
        const n = { ...m };
        delete n[j.jobId];
        return n;
      });
      if (!r.ok) setError(`${t('jobs.errAct')}: ${r.error}`);
      if (action === 'delete') {
        setTagsMap((m) => {
          const n = { ...m };
          delete n[j.jobId];
          return n;
        });
      }
      loadJobs();
    } finally {
      actPending.current.delete(key);
    }
  }

  // optional content tags: parse the archive's own metadata first, else run
  // the WD tagger sidecar server-side. Explicit user action only.
  async function actTag(j: JobRecord) {
    setTagBusy((m) => ({ ...m, [j.jobId]: true }));
    setError('');
    const r = await autoTag(j, {
      libraryUrl: pipe.tagLibraryUrl,
      libraryKey: pipe.tagLibraryKey,
    });
    if (!r.ok) setError(`${t('jobs.tagFail')}: ${r.error}`);
    else {
      const tg = r.tags;
      if (tg) setTagsMap((m) => ({ ...m, [j.jobId]: tg }));
    }
    setTagBusy((m) => ({ ...m, [j.jobId]: false }));
  }

  // optional external tags: user pastes a source URL (nhentai/MangaDex/
  // booru/any JSON API); the service maps it and sniffs tag names.
  async function actExtTag(j: JobRecord) {
    const url = extUrl.trim();
    if (!url) return;
    setExtBusy((m) => ({ ...m, [j.jobId]: true }));
    setError('');
    const r = await externalTags(j, url, {
      libraryUrl: pipe.tagLibraryUrl,
      libraryKey: pipe.tagLibraryKey,
    });
    if (!r.ok) setError(`${t('jobs.extFail')}: ${r.error}`);
    else {
      const tg = r.tags;
      if (tg) setTagsMap((m) => ({ ...m, [j.jobId]: tg }));
      setExtJob(null);
      setExtUrl('');
    }
    setExtBusy((m) => ({ ...m, [j.jobId]: false }));
  }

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
      return st ? !isIdle(st.status) : true;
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
      saveByok(byok);
    }
    if (font && font !== 'none') form.append('fontFamily', font);
    if (pipe.proofread) form.append('proofread', 'true');
    if (pipe.colorize) form.append('colorize', '1');
    if (pipe.ocr !== 'auto') form.append('ocr', pipe.ocr);
    if (pipe.detector !== 'auto') form.append('detector', pipe.detector);
    if (!pipe.onomatopoeia) form.append('onomatopoeia', '0');
    if (pipe.onomatopoeia && pipe.onomatopoeiaThreshold.trim())
      form.append('onomatopoeiaThreshold', pipe.onomatopoeiaThreshold.trim());
    if (pipe.onomatopoeia && !pipe.onomatopoeiaStyle) form.append('sfxStyle', '0');
    if (pipe.injectPrompt.trim()) form.append('injectPrompt', pipe.injectPrompt.trim());
    if (pipe.inpainter.startsWith('diffusion') || pipe.inpainter === 'lama_large' || pipe.inpainter === 'lama_mpe' || pipe.inpainter === 'auto') form.append('inpainter', pipe.inpainter);
    if (pipe.inpaintPrompt.trim()) form.append('inpaintPrompt', pipe.inpaintPrompt.trim());
    // "edit only" runs: omit translate and/or the inpaint+render tail —
    // detection + OCR always run, everything else is opt-out (see Settings).
    if (!pipe.stageTranslate || !pipe.stageFinish) {
      const st: string[] = [];
      if (pipe.stageTranslate) st.push('translate');
      if (pipe.stageFinish) st.push('finish');
      // Empty multipart values get dropped server-side; "none" is the
      // explicit prep-only sentinel.
      form.append('stages', st.length ? st.join(',') : 'none');
    }
    // Every import — image or archive — creates a PROJECT. start=1 runs
    // the pipeline right away; start=0 lands a DRAFT driven from the editor.
    form.append('start', autoRun ? '1' : '0');
    const res = await fetch(apiUrl('/translations/projects'), { method: 'POST', body: form });
    const data = await res.json().catch(() => null);
    if (!res.ok || !data?.jobId) {
      setError(data?.error || `${t('form.err.submit')} (HTTP ${res.status})`);
      setBusy(false);
      return;
    }
    // Browser build records the project in the Next.js store; the desktop
    // build reads it back from the service registry, so nothing to write.
    // Record BEFORE the draft redirect or the draft never lands in the list.
    if (!isDesktop) {
      await fetch('/api/jobs', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        jobId: data.jobId,
        kind: 'batch',
        name: file.name,
        sourceLang: src,
        targetLang: tgt,
        translator: trans,
        createdAt: Date.now(),
      }),
      });
    }
    if (!autoRun) {
      // Draft project: land directly in the editor; stages run on demand.
      window.location.assign(data.editorUrl ?? `/jobs?id=${data.jobId}`);
      return;
    }
    setFile(null);
    if (fileInput.current) fileInput.current.value = '';
    setBusy(false);
    await loadJobs();
  }

  const runningCount = jobs.filter((j) => {
    const st = statuses[j.jobId];
    // unknown status (service unreachable) is NOT running — counting it made
    // the header claim "N berjalan" while everything was actually offline
    return st ? !isIdle(st.status) : false;
  }).length;
  const visibleJobs = jobs.filter((j) => {
    if (filter === 'all') return true;
    const st = statuses[j.jobId];
    if (filter === 'running') return st ? !isIdle(st.status) : false;
    // an unknown status (service unreachable) belongs to neither bucket: the
    // row shows under "all" with an explicit unknown badge rather than
    // pretending to run and hiding from "done"
    // "done" = run finished (COMPLETED/FAILED). DRAFT projects are idle
    // but not done — they only appear under "all" until they run.
    return st ? isIdle(st.status) && st.status !== 'DRAFT' : false;
  });

  // first-run setup: engine ONNX files or a translator GGUF still missing
  const setupNeeded =
    !!catalog &&
    (catalog.some((m) => m.id.startsWith('engine-') && !m.present) ||
      (catalog.some((m) => !m.id.startsWith('engine-')) &&
        !catalog.some((m) => !m.id.startsWith('engine-') && m.present)));

  // First-run gate: while the required files are missing the setup wizard IS
  // the app (full screen, before the main menu). "Skip" reveals the dashboard
  // anyway (BYOK route); the wizard then keeps showing as an inline card.
  const [setupSkipped, setSetupSkipped] = useState(() => {
    try {
      return localStorage.getItem('suiren.' + 'setupSkipped') === '1';
    } catch {
      return false;
    }
  });
  if (setupNeeded && catalog && !setupSkipped) {
    return (
      <div className="flex-1 min-h-0 flex flex-col">
        <header className="h-12 shrink-0 border-b bg-card/50 px-4 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <BookOpenText className="size-4 text-primary" />
            <span className="text-sm font-semibold">{t('app.title')}</span>
          </div>
          <LangToggle />
        </header>
        <div className="flex-1 min-h-0 overflow-y-auto grid place-items-center p-4">
          <div className="w-full max-w-md">
            <SetupWizard
              models={catalog}
              reload={reloadCatalog}
              onSkip={() => {
                try {
                  localStorage.setItem('suiren.' + 'setupSkipped', '1');
                } catch {
                  /* private mode */
                }
                setSetupSkipped(true);
              }}
            />
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="flex-1 min-h-0 flex flex-col">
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
          <SettingsDialog models={catalog} pipe={pipe} setPipe={setPipe} />
          {tagEdit && (
            <TagsEditDialog
              job={tagEdit}
              doc={tagsMap[tagEdit.jobId] ?? null}
              cfg={{ libraryUrl: pipe.tagLibraryUrl, libraryKey: pipe.tagLibraryKey }}
              onSaved={(d) => setTagsMap((m) => ({ ...m, [tagEdit.jobId]: d }))}
              onOpenChange={(o) => !o && setTagEdit(null)}
            />
          )}
        </div>
      </header>

      {/* two panes: task composer (left) + queue (right); no card chrome —
          a flat desktop-form column that fits the pane without scrolling */}
      <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-[minmax(320px,380px)_minmax(0,1fr)]">
        <section className="lg:border-r p-3 grid gap-3 content-start overflow-y-auto overflow-x-clip min-w-0">
          {setupNeeded && catalog && (
            <SetupWizard models={catalog} reload={reloadCatalog} />
          )}

          <div className="grid gap-2.5">
            <div className="flex items-center justify-between">
              <span className="text-sm font-semibold flex items-center gap-1.5">
                <FileImage className="size-4 text-primary" /> {t('form.new')}
              </span>
            </div>
            <form onSubmit={submit} className="grid gap-2.5">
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
              aria-disabled={busy}
              title={busy ? t('jobs.importBlocked') : undefined}
              className={`rounded-lg border-2 border-dashed p-3 text-center cursor-pointer transition-colors ${
                dragOver
                  ? 'border-primary bg-primary/5'
                  : file
                    ? 'border-green-600/60'
                    : 'hover:border-primary/60'
              } ${busy ? 'opacity-60' : ''}`}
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
              {/* pipeline model picks live in the Settings dialog (gear icon);
                  the composer only shows what the current defaults are. */}
              <div className="flex flex-wrap items-center gap-1.5">
                <Badge variant="secondary" className="text-[11px] font-normal">
                  <Frame className="size-3 mr-1" />
                  {pipe.detector === 'auto' ? t('form.detector.auto') : t('form.detector.rfdetr')}
                </Badge>
                <Badge variant="secondary" className="text-[11px] font-normal">
                  <ScanText className="size-3 mr-1" />
                  {t(OCR_KEYS[pipe.ocr] ?? 'form.ocr.auto')}
                </Badge>
                {pipe.colorize && (
                  // colouring rides on every submit when switched on, and it is
                  // the one stage that can cost minutes per page — show it here
                  // rather than leaving it buried in Settings.
                  <Badge
                    variant="secondary"
                    className="text-[11px] font-normal text-amber-700 dark:text-amber-400"
                    title={`${t('settings.colorizeCard')} — ${t('settings.colorizeHint')}`}
                  >
                    <Sparkles className="size-3 mr-1" />
                    {t('settings.colorize')} · {t('exp.badge')}
                  </Badge>
                )}
                <Badge variant="secondary" className="text-[11px] font-normal">
                  <Sparkles className="size-3 mr-1" />
                  {pipe.inpainter === 'diffusion_uncensored'
                    ? t('form.inpainter.diffusionUncensored')
                    : pipe.inpainter === 'diffusion'
                      ? t('form.inpainter.diffusion')
                      : t('form.inpainter.lama')}
                </Badge>
                <span className="text-[11px] text-muted-foreground">{t('form.pipeline.summary')}</span>
              </div>
            </div>

            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-3">
                <Button
                  type="submit"
                  disabled={busy || !file}
                  title={!file ? t('form.needFile') : busy ? t('jobs.importBlocked') : undefined}
                >
                  {busy ? (
                    <><Loader2 className="size-4 animate-spin" /> {t('form.sending')}</>
                  ) : (
                    <><Send className="size-4" /> {t('form.submit')}</>
                  )}
                </Button>
                <label className="flex items-center gap-1.5 text-xs cursor-pointer">
                  <input
                    type="checkbox"
                    checked={autoRun}
                    onChange={(e) => setAutoRun(e.target.checked)}
                  />
                  {t('form.autoRun')}
                </label>
              </div>
              {error && <p className="text-sm text-red-500 text-right">{error}</p>}
            </div>
            </form>

            <ModelCard show={trans !== 'byok' && !setupNeeded} models={catalog} reload={reloadCatalog} />
          </div>
        </section>

        <section className="p-4 min-h-0 grid grid-cols-[minmax(0,1fr)] [&>*]:min-w-0 gap-2.5 content-start overflow-y-auto overflow-x-clip min-w-0">
          <div className="flex items-center justify-between gap-2 pb-1 border-b sticky top-0 bg-background z-10">
            <h2 className="text-sm font-semibold flex items-center gap-2">
              {t('jobs.title')}
              <span className="text-xs font-normal text-muted-foreground">
                {runningCount > 0 ? `${runningCount} ${t('jobs.runningProjects')}` : t('jobs.allDone')}
              </span>
            </h2>
            <div className="flex gap-0.5 rounded-md border p-0.5" role="group" aria-label={t('jobs.filterAria')}>
              {(['all', 'running', 'done'] as const).map((f) => (
                <button
                  key={f}
                  type="button"
                  onClick={() => setFilter(f)}
                  aria-pressed={filter === f}
                  className={`px-2.5 py-1 rounded text-xs transition-colors ${
                    filter === f ? 'bg-accent text-foreground' : 'text-muted-foreground hover:text-foreground'
                  }`}
                >
                  {f === 'all' ? t('jobs.filter.all') : f === 'running' ? t('jobs.filter.running') : t('jobs.filter.done')}
                </button>
              ))}
            </div>
          </div>
          {error && (
            <p role="alert" className="text-xs text-destructive min-w-0 break-words">{error}</p>
          )}
          {jobs.length === 0 && (
            <div className="grid gap-1 text-muted-foreground">
              <p className="text-sm font-medium">{t('jobs.emptyTitle')}</p>
              <p className="text-xs">{t('jobs.emptyBody')}</p>
            </div>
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
            // unknown (no status because the service is unreachable) is NOT a
            // live run: no progress bar, and the row keeps its action buttons
            const idle = st ? isIdle(st.status) : true;
            const draft = st?.status === 'DRAFT';
            // Lazy weight downloads surface as stage 'model_download' with
            // currentStep/total as BYTES (see service suiren.rs); show a
            // byte bar + filename instead of a frozen 0% page counter.
            const downloading = !idle && st?.currentStage === 'model_download';
            const stageKey = stageLabelKey(st?.currentStage);
            const dlPct = downloading && st?.currentTotalSteps
              ? Math.min(99, Math.max(1, Math.round(((st.currentStep ?? 0) / st.currentTotalSteps) * 100)))
              : 0;
            return (
              <div key={j.jobId} className="rounded-md p-3 grid gap-2 border border-transparent hover:bg-accent/40 transition-colors">
                <div className="flex items-center justify-between gap-2">
                  <Link href={`/jobs?id=${encodeURIComponent(j.jobId)}`} className="font-medium hover:underline break-all min-w-0 flex items-center gap-2">
                    {j.kind === 'batch'
                      ? <FileArchive className="size-4 shrink-0 text-muted-foreground" />
                      : <FileImage className="size-4 shrink-0 text-muted-foreground" />}
                    {j.name}
                  </Link>
                  <div className="flex items-center gap-2 shrink-0">
                    {idle && (
                      <div
                        className={`flex items-center gap-0.5 ${actBusy[j.jobId] ? 'opacity-50 pointer-events-none' : ''}`}
                        aria-busy={!!actBusy[j.jobId]}
                      >
                        {draft && (
                          <button
                            type="button"
                            onClick={() => actOnJob(j, 'run')}
                            title={t('jobs.run')}
                            aria-label={t('jobs.run')}
                            className="p-1.5 rounded-md text-muted-foreground hover:text-sky-400 hover:bg-accent transition-colors"
                          >
                            <Play className="size-4" />
                          </button>
                        )}
                        {!draft &&
                          (st?.status === 'FAILED' ||
                            (st?.status === 'COMPLETED' && (st.failedImages ?? 0) > 0)) && (
                            <button
                              type="button"
                              onClick={() => actOnJob(j, 'continue')}
                              title={t('jobs.continue')}
                              aria-label={t('jobs.continue')}
                              className="p-1.5 rounded-md text-muted-foreground hover:text-emerald-500 hover:bg-accent transition-colors"
                            >
                              <Play className="size-4" />
                            </button>
                          )}
                        {!draft && (
                          <button
                            type="button"
                            onClick={() => actOnJob(j, 'retry')}
                            title={t('jobs.retry')}
                            aria-label={t('jobs.retry')}
                            className="p-1.5 rounded-md text-muted-foreground hover:text-amber-500 hover:bg-accent transition-colors"
                          >
                            <RotateCcw className="size-4" />
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => actOnJob(j, 'delete')}
                          title={t('jobs.delete')}
                          aria-label={t('jobs.delete')}
                          className="p-1.5 rounded-md text-muted-foreground hover:text-red-500 hover:bg-accent transition-colors"
                        >
                          <Trash2 className="size-4" />
                        </button>
                        <button
                          type="button"
                          onClick={() => actTag(j)}
                          title={tagBusy[j.jobId] ? t('jobs.tagging') : t('jobs.autoTag')}
                          aria-label={tagBusy[j.jobId] ? t('jobs.tagging') : t('jobs.autoTag')}
                          disabled={!!tagBusy[j.jobId]}
                          className="p-1.5 rounded-md text-muted-foreground hover:text-violet-400 hover:bg-accent transition-colors"
                        >
                          {tagBusy[j.jobId] ? (
                            <Loader2 className="size-4 animate-spin" />
                          ) : (
                            <Tag className="size-4" />
                          )}
                        </button>
                        <button
                          type="button"
                          onClick={() => setTagEdit(j)}
                          title={t('jobs.editTags')}
                          aria-label={t('jobs.editTags')}
                          className="p-1.5 rounded-md text-muted-foreground hover:text-violet-300 hover:bg-accent transition-colors"
                        >
                          <Pencil className="size-4" />
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setExtJob(extJob === j.jobId ? null : j.jobId);
                            setExtUrl('');
                          }}
                          title={t('jobs.extTip')}
                          aria-label={t('jobs.extTip')}
                          className="p-1.5 rounded-md text-muted-foreground hover:text-sky-400 hover:bg-accent transition-colors"
                        >
                          {extBusy[j.jobId] ? (
                            <Loader2 className="size-4 animate-spin" />
                          ) : (
                            <Link2 className="size-4" />
                          )}
                        </button>
                      </div>
                    )}
                    <Badge variant="secondary">{j.sourceLang}→{j.targetLang}</Badge>
                    <StatusBadge status={st?.status || 'UNKNOWN'} />
                  </div>
                </div>
                {!idle && <Progress value={downloading ? dlPct : donePct} />}
                {downloading && (
                  <p className="text-xs text-muted-foreground">
                    {t('jobs.downloadingModel') ?? 'Unduh bobot model'}
                    {st?.progressDetail ? ` · ${st.progressDetail}` : ''}
                    {' · '}{fmtBytes(st?.currentStep)}/{fmtBytes(st?.currentTotalSteps)} ({dlPct}%)
                  </p>
                )}
                <p className="text-xs text-muted-foreground">
                  {st
                    ? (typeof st.completedImages === 'number' && typeof st.totalImages === 'number'
                        ? `${st.completedImages}/${st.totalImages} ${t('jobs.pages')}` +
                          (st.failedImages ? ` (${st.failedImages} ${t('jobs.failed')})` : '')
                        : (st.status || t('jobs.waiting'))) +
                      (stageKey
                        ? ` · ${t(stageKey)}`
                        : st?.currentStage && st.currentStage !== 'model_download'
                          ? ` · ${st.currentStage}`
                          : '')
                    : t('jobs.waiting')}
                  {' · '}
                  {fmtAge(j.createdAt, lang === 'id' ? 'id-ID' : 'en-US')}
                </p>
                {st?.status === 'FAILED' && st.errorMessage && (
                  <p role="alert" className="text-xs text-destructive min-w-0 break-words">
                    {t('jobs.failedLabel')}
                    {st.errorMessage}
                  </p>
                )}
                {extJob === j.jobId && (
                  <form
                    className="flex gap-1.5"
                    onSubmit={(e) => {
                      e.preventDefault();
                      actExtTag(j);
                    }}
                  >
                    <input
                      value={extUrl}
                      onChange={(e) => setExtUrl(e.target.value)}
                      placeholder={t('jobs.extPlaceholder')}
                      className="h-8 flex-1 rounded-md border border-input bg-background px-2 text-xs"
                    />
                    <Button
                      type="submit"
                      size="sm"
                      variant="secondary"
                      disabled={extBusy[j.jobId] || !extUrl.trim()}
                    >
                      {t('jobs.extGo')}
                    </Button>
                  </form>
                )}
                {(() => {
                  const doc = tagsMap[j.jobId];
                  if (!doc || doc.tags.length === 0) return null;
                  return (
                    <div className="flex flex-wrap items-center gap-1">
                      <span className="text-[11px] text-muted-foreground">
                        {doc.source === 'archive_meta'
                          ? t('jobs.tagsMeta')
                          : doc.source === 'external_api'
                            ? `tags ${doc.model ?? ''}`
                            : t('jobs.tagsModel')}
                        :
                      </span>
                      {(tagsOpen[j.jobId] ? doc.tags : doc.tags.slice(0, 12)).map((tg) => (
                        <Badge
                          key={tg.tag}
                          variant="outline"
                          className="text-[10px] font-normal"
                          title={[
                            tg.score != null ? `p=${tg.score.toFixed(2)}` : null,
                            tg.kind && tg.kind !== 'general' ? tg.kind : null,
                            tg.pages != null ? `${tg.pages}p` : null,
                            tg.libraryTag && tg.libraryTag !== tg.tag ? `→ ${tg.libraryTag}` : null,
                          ]
                            .filter(Boolean)
                            .join(' ') || undefined}
                        >
                          {tg.kind === 'character' ? '★ ' : tg.kind === 'copyright' ? '© ' : ''}
                          {tg.tag}
                        </Badge>
                      ))}
                      {doc.tags.length > 12 && !tagsOpen[j.jobId] && (
                        <button
                          type="button"
                          onClick={() => setTagsOpen((m) => ({ ...m, [j.jobId]: true }))}
                          className="rounded px-1 text-[11px] text-muted-foreground underline decoration-dotted underline-offset-2 hover:text-foreground"
                          title={`${doc.tags.length} tags`}
                        >
                          +{doc.tags.length - 12} {t('jobs.tagsShow')}
                        </button>
                      )}
                      {tagsOpen[j.jobId] && doc.tags.length > 12 && (
                        <button
                          type="button"
                          onClick={() => setTagsOpen((m) => ({ ...m, [j.jobId]: false }))}
                          className="rounded px-1 text-[11px] text-muted-foreground underline decoration-dotted underline-offset-2 hover:text-foreground"
                        >
                          {t('jobs.tagsHide')}
                        </button>
                      )}
                    </div>
                  );
                })()}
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

function fmtBytes(n?: number | null): string {
  if (!n || n <= 0) return '0 MB';
  const gb = n / 1e9;
  if (gb >= 0.1) return gb.toFixed(1).replace(/\.0$/, '') + ' GB';
  return Math.max(1, Math.round(n / 1e6)) + ' MB';
}

function StatusBadge({ status }: { status: string }) {
  const { t } = useI18n();
  const map: Record<string, string> = {
    COMPLETED: 'bg-emerald-700 text-white',
    FAILED: 'bg-red-600 text-white',
    TRANSLATING: 'bg-sky-700 text-white',
    QUEUED: 'bg-neutral-500 text-white',
    PREPROCESS: 'bg-amber-700 text-white',
    DRAFT: 'bg-violet-700 text-white',
    UNKNOWN: 'bg-neutral-600 text-white',
  };
  const labels: Record<string, TKey> = {
    COMPLETED: 'jobs.stCompleted',
    FAILED: 'jobs.stFailed',
    TRANSLATING: 'jobs.stTranslating',
    QUEUED: 'jobs.stQueued',
    PREPROCESS: 'jobs.stPreprocess',
    DRAFT: 'jobs.stProject',
    UNKNOWN: 'jobs.stUnknown',
  };
  const Icon =
    status === 'COMPLETED' ? CheckCircle2
    : status === 'FAILED' ? XCircle
    : status === 'QUEUED' ? Clock
    : status === 'DRAFT' ? Pencil
    : status === 'UNKNOWN' ? CircleSlash
    : Loader2;
  // DRAFT is the project-flow state: worked stage-by-stage from the
  // editor. "Draft" sounded unfinished / required a completion step —
  // label it Project, matching how it is actually used.
  const label = t(labels[status] || 'jobs.stUnknown');
  const spin = status !== 'COMPLETED' && status !== 'FAILED' && status !== 'QUEUED' && status !== 'DRAFT' && status !== 'UNKNOWN';
  return (
    <span
      className={`text-xs px-2 py-0.5 rounded-full inline-flex items-center gap-1 ${map[status] || 'bg-neutral-700 text-white'}`}
      title={status === 'DRAFT' ? t('jobs.stProjectHint') : status === 'UNKNOWN' ? t('conn.offline') : undefined}
    >
      <Icon className={`size-3 ${spin ? 'animate-spin' : ''}`} />
      {label}
    </span>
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
