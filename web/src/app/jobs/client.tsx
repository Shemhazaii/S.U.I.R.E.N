'use client';

import { useCallback, useEffect, useState } from 'react';
import { useRouter, useSearchParams } from 'next/navigation';
import { Button } from '@/components/ui/button';
import { Progress } from '@/components/ui/progress';
import PageEditor from '@/components/PageEditor';
import { useI18n } from '@/lib/i18n';
import { ArrowLeft, Download, Pencil } from 'lucide-react';
import { apiUrl, isDesktop } from '@/lib/api';
import { saveBinaryFile } from '@/lib/native';
import { listJobs } from '@/lib/jobs';

type PageEntry = { name: string; size: number; modifiedAt: number };

type Status = {
  jobId: string;
  status: string;
  sourceLang: string;
  targetLang: string;
  translator: string;
  totalImages: number;
  completedImages: number;
  failedImages: number;
  currentStage?: string | null;
  currentImagePath?: string | null;
  errorMessage?: string | null;
};

type Page = {
  result: PageEntry | null;
  original: PageEntry | null;
  key: string;
};

export default function JobDetailClient() {
  const { t } = useI18n();
  const router = useRouter();
  const params = useSearchParams();
  const id = params?.get('id') ?? '';
  const [kind, setKind] = useState<'batch' | 'single'>('batch');
  const [status, setStatus] = useState<Status | null>(null);
  const [pages, setPages] = useState<Page[]>([]);
  const [singleResult, setSingleResult] = useState<string | null>(null);
  const [editing, setEditing] = useState<Page | null>(null);
  // once the user closes the editor we stop auto-reopening it and show the
  // summary card instead
  const [editorDismissed, setEditorDismissed] = useState(false);
  const [name, setName] = useState('');
  const [toast, setToast] = useState('');

  const download = async (path: string, fileName: string) => {
    const url = apiUrl(path);
    if (!isDesktop) {
      const a = document.createElement('a');
      a.href = url;
      a.download = fileName;
      a.click();
      return;
    }
    try {
      if (await saveBinaryFile(url, fileName)) setToast(t('detail.saved'));
    } catch (e) {
      setToast(String(e));
    }
  };

  const load = useCallback(async () => {
    // decide kind from local index
    const jobs = await listJobs();
    const rec = jobs.find((j) => j.jobId === id);
    const k: 'batch' | 'single' = rec?.kind || 'batch';
    setName(rec?.name || id.slice(0, 8));
    setKind(k);
    const st = await fetch(
      k === 'batch' ? apiUrl(`/translations/batch/${id}`) : apiUrl(`/translations/${id}`)
    );
    if (st.ok) setStatus(await st.json());

    if (k === 'batch') {
      const [pRes, oRes] = await Promise.all([
        fetch(apiUrl(`/translations/batch/${id}/pages`)),
        fetch(apiUrl(`/translations/batch/${id}/originals`)),
      ]);
      const pdata = pRes.ok ? await pRes.json() : { pages: [] };
      const odata = oRes.ok ? await oRes.json() : { originals: [] };
      // canonical key = filename stem (original "1.webp" matches result "translated/1.png")
      const origByStem = new Map<string, PageEntry>();
      for (const o of odata.originals || []) origByStem.set(stem(baseName(o.name)), o);
      const resultByStem = new Map<string, PageEntry>();
      for (const p of pdata.pages || []) {
        // ONLY direct translated/<stem>.png entries — the pages listing also
        // contains translated/backgrounds/, translated/blocks/ and
        // translated/originals/, which must never masquerade as the result
        // image (that used to make the UI show the untranslated original).
        const parts = p.name.split('/');
        if (parts.length !== 2 || parts[0] !== 'translated') continue;
        resultByStem.set(stem(parts[1]), p);
      }

      const stems = new Set<string>([...origByStem.keys(), ...resultByStem.keys()]);

      setPages(
        [...stems]
          .sort((a, b) => {
            const na = parseInt(a, 10), nb = parseInt(b, 10);
            if (!isNaN(na) && !isNaN(nb) && na !== nb) return na - nb;
            return a.localeCompare(b);
          })
          .map((key) => ({
            key,
            original: origByStem.get(key) || null,
            result: resultByStem.get(key) || null,
          }))
      );
    } else {
      setSingleResult(apiUrl(`/translations/${id}/result`));
    }
  }, [id]);

  useEffect(() => {
    load();
    const timer = setInterval(load, 3000);
    return () => clearInterval(timer);
  }, [load]);

  const running = status && !['COMPLETED', 'FAILED'].includes(status.status);

  // batch flow has no page grid anymore: when the job is done, go straight
  // into the editor (all per-page actions — edit, retry, compare original —
  // live inside it). Closing the editor lands on the summary card.
  useEffect(() => {
    if (kind !== 'batch' || editorDismissed || editing || running) return;
    const first = pages.find((p) => p.result);
    if (first) setEditing(first);
  }, [kind, pages, editing, editorDismissed, running]);

  // toasts fade out on their own so failures don't linger forever
  useEffect(() => {
    if (!toast) return;
    const id = setTimeout(() => setToast(''), 6000);
    return () => clearTimeout(id);
  }, [toast]);

  const pct = status
    ? status.status === 'COMPLETED'
      ? 100
      : status.totalImages
      ? Math.round(((status.completedImages + status.failedImages) / status.totalImages) * 100)
      : 0
    : 0;

  return (
    <div className="h-dvh flex flex-col">
      {/* app toolbar: back + job identity + primary action */}
      <header className="h-12 shrink-0 border-b bg-card/50 px-3 flex items-center gap-3">
        <Button
          size="icon-sm"
          variant="ghost"
          aria-label={t('detail.back')}
          title={t('detail.back')}
          onClick={() => router.push('/')}
        >
          <ArrowLeft className="size-4" />
        </Button>
        <div className="min-w-0 flex-1">
          <div className="text-sm font-medium truncate">{name}</div>
          <div className="text-xs text-muted-foreground truncate">
            {status
              ? `${status.sourceLang}→${status.targetLang} · ${status.translator}`
              : t('detail.loading')}
          </div>
        </div>
        {kind === 'batch' && (
          <div className="flex gap-1.5 shrink-0">
            <Button size="sm" variant="secondary" onClick={() => download(`/translations/batch/${id}/result`, `translated-${(name || id).replace(/\.[^.]+$/, '')}.zip`)}>
              <Download className="size-3.5 mr-1.5" /> ZIP
            </Button>
            <Button size="sm" variant="secondary" onClick={() => download(`/translations/batch/${id}/result.cbz`, `translated-${(name || id).replace(/\.[^.]+$/, '')}.cbz`)}>
              <Download className="size-3.5 mr-1.5" /> CBZ
            </Button>
          </div>
        )}
      </header>

      {/* progress strip under the toolbar */}
      {status && (
        <div className="shrink-0 border-b px-3 py-2 grid gap-1.5">
          <Progress
            className={status.status === 'COMPLETED' ? '[&>[data-slot=progress-indicator]]:bg-emerald-500' : ''}
            value={pct}
          />
          <div className="flex items-center gap-3 text-xs text-muted-foreground">
            <span className="tabular-nums shrink-0">
              {status.completedImages}/{status.totalImages} {t('detail.pagesDone')}
              {status.failedImages ? ` · ${status.failedImages} ${t('detail.failed')}` : ''}
            </span>
            {running && status.currentStage ? <span className="truncate">{status.currentStage}</span> : null}
            {status.currentImagePath && running ? <span className="truncate">{status.currentImagePath}</span> : null}
            {status.errorMessage && <span className="text-red-500 truncate">{status.errorMessage}</span>}
          </div>
          {toast && <p className="text-xs text-amber-500">{toast}</p>}
        </div>
      )}

      <div className="flex-1 min-h-0 overflow-y-auto p-3">
      {kind === 'single' && singleResult && (
        status?.status === 'COMPLETED' ? (
          <img src={singleResult} alt="hasil" className="max-w-full rounded border mx-auto" />
        ) : (
          <Progress value={pct} />
        )
      )}

        {kind === 'batch' && (
          <div className="h-full grid place-items-center">
            {editorDismissed ? (
              <div className="grid gap-3 justify-items-center text-center max-w-md">
                <p className="text-sm text-muted-foreground">
                  {pages.filter((p) => p.result).length}/{pages.length} {t('detail.pages')} ·{' '}
                  {status?.status === 'COMPLETED' ? 'selesai' : status?.status}
                </p>
                <Button
                  onClick={() => {
                    const first = pages.find((p) => p.result);
                    if (first) {
                      setEditorDismissed(false);
                      setEditing(first);
                    }
                  }}
                  disabled={!pages.some((p) => p.result)}
                >
                  <Pencil className="size-3.5 mr-1.5" /> {t('page.edit')}
                </Button>
                <p className="text-xs text-muted-foreground">
                  ZIP / CBZ ada di toolbar atas; di dalam editor ada ↻ terjemahkan ulang halaman dan 👁 lihat halaman asli.
                </p>
              </div>
            ) : (
              <p className="text-sm text-muted-foreground">
                {running ? t('detail.loading') : 'menyiapkan editor…'}
              </p>
            )}
          </div>
        )}
      </div>

      {/* bottom status bar */}
      <footer className="h-7 shrink-0 border-t bg-card/50 px-3 flex items-center gap-4 text-xs text-muted-foreground">
        <span className="tabular-nums">{pages.length} {t('detail.pages')}</span>
        {status && <span>· {status.status}</span>}
        <span className="ml-auto tabular-nums">{id.slice(0, 8)}</span>
      </footer>

      {editing?.result && (
        <PageEditor
          jobId={id}
          page={editing.key}
          resultPath={editing.result.name}
          pageList={pages
            .filter((p) => p.result)
            .map((p) => ({ key: p.key, name: p.result!.name }))}
          onSwitch={(item) => {
            const pg = pages.find((p) => p.key === item.key);
            if (pg) setEditing(pg);
          }}
          onClose={() => {
            setEditing(null);
            setEditorDismissed(true);
          }}
          onSaved={() => {
            load();
          }}
        />
      )}
    </div>
  );
}

function baseName(name: string): string {
  return name.split('/').pop() || name;
}
function stem(name: string): string {
  return name.replace(/\.[^.]+$/, '');
}
