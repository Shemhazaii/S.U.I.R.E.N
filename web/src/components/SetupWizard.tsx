'use client';

import { useEffect, useMemo, useState } from 'react';
import { CheckCircle2, Cpu, Download, Loader2, Play, Sparkles, Wrench, XCircle } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Progress } from '@/components/ui/progress';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { healthUrl, isDesktop } from '@/lib/api';
import { ModelInfo, startModelDownload } from '@/lib/models';
import { GpuRuntimeStatus, getGpuRuntime, installGpuRuntime } from '@/lib/gpu';
import { useI18n } from '@/lib/i18n';

function fmtGB(bytes: number) {
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.round(bytes / 1e6)} MB`;
}

/**
 * First-run setup checklist: engine ONNX files + one translator GGUF,
 * downloaded sequentially with one click. Once files land, the desktop app
 * starts the engine / llama-server automatically (watcher thread), so the
 * health chips below turn green without a relaunch.
 */
export function SetupWizard({
  models,
  reload,
  onSkip,
}: {
  models: ModelInfo[];
  reload: () => void;
  /** shown as a "later" escape hatch when the wizard gates the dashboard */
  onSkip?: () => void;
}) {
  const { t } = useI18n();
  const engineModels = useMemo(() => models.filter((m) => m.id.startsWith('engine-')), [models]);
  const ggufModels = useMemo(() => models.filter((m) => !m.id.startsWith('engine-')), [models]);

  const anyGguf = ggufModels.some((m) => m.present);
  const [ggufId, setGgufId] = useState<string>('');
  useEffect(() => {
    if (ggufId || ggufModels.length === 0) return;
    const present = ggufModels.find((m) => m.present);
    const preferred =
      present ?? ggufModels.find((m) => m.id === 'hy-mt3-7b-q4') ?? ggufModels[0];
    setGgufId(preferred.id);
  }, [ggufModels, ggufId]);

  const engineMissing = engineModels.filter((m) => !m.present);
  const selected = ggufModels.find((m) => m.id === ggufId);
  const needGguf = !anyGguf && selected && !selected.present;
  const queue = [
    ...engineMissing.map((m) => m.id),
    ...(needGguf && selected ? [selected.id] : []),
  ];

  const [auto, setAuto] = useState(false);
  const [failed, setFailed] = useState<string[]>([]);

  // sequential auto-download: start the next missing model whenever no
  // download is currently in flight
  useEffect(() => {
    if (!auto) return;
    if (models.some((m) => m.download?.status === 'downloading')) return;
    const next = queue.find((id) => !failed.includes(id));
    if (next) void startModelDownload(next);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [auto, models, failed]);

  // poll while the wizard is actionable
  useEffect(() => {
    if (!auto && !models.some((m) => m.download?.status === 'downloading')) return;
    const iv = setInterval(reload, 1500);
    return () => clearInterval(iv);
  }, [auto, models, reload]);

  // health polling: after files are ready the app auto-starts everything
  const [health, setHealth] = useState<{ engine?: boolean; translator?: boolean } | null>(null);
  const filesReady = queue.length === 0;
  useEffect(() => {
    let stop = false;
    async function tick() {
      try {
        const res = await fetch(healthUrl(), { cache: 'no-store' });
        const data = await res.json();
        if (!stop) setHealth(data);
      } catch {
        if (!stop) setHealth(null);
      }
    }
    tick();
    const iv = setInterval(tick, 5000);
    return () => {
      stop = true;
      clearInterval(iv);
    };
  }, []);

  // error states from the service
  const errored = models.filter(
    (m) => m.download?.status === 'error' && queue.includes(m.id),
  );
  useEffect(() => {
    const ids = errored.map((m) => m.id);
    if (ids.length) setFailed((f) => [...new Set([...f, ...ids, ...f])]);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [errored.map((m) => m.id + m.download?.error).join()]);

  // GPU runtime pack (desktop only): lazy-installed CUDA stack, optional.
  const [gpu, setGpu] = useState<GpuRuntimeStatus | null>(null);
  const [gpuBusy, setGpuBusy] = useState(false);
  const [gpuErr, setGpuErr] = useState('');
  useEffect(() => {
    if (!isDesktop) return;
    let alive = true;
    const tick = () => getGpuRuntime().then((s) => alive && setGpu(s)).catch(() => null);
    tick();
    const iv = setInterval(tick, 2000);
    return () => {
      alive = false;
      clearInterval(iv);
    };
  }, []);
  const gpuLive = gpu?.live;
  const gpuInstalling = gpuLive?.status === 'downloading' || gpuLive?.status === 'extracting';

  const queueModels = queue
    .map((id) => models.find((m) => m.id === id))
    .filter(Boolean) as ModelInfo[];
  const totalBytes = queueModels.reduce((s, m) => s + (m.download?.total || m.approxBytes), 0);
  const doneBytes = queueModels.reduce(
    (s, m) => s + (m.download?.status === 'downloading' ? m.download.downloaded : 0),
    0,
  );
  const doneCount =
    engineModels.length - engineMissing.length + (anyGguf || selected?.present ? 1 : 0);
  const totalCount = engineModels.length + (ggufModels.length ? 1 : 0);

  const row = (m: ModelInfo) => {
    const dl = m.download;
    const pct = dl && dl.total > 0 ? Math.min(100, Math.round((dl.downloaded / dl.total) * 100)) : 0;
    return (
      <div key={m.id} className="grid gap-1">
        <div className="flex items-center justify-between gap-2 text-sm">
          <span className="flex items-center gap-1.5 min-w-0 truncate">
            {m.present ? (
              <CheckCircle2 className="size-3.5 shrink-0 text-emerald-500" />
            ) : dl?.status === 'downloading' ? (
              <Loader2 className="size-3.5 shrink-0 animate-spin text-sky-500" />
            ) : dl?.status === 'error' || failed.includes(m.id) ? (
              <XCircle className="size-3.5 shrink-0 text-red-500" />
            ) : (
              <span className="size-3.5 shrink-0 rounded-full border border-muted-foreground/50" />
            )}
            <span className="truncate">{m.label}</span>
          </span>
          <span className="text-xs text-muted-foreground shrink-0">
            {m.present
              ? t('models.present')
              : dl?.status === 'downloading'
                ? `${t('models.downloading')} ${pct}%`
                : fmtGB(m.approxBytes)}
          </span>
        </div>
        {dl?.status === 'downloading' && <Progress value={pct} />}
        {dl?.status === 'error' && dl.error && (
          <p className="text-xs text-red-500 break-all">{dl.error}</p>
        )}
      </div>
    );
  };

  return (
    <div className="rounded-lg border border-primary/40 bg-primary/5 p-4 grid gap-4">
      <div className="flex items-center gap-2 text-sm font-medium">
        <Wrench className="size-4 text-primary" /> {t('wizard.title')}
        <span className="ml-auto text-xs text-muted-foreground font-normal">
          {doneCount}/{totalCount}
        </span>
      </div>
      <p className="text-xs text-muted-foreground -mt-2">{t('wizard.hint')}</p>

      {/* step 1 — engine ONNX */}
      <div className="grid gap-1.5">
        <p className="text-xs font-medium text-muted-foreground">{t('wizard.step1')}</p>
        {engineModels.length === 0 && (
          <p className="text-xs text-muted-foreground">{t('wizard.noCatalog')}</p>
        )}
        {engineModels.map(row)}
      </div>

      {/* step 2 — translator GGUF */}
      <div className="grid gap-1.5">
        <p className="text-xs font-medium text-muted-foreground flex items-center gap-1.5">
          <Sparkles className="size-3.5" /> {t('wizard.step2')}
        </p>
        {ggufModels.length > 0 && (
          <>
            {!anyGguf && (
              <Select value={ggufId} onValueChange={setGgufId} disabled={auto || ggufId === ''}>
                <SelectTrigger className="w-full max-w-sm"><SelectValue /></SelectTrigger>
                <SelectContent>
                  {ggufModels.map((m) => (
                    <SelectItem key={m.id} value={m.id}>
                      {m.label} · {fmtGB(m.approxBytes)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}
            {selected && (anyGguf ? row(selected) : null)}
            {anyGguf && (
              <p className="text-xs text-emerald-600 flex items-center gap-1.5">
                <CheckCircle2 className="size-3.5" /> {t('wizard.mtReady')}
              </p>
            )}
          </>
        )}
        <p className="text-xs text-muted-foreground">{t('wizard.byokalt')}</p>
      </div>

      {/* step 3 — GPU runtime pack (desktop only, optional): the AppImage
          ships CPU-only; CUDA arrives lazily into <app_data>/runtime-libs */}
      {isDesktop && (
        <div className="grid gap-1.5">
          <p className="text-xs font-medium text-muted-foreground flex items-center gap-1.5">
            <Cpu className="size-3.5" /> {t('wizard.gpuStep')}
          </p>
          {gpu?.installed ? (
            <p className="text-xs text-emerald-600 flex items-center gap-1.5">
              <CheckCircle2 className="size-3.5" /> {t('wizard.gpuInstalled')}
            </p>
          ) : (
            <>
              <p className="text-xs text-muted-foreground">{t('wizard.gpuHint')}</p>
              {gpuInstalling ? (
                <div className="grid gap-1">
                  <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
                    <Loader2 className="size-3.5 animate-spin" />
                    {gpuLive?.status === 'extracting' ? t('wizard.gpuExtracting') : t('wizard.gpuDownloading')}
                    {(gpuLive?.total ?? 0) > 0 && (
                      <> · {fmtGB(gpuLive?.downloaded ?? 0)} / {fmtGB(gpuLive?.total ?? 0)}</>
                    )}
                  </span>
                  {(gpuLive?.total ?? 0) > 0 && (
                    <Progress
                      value={Math.min(100, Math.round(((gpuLive?.downloaded ?? 0) / (gpuLive?.total ?? 1)) * 100))}
                    />
                  )}
                </div>
              ) : (
                <div className="flex items-center gap-2 flex-wrap">
                  <Button
                    size="sm"
                    variant="secondary"
                    disabled={gpuBusy}
                    onClick={() => {
                      setGpuBusy(true);
                      setGpuErr('');
                      installGpuRuntime().catch((e: unknown) => {
                        setGpuBusy(false);
                        setGpuErr(e instanceof Error ? e.message : String(e));
                      });
                    }}
                  >
                    <Download className="size-3.5" /> {t('wizard.gpuInstall')}
                  </Button>
                  {gpuLive?.status === 'error' && (
                    <span className="text-xs text-red-500 break-all">
                      {t('wizard.gpuError')}: {gpuLive.error}
                    </span>
                  )}
                  {gpuErr && (
                    <span className="text-xs text-destructive break-all">
                      {t('setup.failedLabel')}
                      {gpuErr}
                    </span>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      )}

      {/* step 4 — status after files land */}
      <div className="grid gap-1.5">
        {/* the engine status IS step 4 (the dots highlight it) — this used to
            read "3 · GPU runtime" while step 3 was the upload page */}
        <p className="text-xs font-medium text-muted-foreground">{t('wizard.step4')}</p>
        {queue.length === 0 ? (
          <>
            <div className="flex flex-wrap items-center gap-3 text-xs">
              <span className="flex items-center gap-1.5">
                <span className={`size-2 rounded-full ${health?.engine ? 'bg-emerald-500' : 'bg-neutral-400'}`} />
                {t('status.engine')}: {health?.engine ? t('status.ok') : t('wizard.waitingStart')}
              </span>
              <span className="flex items-center gap-1.5">
                <span className={`size-2 rounded-full ${health?.translator ? 'bg-emerald-500' : 'bg-neutral-400'}`} />
                {t('status.mt')}: {health?.translator ? t('status.ok') : t('wizard.waitingStart')}
              </span>
            </div>
            {/* files are down but the sidecar isn't answering: name the state
                instead of leaving two grey dots + "waiting to start" */}
            {!health?.engine && (
              <p className="text-xs text-muted-foreground">
                <span className="font-medium text-foreground">{t('setup.engineTitle')}</span> —{' '}
                {t('setup.engineHint')}
              </p>
            )}
          </>
        ) : (
          <p className="text-xs text-muted-foreground">{isDesktop ? t('wizard.autostart') : t('wizard.autostartWeb')}</p>
        )}
      </div>

      {queue.length > 0 && (
        <div className="flex items-center gap-3">
          {!auto ? (
            <Button onClick={() => setAuto(true)}>
              <Play className="size-4" /> {t('wizard.start')}{' '}
              {totalBytes > 0 ? `(${fmtGB(totalBytes)})` : ''}
            </Button>
          ) : (
            <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
              <Loader2 className="size-3.5 animate-spin" /> {t('wizard.running')}
              {totalBytes > 0 && <> · {fmtGB(doneBytes)} / {fmtGB(totalBytes)}</>}
            </span>
          )}
          {(errored.length > 0 || failed.length > 0) && (
            <Button size="sm" variant="outline" onClick={() => { setFailed([]); setAuto(true); }}>
              {t('models.retry')}
            </Button>
          )}
        </div>
      )}

      {onSkip && (
        <div className="flex justify-end border-t pt-3">
          <Button size="sm" variant="ghost" onClick={onSkip}>
            {t('wizard.skip')}
          </Button>
        </div>
      )}
    </div>
  );
}
