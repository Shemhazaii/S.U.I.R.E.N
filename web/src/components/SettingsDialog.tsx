'use client';

import { useEffect, useState } from 'react';
import { Cpu, Languages, Palette, ScanText, Settings, Sparkles, Type } from 'lucide-react';
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from '@/components/ui/dialog';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { Input } from '@/components/ui/input';
import { Button } from '@/components/ui/button';
import { useI18n } from '@/lib/i18n';
import { isDesktop } from '@/lib/api';
import type { ModelInfo } from '@/lib/models';
import { useSystemStats } from '@/lib/models';
import { getEngineGpu, getLlamaModel, setEngineGpu, setLlamaModel } from '@/lib/native';
import { EMPTY_BYOK, loadByok, saveByok, type Byok } from '@/lib/byok';
import { FONTS, loadFontDefault, saveFontDefault } from '@/lib/fonts';
import { savePipeline, type Pipeline } from '@/lib/pipeline';
import { THEMES, applyTheme, loadTheme, saveTheme, type Theme } from '@/lib/themes';

/**
 * App settings, Koharu-style: model picks and pipeline options live here in
 * per-stage cards (Pipeline / Translator), NOT on the main composer form.
 * Pipeline picks persist to localStorage and every submit reads them; the
 * GGUF pick (which translation model llama-server loads) restarts the
 * translator immediately on desktop.
 */
export function SettingsDialog({
  models,
  pipe,
  setPipe,
}: {
  models: ModelInfo[] | null;
  pipe: Pipeline;
  setPipe: (p: Pipeline) => void;
}) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [engineGpu, setEngineGpuState] = useState(false);
  const [font, setFont] = useState('none');
  const [busy, setBusy] = useState(false);
  const [gguf, setGguf] = useState('');
  const [byok, setByok] = useState<Byok>(EMPTY_BYOK);
  const [theme, setTheme] = useState<Theme>('night');

  useEffect(() => {
    setFont(loadFontDefault());
    setTheme(loadTheme());
    setByok(loadByok());
    if (!isDesktop) return;
    // the llama-server sidecar is gone: packaged builds always translate
    // in-engine, so never leave a stale custom_openai default behind
    if (pipe.translator === 'custom_openai') setPipe({ ...pipe, translator: 'local_llama' });
    void getEngineGpu().then(setEngineGpuState).catch(() => {});
    void getLlamaModel().then(setGguf).catch(() => {});
  }, []);

  const hasGguf = !!models?.some((m) => !m.id.startsWith('engine-') && m.present);
  const hasEngineModels = !!models?.some((m) => m.id.startsWith('engine-') && m.present);
  const ggufOptions = (models ?? []).filter((m) => !m.id.startsWith('engine-') && m.present);

  async function pickEngine(next: boolean) {
    if (next === engineGpu || busy) return;
    setBusy(true);
    try {
      await setEngineGpu(next);
      setEngineGpuState(next);
    } catch {
      /* the status dots show the engine coming back up */
    } finally {
      setBusy(false);
    }
  }

  async function pickGguf(filename: string) {
    if (filename === gguf || busy) return;
    setBusy(true);
    try {
      if (isDesktop) await setLlamaModel(filename);
      setGguf(filename);
    } catch {
      /* the translator restarts on its own; the dots show progress */
    } finally {
      setBusy(false);
    }
  }

  function pickTheme(code: Theme) {
    setTheme(code);
    saveTheme(code);
    applyTheme(code); // instant preview, persists across restarts
  }

  function pickFont(code: string) {
    setFont(code);
    saveFontDefault(code);
  }

  function patchByok(part: Partial<Byok>) {
    setByok((v) => {
      const next = { ...v, ...part };
      saveByok(next);
      return next;
    });
  }

  function patchPipe(part: Partial<Pipeline>) {
    const next = { ...pipe, ...part };
    setPipe(next);
    savePipeline(next);
  }

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button variant="ghost" size="icon" className="size-8" aria-label={t('settings.title')}>
          <Settings className="size-4" />
        </Button>
      </DialogTrigger>
      <DialogContent className="max-w-lg max-h-[85vh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle className="text-base flex items-center gap-2">
            <Settings className="size-4 text-muted-foreground" /> {t('settings.title')}
          </DialogTitle>
        </DialogHeader>

        <div className="grid gap-3">
          <div className="rounded-lg border border-border/60 bg-muted/30 p-3 flex items-center justify-between gap-3">
            <div className="min-w-0">
              <div className="text-sm flex items-center gap-1.5">
                <Palette className="size-4 text-muted-foreground" /> {t('settings.theme')}
              </div>
            </div>
            <Select value={theme} onValueChange={(v) => pickTheme(v as Theme)}>
              <SelectTrigger className="w-40 shrink-0"><SelectValue /></SelectTrigger>
              <SelectContent align="end">
                {THEMES.map((x) => (
                  <SelectItem key={x.code} value={x.code}>{t(x.key)}</SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          <div className="rounded-lg border border-border/60 bg-muted/30 p-3 flex items-center justify-between gap-3">
            <div className="min-w-0">
              <div className="text-sm flex items-center gap-1.5">
                <Type className="size-4 text-muted-foreground" /> {t('settings.defaultFont')}
              </div>
              <p className="text-xs text-muted-foreground mt-0.5">{t('settings.defaultFontHint')}</p>
            </div>
            <Select value={font} onValueChange={pickFont}>
              <SelectTrigger className="w-40 shrink-0"><SelectValue /></SelectTrigger>
              <SelectContent align="end">
                {FONTS.map((f) => (
                  <SelectItem key={f.code} value={f.code}>
                    <span style={f.css ? { fontFamily: f.css } : undefined}>
                      {f.label ?? t(f.key!)}
                    </span>
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          <div className="rounded-lg border border-border/60 bg-muted/30 p-3">
            <div className="text-sm mb-0.5 flex items-center gap-1.5">
              <ScanText className="size-4 text-muted-foreground" /> {t('settings.pipeline')}
            </div>
            <p className="text-xs text-muted-foreground mb-2">{t('settings.pipelineHint')}</p>
            <div className="grid gap-2">
              <StepRow
                label={t('form.detector')}
                value={pipe.detector}
                options={[
                  { value: 'auto', label: t('form.detector.auto') },
                  { value: 'rfdetr', label: t('form.detector.rfdetr') },
                ]}
                onPick={(v) => patchPipe({ detector: v })}
              />
              <div className="grid gap-1">
                <label className="flex items-center gap-2 text-xs text-muted-foreground">
                  <input
                    type="checkbox"
                    checked={pipe.onomatopoeia}
                    onChange={(e) => patchPipe({ onomatopoeia: e.target.checked })}
                  />
                  {t('settings.onomatopoeia')}
                </label>
                <p className="text-[11px] text-muted-foreground">{t('settings.onomatopoeiaHint')}</p>
                {pipe.onomatopoeia && (
                  <div className="flex items-center gap-2 pl-6 pt-0.5">
                    <input
                      type="number"
                      min={0.05}
                      max={0.95}
                      step={0.05}
                      value={pipe.onomatopoeiaThreshold}
                      onChange={(e) => patchPipe({ onomatopoeiaThreshold: e.target.value })}
                      placeholder={t('settings.onomatopoeiaDefault')}
                      className="w-24 rounded-md border border-input bg-transparent px-2 py-1 text-xs shadow-xs outline-none focus-visible:border-ring focus-visible:ring-ring/50 focus-visible:ring-[3px]"
                    />
                    <span className="text-[11px] text-muted-foreground">{t('settings.onomatopoeiaThreshold')}</span>
                  </div>
                )}
                {pipe.onomatopoeia && (
                  <div className="grid gap-1 pl-6 pt-1">
                    <label className="flex items-center gap-2 text-xs text-muted-foreground">
                      <input
                        type="checkbox"
                        checked={pipe.onomatopoeiaStyle}
                        onChange={(e) => patchPipe({ onomatopoeiaStyle: e.target.checked })}
                      />
                      {t('settings.onomatopoeiaStyle')}
                    </label>
                    <p className="text-[11px] text-muted-foreground">{t('settings.onomatopoeiaStyleHint')}</p>
                  </div>
                )}
              </div>
              <StepRow
                label={t('form.ocr')}
                value={pipe.ocr}
                options={[
                  { value: 'auto', label: t('form.ocr.auto') },
                  { value: 'mangaocr', label: t('form.ocr.manga') },
                  { value: 'baberu', label: t('form.ocr.baberu') },
                  { value: 'hayai', label: t('form.ocr.hayai') },
                  { value: 'tesseract', label: t('form.ocr.tesseract') },
                  { value: 'master', label: t('form.ocr.master') },
                ]}
                onPick={(v) => patchPipe({ ocr: v })}
              />
              <StepRow
                label={t('form.inpainter')}
                value={pipe.inpainter}
                options={[
                  { value: 'lama', label: t('form.inpainter.lama') },
                  { value: 'diffusion', label: t('form.inpainter.diffusion') },
                  { value: 'diffusion_uncensored', label: t('form.inpainter.diffusionUncensored') },
                ]}
                onPick={(v) => patchPipe({ inpainter: v })}
              />
              {pipe.inpainter.startsWith('diffusion') && (
                <div className="grid gap-1">
                  <span className="text-xs text-muted-foreground">{t('form.inpaintPrompt')}</span>
                  <textarea
                    value={pipe.inpaintPrompt}
                    onChange={(e) => patchPipe({ inpaintPrompt: e.target.value })}
                    rows={2}
                    placeholder={t('form.inpaintPrompt.ph')}
                    className="w-full rounded-md border border-input bg-transparent px-3 py-2 text-sm shadow-xs outline-none focus-visible:border-ring focus-visible:ring-ring/50 focus-visible:ring-[3px]"
                  />
                  <p className="text-[11px] text-muted-foreground">{t('settings.inpaintPromptHint')}</p>
                </div>
              )}
              <label className="flex items-center gap-2 text-xs text-muted-foreground pt-1 border-t border-border/40">
                <input
                  type="checkbox"
                  checked={pipe.decensor}
                  onChange={(e) => patchPipe({ decensor: e.target.checked })}
                />
                {t('settings.decensor')}
              </label>
              {pipe.decensor && (
                <div className="grid gap-1 pl-6 pt-1">
                  <p className="text-[11px] text-muted-foreground">{t('settings.decensorHint')}</p>
                  <StepRow
                    label={t('settings.decensorBackend')}
                    value={pipe.decensorBackend}
                    options={[
                      { value: 'qwen_edit', label: t('settings.decensorBackend.qwen') },
                      { value: 'flux2_klein', label: t('settings.decensorBackend.flux') },
                    ]}
                    onPick={(v) => patchPipe({ decensorBackend: v })}
                  />
                  <p className="text-[11px] text-muted-foreground">{t('settings.decensorBackendHint')}</p>
                  <label className="flex items-center gap-2 text-xs text-muted-foreground">
                    <input
                      type="checkbox"
                      checked={pipe.decensorSeg}
                      onChange={(e) => patchPipe({ decensorSeg: e.target.checked })}
                    />
                    {t('settings.decensorSeg')}
                  </label>
                  {pipe.decensorSeg && (
                    <div className="grid gap-1 pl-4">
                      <p className="text-[11px] text-muted-foreground">{t('settings.decensorSegHint')}</p>
                      <span className="text-xs text-muted-foreground">{t('settings.decensorSegThr')}</span>
                      <input
                        type="number"
                        min={0.05}
                        max={0.95}
                        step={0.05}
                        value={pipe.decensorSegThreshold}
                        onChange={(e) => patchPipe({ decensorSegThreshold: e.target.value })}
                        placeholder="0.35"
                        className="w-24 rounded-md border border-input bg-transparent px-2 py-1 text-sm shadow-xs outline-none focus-visible:border-ring focus-visible:ring-ring/50 focus-visible:ring-[3px]"
                      />
                      <label className="flex items-center gap-2 text-xs text-muted-foreground">
                        <input
                          type="checkbox"
                          checked={pipe.decensorMosaic}
                          onChange={(e) => patchPipe({ decensorMosaic: e.target.checked })}
                        />
                        {t('settings.decensorMosaic')}
                      </label>
                      <p className="text-[11px] text-muted-foreground">{t('settings.decensorMosaicHint')}</p>
                    </div>
                  )}
                  <span className="text-xs text-muted-foreground">{t('settings.decensorPrompt')}</span>
                  <textarea
                    value={pipe.decensorPrompt}
                    onChange={(e) => patchPipe({ decensorPrompt: e.target.value })}
                    rows={2}
                    placeholder={t('settings.decensorPrompt.ph')}
                    className="w-full rounded-md border border-input bg-transparent px-3 py-2 text-sm shadow-xs outline-none focus-visible:border-ring focus-visible:ring-ring/50 focus-visible:ring-[3px]"
                  />
                  <span className="text-xs text-muted-foreground">{t('settings.decensorWhitePrompt')}</span>
                  <textarea
                    value={pipe.decensorWhitePrompt}
                    onChange={(e) => patchPipe({ decensorWhitePrompt: e.target.value })}
                    rows={2}
                    placeholder={t('settings.decensorWhitePrompt.ph')}
                    className="w-full rounded-md border border-input bg-transparent px-3 py-2 text-sm shadow-xs outline-none focus-visible:border-ring focus-visible:ring-ring/50 focus-visible:ring-[3px]"
                  />
                  <p className="text-[11px] text-muted-foreground">{t('settings.decensorWhitePromptHint')}</p>
                  <span className="text-xs text-muted-foreground">{t('settings.decensorBarGroup')}</span>
                  <input
                    type="number"
                    min={0}
                    max={256}
                    step={8}
                    value={pipe.decensorBarGroup}
                    onChange={(e) => patchPipe({ decensorBarGroup: e.target.value })}
                    placeholder="32"
                    className="w-24 rounded-md border border-input bg-transparent px-2 py-1 text-sm shadow-xs outline-none focus-visible:border-ring focus-visible:ring-ring/50 focus-visible:ring-[3px]"
                  />
                  <p className="text-[11px] text-muted-foreground">{t('settings.decensorBarGroupHint')}</p>
                </div>
              )}
              <div className="grid gap-1 pt-1 border-t border-border/40">
                <span className="text-xs text-muted-foreground">{t('form.injectPrompt')}</span>
                <textarea
                  value={pipe.injectPrompt}
                  onChange={(e) => patchPipe({ injectPrompt: e.target.value })}
                  rows={2}
                  placeholder={t('form.injectPrompt.ph')}
                  className="w-full rounded-md border border-input bg-transparent px-3 py-2 text-sm shadow-xs outline-none focus-visible:border-ring focus-visible:ring-[3px]"
                />
                {/(remove|hapus)[\s\S]{0,40}(text|teks)|speech bubble|balon (omong|bicara)/i.test(
                  pipe.injectPrompt
                ) && (
                  <p className="text-[11px] text-amber-600">{t('settings.injectPromptWarn')}</p>
                )}
              </div>
              <label className="flex items-center gap-2 text-xs text-muted-foreground pt-1 border-t border-border/40">
                <input
                  type="checkbox"
                  checked={pipe.proofread}
                  onChange={(e) => patchPipe({ proofread: e.target.checked })}
                />
                {t('form.proofread')}
              </label>
            </div>
          </div>

          <div className="rounded-lg border border-border/60 bg-muted/30 p-3">
            <div className="text-sm mb-1 flex items-center gap-1.5">
              <Sparkles className="size-4 text-muted-foreground" /> {t('settings.translator')}
            </div>
            <div className="grid gap-2">
              {isDesktop && hasGguf && (
                <StepRow
                  label={t('settings.step.gguf')}
                  value={gguf}
                  busy={busy}
                  options={[
                    { value: '', label: t('settings.model.auto') },
                    ...ggufOptions.map((m) => ({ value: m.filename, label: m.label })),
                  ]}
                  onPick={(v) => void pickGguf(v)}
                />
              )}
              <div className="text-xs text-muted-foreground pt-1 border-t border-border/40">{t('settings.byok')}</div>
              <p className="text-xs text-muted-foreground">{t('settings.byokHint')}</p>
              <Input
                placeholder={t('form.byok.base')}
                value={byok.apiBase}
                onChange={(e) => patchByok({ apiBase: e.target.value })}
              />
              <Input
                type="password"
                placeholder={t('form.byok.key')}
                value={byok.apiKey}
                onChange={(e) => patchByok({ apiKey: e.target.value })}
              />
              <Input
                placeholder={t('form.byok.model')}
                value={byok.model}
                onChange={(e) => patchByok({ model: e.target.value })}
              />
            </div>
          </div>

          {isDesktop && hasEngineModels && (
            <ToggleRow
              icon={<Cpu className="size-4 text-muted-foreground" />}
              title={t('engine.device')}
              hint={t('engine.deviceHint')}
              options={[
                { on: false, label: t('model.cpu') },
                { on: true, label: t('model.gpu') },
              ]}
              value={engineGpu}
              busy={busy}
              onPick={(v) => void pickEngine(v)}
            />
          )}

          {models && <MemCard models={models} gguf={gguf} engineGpu={engineGpu} />}
        </div>
      </DialogContent>
    </Dialog>
  );
}

/**
 * Predicted RAM/VRAM footprint of the currently configured model set vs the
 * live host capacity. Estimates come from the service (weights + measured
 * runtime overhead per model kind); the host picture comes from /system/stats.
 */
function MemCard({
  models,
  gguf,
  engineGpu,
}: {
  models: ModelInfo[];
  gguf: string;
  engineGpu: boolean;
}) {
  const { t } = useI18n();
  const stats = useSystemStats();
  const present = models.filter((m) => m.present);
  // engine ONNX modules run whenever a job does; they share one device
  const engine = present.filter((m) => m.id.startsWith('engine-'));
  // the active translation model: explicit pick, else the heaviest default
  const llms = present.filter((m) => !m.id.startsWith('engine-'));
  const llm = llms.find((m) => m.filename === gguf) ?? llms[0];

  let ram = 0;
  let vram = 0;
  let offloaded = 0;
  const gpu = stats?.gpus?.[0];
  for (const m of engine) {
    if (engineGpu) vram += m.estVramMb ?? 0;
    else ram += (m.estRamMb ?? 0) + (m.estVramMb ?? 0);
  }
  if (llm) {
    // the in-engine translator parks what FITS on the GPU during the
    // translate stage (and frees it for the other stages); llama loads the
    // whole GGUF into system RAM and offloads layers upward until VRAM runs
    // out (900 MB margin) — the remainder stays in RAM, so the RAM bar must
    // count it too, not just the VRAM bar
    const mb = llm.estVramMb ?? 0;
    if (gpu && gpu.totalMb > 0) {
      const fits = Math.max(0, gpu.freeMb - vram - 900);
      const onGpu = Math.min(mb, fits);
      vram += onGpu;
      offloaded = mb - onGpu;
      if (offloaded > 0) ram += offloaded;
    } else {
      vram += mb;
    }
  }

  const fmt = (mb: number) => (mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${Math.round(mb)} MB`);
  const Bar = ({
    label,
    used,
    total,
    free,
  }: {
    label: string;
    used: number;
    total: number;
    free: number;
  }) => {
    const pct = Math.min(100, (used / Math.max(total, 1)) * 100);
    const over = used > free;
    return (
      <div className="grid gap-1">
        <div className="flex justify-between text-xs text-muted-foreground">
          <span>{label}</span>
          <span>
            ≈{fmt(used)} / {fmt(total)} · {t('settings.memFree')} {fmt(free)}
          </span>
        </div>
        <div className="relative h-2 rounded-full bg-muted/60 overflow-hidden">
          <div
            className={`absolute inset-y-0 left-0 rounded-full transition-all ${over ? 'bg-red-500/70' : 'bg-emerald-500/70'}`}
            style={{ width: `${pct}%` }}
          />
          <div
            className="absolute inset-y-0 w-px bg-foreground/40"
            style={{ left: `${Math.min(100, (free / Math.max(total, 1)) * 100)}%` }}
          />
        </div>
      </div>
    );
  };

  return (
    <div className="rounded-lg border border-border/60 bg-muted/30 p-3 grid gap-2">
      <div className="text-sm mb-0.5 flex items-center gap-1.5">
        <Cpu className="size-4 text-muted-foreground" /> {t('settings.memTitle')}
      </div>
      <p className="text-xs text-muted-foreground">{t('settings.memHint')}</p>
      {stats ? (
        <>
          <Bar label={t('settings.memRam')} used={ram} total={stats.ram.totalMb} free={stats.ram.freeMb} />
          {gpu && gpu.totalMb > 0 && (
            <Bar label={`VRAM · ${gpu.name}`} used={vram} total={gpu.totalMb} free={gpu.freeMb} />
          )}
          {offloaded > 0 && (
            <div className="text-[11px] text-muted-foreground">
              {t('settings.memOffload').replace('{mb}', fmt(offloaded))}
            </div>
          )}
          <div className={`text-xs ${ram > (stats.ram?.freeMb ?? 0) || (gpu && vram > gpu.freeMb) ? 'text-red-500' : 'text-emerald-600 dark:text-emerald-400'}`}>
            {(ram > (stats.ram?.freeMb ?? 0) || (gpu && vram > gpu.freeMb))
              ? t('settings.memOver')
              : t('settings.memFit')}
          </div>
        </>
      ) : (
        <div className="text-xs text-muted-foreground">{t('settings.memUnavailable')}</div>
      )}
    </div>
  );
}

function StepRow({
  label,
  value,
  options,
  busy,
  onPick,
}: {
  label: string;
  value: string;
  options: { value: string; label: string }[];
  busy?: boolean;
  onPick?: (v: string) => void;
}) {
  const noop = () => {};
  return (
    <div className="flex items-center justify-between gap-3">
      <span className="text-xs text-muted-foreground min-w-0">{label}</span>
      <Select value={value} onValueChange={onPick ?? noop} disabled={!!busy}>
        <SelectTrigger className="w-44 shrink-0 h-8 text-xs"><SelectValue /></SelectTrigger>
        <SelectContent align="end">
          {options.map((o) => (
            <SelectItem key={o.value} value={o.value}>
              <span className="text-xs">{o.label}</span>
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  );
}

function ToggleRow({
  icon,
  title,
  hint,
  options,
  value,
  busy,
  onPick,
}: {
  icon: React.ReactNode;
  title: string;
  hint: string;
  options: { on: boolean; label: string }[];
  value: boolean;
  busy: boolean;
  onPick: (v: boolean) => void;
}) {
  return (
    <div className="rounded-lg border border-border/60 bg-muted/30 p-3 flex items-center justify-between gap-3">
      <div className="min-w-0">
        <div className="text-sm flex items-center gap-1.5">{icon} {title}</div>
        <p className="text-xs text-muted-foreground mt-0.5">{hint}</p>
      </div>
      <div className={`flex gap-0.5 rounded-md border p-0.5 shrink-0 ${busy ? 'opacity-60' : ''}`}>
        {options.map((o) => (
          <button
            key={o.label}
            type="button"
            disabled={busy}
            onClick={() => onPick(o.on)}
            className={`px-3 py-1 rounded text-xs transition-colors ${
              value === o.on ? 'bg-accent text-foreground' : 'text-muted-foreground hover:text-foreground'
            }`}
          >
            {o.label}
          </button>
        ))}
      </div>
    </div>
  );
}
