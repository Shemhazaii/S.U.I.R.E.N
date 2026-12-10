'use client';

import { useEffect, useState } from 'react';
import { Bot, Cpu, Languages, Palette, Settings, Type } from 'lucide-react';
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
import {
  getEngineGpu,
  getLlamaCpu,
  getLlamaModel,
  setEngineGpu,
  setLlamaCpu,
  setLlamaModel,
} from '@/lib/native';
import { EMPTY_BYOK, loadByok, saveByok, type Byok } from '@/lib/byok';
import { FONTS, loadFontDefault, saveFontDefault } from '@/lib/fonts';
import { THEMES, applyTheme, loadTheme, saveTheme, type Theme } from '@/lib/themes';

/**
 * App settings: default lettering font, per-step model picks, BYOK endpoint
 * and the inference-device toggles (desktop only). The engine steps currently
 * ship exactly one ONNX model each — the dropdowns exist so swapping in
 * alternatives later is a settings change, not a code change. The GGUF pick
 * (which translation model llama-server loads) restarts the translator
 * immediately on desktop.
 */
export function SettingsDialog({ models }: { models: ModelInfo[] | null }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [llamaCpu, setLlamaCpuState] = useState(false);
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
    void getLlamaCpu().then(setLlamaCpuState).catch(() => {});
    void getEngineGpu().then(setEngineGpuState).catch(() => {});
    void getLlamaModel().then(setGguf).catch(() => {});
  }, []);

  const hasGguf = !!models?.some((m) => !m.id.startsWith('engine-') && m.present);
  const hasEngineModels = !!models?.some((m) => m.id.startsWith('engine-') && m.present);
  const ggufOptions = (models ?? []).filter((m) => !m.id.startsWith('engine-') && m.present);

  async function pickLlama(next: boolean) {
    if (next === llamaCpu || busy) return;
    setBusy(true);
    try {
      await setLlamaCpu(next);
      setLlamaCpuState(next);
    } catch {
      /* the status dots show the translator coming back up */
    } finally {
      setBusy(false);
    }
  }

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

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button variant="ghost" size="icon" className="size-8" aria-label={t('settings.title')}>
          <Settings className="size-4" />
        </Button>
      </DialogTrigger>
      <DialogContent className="max-w-md max-h-[85vh] overflow-y-auto">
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
            <div className="text-sm mb-2 flex items-center gap-1.5">
              <Bot className="size-4 text-muted-foreground" /> {t('settings.steps')}
            </div>
            <div className="grid gap-2">
              <StepRow
                label={t('settings.step.detector')}
                value="DBNet"
                options={[{ value: 'DBNet', label: 'DBNet' }]}
              />
              <StepRow
                label={t('settings.step.ocr')}
                value="MangaOcr"
                options={[{ value: 'MangaOcr', label: t('settings.model.mangaOcr') }]}
              />
              <StepRow
                label={t('settings.step.inpaint')}
                value="LamaAot"
                options={[{ value: 'LamaAot', label: 'Lama AOT' }]}
              />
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
              <StepRow
                label={t('settings.step.proofread')}
                value="same"
                options={[{ value: 'same', label: t('settings.model.proofreadSame') }]}
              />
              <StepRow
                label={t('settings.step.render')}
                value="Png"
                options={[{ value: 'Png', label: 'PNG' }]}
              />
            </div>
          </div>

          <div className="rounded-lg border border-border/60 bg-muted/30 p-3">
            <div className="text-sm mb-1">{t('settings.byok')}</div>
            <p className="text-xs text-muted-foreground mb-2">{t('settings.byokHint')}</p>
            <div className="grid gap-2">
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

          {isDesktop && hasGguf && (
            <ToggleRow
              icon={<Languages className="size-4 text-muted-foreground" />}
              title={t('model.device')}
              hint={t('model.deviceHint')}
              options={[
                { on: false, label: t('model.gpu') },
                { on: true, label: t('model.cpu') },
              ]}
              value={llamaCpu}
              busy={busy}
              onPick={(v) => void pickLlama(v)}
            />
          )}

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
        </div>
      </DialogContent>
    </Dialog>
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
