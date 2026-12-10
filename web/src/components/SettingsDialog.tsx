'use client';

import { useEffect, useState } from 'react';
import { Cpu, Languages, Settings, Type } from 'lucide-react';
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
import { Button } from '@/components/ui/button';
import { useI18n } from '@/lib/i18n';
import { isDesktop } from '@/lib/api';
import type { ModelInfo } from '@/lib/models';
import { getEngineGpu, getLlamaCpu, setEngineGpu, setLlamaCpu } from '@/lib/native';
import { FONTS, FONT_DEFAULT_KEY, loadFontDefault, saveFontDefault } from '@/lib/fonts';

/**
 * App settings: inference devices (desktop only) + the default lettering
 * font for new jobs. The font default lives in localStorage and seeds the
 * composer's font picker.
 */
export function SettingsDialog({ models }: { models: ModelInfo[] | null }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [llamaCpu, setLlamaCpuState] = useState(false);
  const [engineGpu, setEngineGpuState] = useState(false);
  const [font, setFont] = useState('none');
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    setFont(loadFontDefault());
    if (!isDesktop) return;
    void getLlamaCpu().then(setLlamaCpuState).catch(() => {});
    void getEngineGpu().then(setEngineGpuState).catch(() => {});
  }, []);

  const hasGguf = !!models?.some((m) => !m.id.startsWith('engine-') && m.present);
  const hasEngineModels = !!models?.some((m) => m.id.startsWith('engine-') && m.present);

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

  function pickFont(code: string) {
    setFont(code);
    saveFontDefault(code);
  }

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button variant="ghost" size="icon" className="size-8" aria-label={t('settings.title')}>
          <Settings className="size-4" />
        </Button>
      </DialogTrigger>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle className="text-base flex items-center gap-2">
            <Settings className="size-4 text-muted-foreground" /> {t('settings.title')}
          </DialogTitle>
        </DialogHeader>

        <div className="grid gap-4">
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
