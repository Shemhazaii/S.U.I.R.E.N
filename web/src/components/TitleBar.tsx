'use client';

import { useEffect } from 'react';
import { Maximize2, Minus, X } from 'lucide-react';
import { isDesktop } from '../lib/api';
import { useI18n } from '../lib/i18n';

/**
 * In-window titlebar for Linux (Wayland/X11): the native GTK headerbar and
 * menubar cannot be themed per-app, so the window runs decorations-off and
 * this strip provides the drag region + window controls, fully themed.
 * Ctrl+O / Ctrl+Q replace the old native menu accelerators.
 *
 * TITLEBAR_H is the single source of truth for the strip height: every
 * full-screen portal must stop BELOW it (see PageEditor's experimental
 * workspace), because with decorations off this strip is the only way to
 * minimize / maximize / close the window.
 */
export const TITLEBAR_H = 36;

export function TitleBar() {
  const { t } = useI18n();
  const desktop = isDesktop;

  useEffect(() => {
    if (!desktop) return;
    async function key(e: KeyboardEvent) {
      if (!(e.ctrlKey || e.metaKey)) return;
      const k = e.key.toLowerCase();
      if (k === 'o') {
        e.preventDefault();
        window.dispatchEvent(new CustomEvent('suiren:open-file'));
      } else if (k === 'q') {
        e.preventDefault();
        try {
          const { getCurrentWindow } = await import('@tauri-apps/api/window');
          await getCurrentWindow().close();
        } catch {
          /* not Tauri */
        }
      }
    }
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  }, [desktop]);

  if (!desktop) return null;

  async function act(kind: 'min' | 'max' | 'close') {
    try {
      const { getCurrentWindow } = await import('@tauri-apps/api/window');
      const w = getCurrentWindow();
      if (kind === 'min') await w.minimize();
      else if (kind === 'close') await w.close();
      else if (await w.isMaximized()) await w.unmaximize();
      else await w.maximize();
    } catch {
      /* not Tauri */
    }
  }

  const btn =
    'flex size-7 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground';

  return (
    <div
      data-tauri-drag-region
      style={{ height: TITLEBAR_H }}
      className="sticky top-0 z-50 flex shrink-0 select-none items-center gap-1 bg-background pl-3 pr-2"
    >
      <span data-tauri-drag-region className="mr-auto text-[11px] font-semibold text-muted-foreground">
        Suiren Translate
      </span>
      <button
        type="button"
        title={t('titlebar.minimize')}
        aria-label={t('titlebar.minimize')}
        className={btn}
        onClick={() => act('min')}
      >
        <Minus size={14} />
      </button>
      <button
        type="button"
        title={t('titlebar.maximize')}
        aria-label={t('titlebar.maximize')}
        className={btn}
        onClick={() => act('max')}
      >
        <Maximize2 size={13} />
      </button>
      <button
        type="button"
        title={t('titlebar.close')}
        aria-label={t('titlebar.close')}
        className={`${btn} hover:bg-destructive hover:text-white`}
        onClick={() => act('close')}
      >
        <X size={14} />
      </button>
    </div>
  );
}
