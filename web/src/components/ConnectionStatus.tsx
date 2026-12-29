'use client';

import { useEffect, useState } from 'react';
import { useI18n } from '@/lib/i18n';
import { cn } from "cn";
import { healthUrl } from '@/lib/api';

interface Health {
  api: boolean;
  engine: boolean;
  translator: boolean;
}

export function ConnectionStatus() {
  const { t } = useI18n();
  const [h, setH] = useState<Health | null>(null);

  useEffect(() => {
    let stop = false;
    async function tick() {
      try {
        const res = await fetch(healthUrl(), { cache: 'no-store' });
        const data = await res.json();
        if (!stop) setH(data);
      } catch {
        if (!stop) setH({ api: false, engine: false, translator: false });
      }
    }
    tick();
    const timer = setInterval(tick, 10000);
    return () => {
      stop = true;
      clearInterval(timer);
    };
  }, []);

  const items: { on: boolean | undefined; label: string }[] = [
    { on: h?.api, label: t('status.api') },
    { on: h?.engine, label: t('status.engine') },
    { on: h?.translator, label: t('status.mt') },
  ];

  return (
    <div className="flex items-center gap-2" role="status" aria-live="polite" aria-label={t('conn.aria')}>
      {items.map((it) => (
        <span
          key={it.label}
          className="flex items-center gap-1 text-xs text-muted-foreground"
          title={`${it.label}: ${it.on === undefined ? '…' : it.on ? t('status.ok') : t('status.down')}`}
        >
          <span
            className={cn(
              'size-2 rounded-full',
              it.on === undefined
                ? 'bg-neutral-500'
                : it.on
                  ? 'bg-emerald-500'
                  : 'bg-red-500 animate-pulse'
            )}
          />
          <span className="hidden sm:inline">{it.label}</span>
        </span>
      ))}
    </div>
  );
}
