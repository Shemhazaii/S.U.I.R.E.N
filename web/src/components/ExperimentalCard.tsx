'use client';

// Settings card for the "hide experimental features" switch
// (web/src/lib/experimental.ts). Kept as its own component so the visibility
// gate has exactly one control surface.
import { FlaskConical } from 'lucide-react';

import { useI18n } from '@/lib/i18n';
import { setExperimentalHidden } from '@/lib/experimental';
import { ExperimentalBadge, useExperimentalHidden } from '@/components/ui/experimental';

export function ExperimentalCard() {
  const { t } = useI18n();
  const hidden = useExperimentalHidden();

  return (
    <div className="rounded-lg border border-border/60 bg-muted/30 p-3">
      <div className="text-sm mb-0.5 flex items-center gap-1.5">
        <FlaskConical className="size-4 text-muted-foreground" /> {t('settings.experimentalCard')}
        <ExperimentalBadge />
      </div>
      <label className="flex items-center gap-2 text-xs text-muted-foreground">
        <input
          type="checkbox"
          checked={hidden}
          onChange={(e) => setExperimentalHidden(e.target.checked)}
        />
        {t('settings.experimentalHide')}
      </label>
      <p className="mt-1.5 text-[11px] text-muted-foreground">{t('settings.experimentalHint')}</p>
    </div>
  );
}
