'use client';

// Shared treatment for EXPERIMENTAL features (colouring subsystem).
//
// One badge + one caution line, imported by every surface that touches
// colouring, so the wording stays identical instead of drifting per file.
// Colours follow the amber precedent already used by the status badges
// (TagsEditDialog, job status pills) rather than inventing a new palette.

import { useEffect, useState } from 'react';
import { FlaskConical } from 'lucide-react';

import { useI18n } from '@/lib/i18n';
import { experimentalHidden, subscribeExperimentalHidden } from '@/lib/experimental';

export function useExperimentalHidden(): boolean {
  const [hidden, setHidden] = useState<boolean | null>(null);
  useEffect(() => {
    setHidden(experimentalHidden());
    return subscribeExperimentalHidden(() => setHidden(experimentalHidden()));
  }, []);
  // null = first paint, before localStorage was read. Treat unknown as
  // "visible" (the shipped default) so the pre-rendered HTML and the first
  // client paint agree; only people who switched the feature off see it drop
  // out one frame later, which is cheaper than the editor toolbar flickering
  // for everybody else.
  return hidden === true;
}

export function ExperimentalBadge({ className = '' }: { className?: string }) {
  const { t } = useI18n();
  return (
    <span
      title={t('exp.title')}
      className={`inline-flex items-center gap-1 rounded-full border border-amber-500/40 bg-amber-500/10 px-1.5 py-0.5 text-[10px] font-medium whitespace-nowrap text-amber-700 dark:text-amber-400 ${className}`}
    >
      <FlaskConical className="size-3" />
      {t('exp.badge')}
    </span>
  );
}

export function ExperimentalNote({ className = '' }: { className?: string }) {
  const { t } = useI18n();
  return <p className={`text-[10px] leading-snug text-muted-foreground ${className}`}>{t('exp.note')}</p>;
}
