'use client';

import { Button } from '@/components/ui/button';
import { Globe } from 'lucide-react';
import { useI18n } from '@/lib/i18n';

export function LangToggle() {
  const { t, toggle } = useI18n();
  return (
    <Button type="button" variant="outline" size="sm" onClick={toggle} title="Ganti bahasa / Switch language">
      <Globe className="size-4" /> {t('nav.lang')}
    </Button>
  );
}
