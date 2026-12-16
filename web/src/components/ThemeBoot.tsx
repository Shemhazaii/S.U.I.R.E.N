'use client';

import { useLayoutEffect } from 'react';
import { applyTheme, loadTheme } from '@/lib/themes';

// Belt-and-braces: the inline pre-paint script in layout.tsx doesn't always
// run in the packaged WebKitGTK webview, which left every launch stuck on the
// build-time default (data-theme=night + .dark) even though the saved theme
// persisted fine in localStorage. Re-apply it at mount, before first paint.
export function ThemeBoot() {
  useLayoutEffect(() => {
    applyTheme(loadTheme());
  }, []);
  return null;
}
