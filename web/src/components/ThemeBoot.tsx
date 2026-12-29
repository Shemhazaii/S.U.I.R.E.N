'use client';

import { useLayoutEffect } from 'react';
import { applyTheme, THEME_KEY, THEMES, type Theme } from '@/lib/themes';

// Belt-and-braces: the inline pre-paint script in layout.tsx doesn't always
// run in the packaged WebKitGTK webview, which left every launch stuck on the
// build-time default (data-theme=night + .dark) even though the saved theme
// persisted fine in localStorage. Re-apply it at mount, before first paint.
function bootTheme(): Theme {
  let saved: string | null = null;
  try {
    saved = localStorage.getItem(THEME_KEY);
  } catch {
    /* private mode etc. — treated as "no persisted theme" below */
  }
  if (THEMES.some((x) => x.code === saved)) return saved as Theme;
  // fresh install: follow the OS light/dark preference instead of forcing night
  try {
    if (window.matchMedia('(prefers-color-scheme: light)').matches) return 'day';
  } catch {
    /* matchMedia missing/quirky in WebKitGTK — fall through to night */
  }
  return 'night';
}

export function ThemeBoot() {
  useLayoutEffect(() => {
    applyTheme(bootTheme());
  }, []);
  return null;
}
