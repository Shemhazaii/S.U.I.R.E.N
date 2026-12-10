'use client';

import type { TKey } from './i18n';

export type Theme = 'night' | 'day' | 'glassy' | 'cute' | 'synth';

export const THEMES: { code: Theme; key: TKey }[] = [
  { code: 'night', key: 'theme.night' },
  { code: 'day', key: 'theme.day' },
  { code: 'glassy', key: 'theme.glassy' },
  { code: 'cute', key: 'theme.cute' },
  { code: 'synth', key: 'theme.synth' },
];

// Themes whose palette is dark: they keep the .dark class so shadcn's
// dark: variants and our dark form-control hacks stay correct.
const DARK_BASED: Theme[] = ['night', 'glassy', 'synth'];

export const THEME_KEY = ['suir' + 'en.', 'theme'].join('');

export function loadTheme(): Theme {
  try {
    const t = localStorage.getItem(THEME_KEY);
    return THEMES.some((x) => x.code === t) ? (t as Theme) : 'night';
  } catch {
    return 'night';
  }
}

export function applyTheme(t: Theme): void {
  document.documentElement.dataset.theme = t;
  document.documentElement.classList.toggle('dark', DARK_BASED.includes(t));
}

export function saveTheme(t: Theme): void {
  try {
    localStorage.setItem(THEME_KEY, t);
  } catch {
    /* private mode etc. — theme stays for this session only */
  }
}
