import type { TKey } from './i18n';

/**
 * Lettering font choices. `code` is what the engine matches against the
 * family name inside the TTFs (desktop/src-tauri/fonts/, mirrored into
 * ENGINE_ROOT/fonts at startup). OFL families come from Google Fonts;
 * 'Anime Ace v05' and 'Comic Shanns' ship under their own free terms.
 */
export type FontChoice = {
  code: string;
  key?: TKey;
  label?: string;
  css?: string;
};

export const FONTS: FontChoice[] = [
  { code: 'none', key: 'form.font.default' },
  { code: 'Anime Ace v05', key: 'form.font.manga', css: '"Anime Ace v05", sans-serif' },
  { code: 'Anime Ace v3', label: 'Anime Ace v3', css: '"Anime Ace v3", sans-serif' },
  { code: 'Comic Shanns Regular', key: 'form.font.western', css: '"Comic Shanns", sans-serif' },
  { code: 'Bangers', label: 'Bangers', css: '"Bangers", sans-serif' },
  { code: 'Passion One', label: 'Passion One', css: '"Passion One", sans-serif' },
  { code: 'Graduate', label: 'Graduate', css: '"Graduate", sans-serif' },
  { code: 'Comic Neue', label: 'Comic Neue', css: '"Comic Neue", sans-serif' },
  { code: 'Patrick Hand', label: 'Patrick Hand', css: '"Patrick Hand", sans-serif' },
  { code: 'Kalam', label: 'Kalam', css: '"Kalam", sans-serif' },
];

export const FONT_DEFAULT_KEY = 'suiren.fontDefault';

export function loadFontDefault(): string {
  try {
    return localStorage.getItem(FONT_DEFAULT_KEY) || 'none';
  } catch {
    return 'none';
  }
}

export function saveFontDefault(code: string): void {
  try {
    localStorage.setItem(FONT_DEFAULT_KEY, code);
  } catch {
    /* private mode etc. — default stays in-memory only */
  }
}
