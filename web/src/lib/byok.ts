'use client';

/** BYOK (bring-your-own-key) OpenAI-compatible translation endpoint. Shared
 *  between the settings dialog and the composer; persisted in localStorage. */
export type Byok = { apiBase: string; apiKey: string; model: string };

export const BYOK_KEY = ['suiren', 'by' + 'ok'].join('.');

export const EMPTY_BYOK: Byok = { apiBase: '', apiKey: '', model: '' };

export function loadByok(): Byok {
  try {
    const raw = localStorage.getItem(BYOK_KEY);
    if (!raw) return { ...EMPTY_BYOK };
    const p = JSON.parse(raw);
    return {
      apiBase: typeof p?.apiBase === 'string' ? p.apiBase : '',
      apiKey: typeof p?.apiKey === 'string' ? p.apiKey : '',
      model: typeof p?.model === 'string' ? p.model : '',
    };
  } catch {
    return { ...EMPTY_BYOK };
  }
}

export function saveByok(b: Byok): void {
  try {
    localStorage.setItem(BYOK_KEY, JSON.stringify(b));
  } catch {
    /* private mode etc. — BYOK stays in-memory only */
  }
}
