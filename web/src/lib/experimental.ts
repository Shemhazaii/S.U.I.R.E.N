// Experimental-feature gate (user decision 2026-12-28).
//
// The colouring subsystem (page colouring + the reference library that feeds
// it) is labelled EXPERIMENTAL in the UI: a 1-5 minute GPU run that the card
// can refuse when it is full must never be presented as a guaranteed feature.
// One Settings switch can additionally hide those entry points completely for
// people who want the calm build. Default = visible.
//
// State lives in localStorage (per desktop profile) and a tiny in-process
// pub/sub so open surfaces re-render the moment the switch flips — the app has
// no global store for UI preferences.

const KEY = 'suiren.experimental.hidden';
type Listener = () => void;
const listeners = new Set<Listener>();

export function experimentalHidden(): boolean {
  try {
    return localStorage.getItem(KEY) === '1';
  } catch {
    return false;
  }
}

export function setExperimentalHidden(hidden: boolean): void {
  try {
    if (hidden) localStorage.setItem(KEY, '1');
    else localStorage.removeItem(KEY);
  } catch {
    /* private-mode storage: the toggle just will not persist */
  }
  for (const l of listeners) l();
}

export function subscribeExperimentalHidden(fn: Listener): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}
