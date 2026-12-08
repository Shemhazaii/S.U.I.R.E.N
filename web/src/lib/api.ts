// Single switch between the two deployment shapes:
//
//  • Browser build (no NEXT_PUBLIC_SERVICE_URL): the app is served by Next.js
//    and all API calls go through the Next route-handler proxy at
//    /api/service/* → http://localhost:8083/api/v1/*.
//  • Desktop build (Tauri; NEXT_PUBLIC_SERVICE_URL set at build time): the
//    app is static files inside the webview and calls the Rust service
//    directly. CORS is enabled on the service for exactly this.
const DIRECT = (process.env.NEXT_PUBLIC_SERVICE_URL || '').replace(/\/+$/, '');

export const isDesktop = DIRECT.length > 0;

/** path starts with a service API path, e.g. apiUrl('/translations/batch/abc') */
export function apiUrl(path: string): string {
  return DIRECT ? `${DIRECT}/api/v1${path}` : `/api/service${path}`;
}

/** backend health endpoint (browser: aggregated by Next; desktop: service itself) */
export function healthUrl(): string {
  return DIRECT ? `${DIRECT}/api/v1/health` : '/api/health';
}

/** job index (desktop: service registry; browser: Next keeps its own store) */
export function jobsListUrl(): string {
  return DIRECT ? `${DIRECT}/api/v1/translations/jobs` : '/api/jobs';
}
