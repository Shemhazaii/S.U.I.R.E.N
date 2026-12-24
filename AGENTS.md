# Notes for coding agents

Suiren exposes its whole pipeline over plain REST — you do **not** need an MCP server or any SDK.

- A drop-in skill lives at [`skills/suiren/SKILL.md`](skills/suiren/SKILL.md) (YAML frontmatter, portable to any agent runtime). Load it when asked to translate manga/comics.
- Base URL: `http://127.0.0.1:8083/api/v1`. Health: `GET /health` (expects `api/engine/translator: true`).
- Submit `POST /translations/batch` (multipart: `file`, `sourceLang`, `targetLang`, `translator=custom_openai|offline`), poll `GET /translations/batch/{jobId}` until `COMPLETED`, fetch text via `GET .../result`, binaries via `GET .../result.zip` or `.../result.cbz`.
- The desktop app owns the sidecars; if `:8083` is down, ask the user to start the app (or run `./run-all.sh`) — don't spawn engines yourself on a machine that runs the desktop app (port conflicts with its sidecar supervisor).
- Oversized pages (>~15k px tall) fail OCR — split them first. `failedImages > 0` inside `COMPLETED` is normal.
- Never re-run a completed job to "double check" — results are cached on disk under the storage root.

## Web lint baseline (PageEditor/client)

`npx eslint src/app/jobs/client.tsx src/components/PageEditor.tsx` should stay at
<= 10 issues (7 errors, 3 warnings). The remainder are accepted patterns, do NOT
"fix" them casually: `react-hooks/refs` hits are the deliberate livePageRef /
snapText render-time snapshot pattern (see comment at livePageRef), and the
set-state-in-effect + exhaustive-deps warnings are load-callback identities kept
stable on purpose. New code must add zero new lint issues.
