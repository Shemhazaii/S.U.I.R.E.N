---
name: suiren-translate
description: "Use when translating manga/comics via the Suiren pipeline API."
version: 1.0.0
---

# Suiren manga translation (REST)

Self-hosted pipeline: detection → OCR → inpaint → LLM translation → lettering re-render.
Base URL `http://127.0.0.1:8083/api/v1`.

## Flow

1. **Health first**: `curl -s http://127.0.0.1:8083/api/v1/health` → `{"api":true,"engine":true,"translator":true,...}`.
   If refused, the Suiren desktop app (or `./run-all.sh`) must be started — ask the user; do not spawn engines yourself.
2. **Submit** — input is an absolute local path readable by the service (ZIP/CBZ of pages, or one image):
   ```bash
   curl -s -F "file=@/abs/path/pages.cbz" -F sourceLang=ja -F targetLang=en \
        -F translator=custom_openai \
        http://127.0.0.1:8083/api/v1/translations/batch
   ```
   → `{"jobId": "..."}`. `translator=custom_openai` = local Hy-MT3 (best for CJK);
   `offline` = legacy dictionary model. Optional: `font=manga|western`, `apiKey`+`apiBase` (BYOK cloud).
3. **Poll** `GET /translations/batch/{jobId}` every 20–30 s (`status`, `completedImages`, `failedImages`,
   `currentStage`) until `COMPLETED`/`FAILED`. A batch can complete with `failedImages > 0` — report per-page truth.
4. **Collect**
   - text: `GET /translations/batch/{jobId}/result` (JSON, per page: source/dst strings)
   - re-rendered pages: `GET /translations/batch/{jobId}/result.zip` or `.../result.cbz` (same bytes; CBZ = comic-book viewer friendly)
   Deliver the archive, not just the status line.

## Pitfalls

- COMPLETED ≠ everything worked: compare `completedImages`/`failedImages` with `totalImages`; name the failed pages.
- Pages taller than ~15 000 px fail OCR (ONNX Pad error). Split them before submitting.
- Attachments from chat surfaces may not exist on the service's filesystem — copy them to a real local path first and submit that.
- Don't resubmit a job to "check" it — the result archive is cached; re-downloading is enough.
- The desktop app supervises the engine sidecars; killing `:30790`/`:8180` processes breaks the running app.
