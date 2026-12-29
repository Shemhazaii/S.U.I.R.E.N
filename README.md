# S.U.I.R.E.N.

**S**hemhazai's **U**nusual **I**dea **R**egarding **E**very **N**onsense

[![release](https://img.shields.io/github/v/release/Shemhazaii/S.U.I.R.E.N?logo=github&label=release)](https://github.com/Shemhazaii/S.U.I.R.E.N/releases/latest)
[![windows build](https://github.com/Shemhazaii/S.U.I.R.E.N/actions/workflows/windows-desktop.yml/badge.svg)](https://github.com/Shemhazaii/S.U.I.R.E.N/actions/workflows/windows-desktop.yml)
![platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20x86--64-green?logo=linux)
![license](https://img.shields.io/badge/license-GPL--3.0-green)
![last commit](https://img.shields.io/github/last-commit/Shemhazaii/S.U.I.R.E.N?logo=git)
[![downloads](https://img.shields.io/github/downloads/Shemhazaii/S.U.I.R.E.N/total?logo=github)](https://github.com/Shemhazaii/S.U.I.R.E.N/releases)

A self-hosted manga translation studio: detect → OCR → inpaint → LLM translate → re-typeset lettering, in one click. Local-first (Hy-MT3 via llama.cpp), native desktop app, REST API for agents.

> *Bahasa Indonesia di UI — tapi API-nya mana-mana.* 😌

| Home — drop a file, watch the queue |
|---|
| ![home](docs/screenshots/home.png) |

| Full-page editor — placement boxes, per-block styling, region re-OCR, undo/redo, layered PSD/ZIP/CBZ export |
|---|
| ![editor](docs/screenshots/editor.png) |

## What it does

- **Batch pipeline** — drop a ZIP/CBZ (or one image): detection (ComicTextDetector/CRAFT), OCR, inpainting, translation, lettering re-render — per-page progress, live in the UI.
- **Native desktop app (Tauri v2)** — no browser, no server install: the app spawns its own engine + API + llama.cpp sidecars, self-heals GPU→CPU fallback, tray-free single window with app-shell layout.
- **Page editor** — full-page re-typeset view: edit any bubble's text (the source line is kept as `asli:` in each layer), drag/resize placement boxes, per-block font/size/outline, compare against the original scan, marquee a region of the scan to re-OCR + re-translate just that spot, full undo/redo with keyboard shortcuts, then "Render" redraws the page **without** re-running OCR/translation. Export a single page as PNG or layered PSD right from the header. Projects remember the page you were on: leave for the main menu or quit the app entirely, reopen the project, and the editor resumes on that page — thumbnail rail included.
- **Experimental Coloring Workspace** (opt-in, labeled *Experimental*) — a per-project reference library beside the editor: face-scan a page into character references, clothing-scan into outfit garment slots with per-garment colors read from the crop, and page coloring that follows those references. Output is still developing and wants a large GPU.
- **Local translation by default** — Hy-MT3 7B (GGUF) on llama.cpp with OpenAI-compatible endpoint; in-app model downloader included; optional cloud BYOK per job.
- **Exports** — ZIP *and* CBZ (`application/vnd.comicbook+zip`) of re-rendered pages.
- **i18n** — full Indonesian + English UI.
- **Agent-ready** — plain REST; see [`AGENTS.md`](AGENTS.md) and [`skills/suiren/SKILL.md`](skills/suiren/SKILL.md).

## Architecture

```
                ┌────────────────────────────────────────────┐
   Tauri UI ───►│ service-rust (:8083)  queue + REST + editor│
                └─────▲──────────────────────▲───────────────┘
                      │ WS (job protocol)    │ OpenAI-compat
                ┌─────┴───────────┐   ┌──────┴───────────────┐
                │ engine-rust     │   │ llama-server (:8180) │
                │ (:30790)        │──►│ Hy-MT3-7B GGUF       │
                │ detect/OCR/     │   │ (GPU, auto CPU       │
                │ inpaint/render  │   │  fallback)           │
                └─────────────────┘   └──────────────────────┘
```

Repo layout:

```
desktop/       Tauri v2 app (spawns the two Rust sidecars + llama)
service-rust/  queue + REST API + per-page editor backend
engine-rust/   detection / OCR / inpaint / rendering (WS :30790)
web/           Next.js static UI (same UI the desktop webview loads)
skills/suiren/ drop-in skill for coding agents
```

## Quick start

1. Grab the **AppImage** from the [latest release](../../releases) (also ships a `.deb`):
   `chmod +x Suiren\ Translate_0.5.10_amd64.AppImage && ./Suiren\ Translate_0.5.10_amd64.AppImage`
2. First run downloads nothing except optional models — the pipeline starts with the bundled defaults. Use the in-app **Unduh model** buttons to fetch Hy-MT3 (~4.4 GB GGUF).
3. Drop a CBZ. Done. Download the translated CBZ.

Headless / dev box instead:

```bash
./run-all.sh    # llama :8180 → engine-rust :30790 → service-rust :8083 → web :3005
```

## API in three calls

```bash
JOB=$(curl -s -F file@pages.zip -F sourceLang=ja -F targetLang=en \
      -F translator=custom_openai http://127.0.0.1:8083/api/v1/translations/batch \
      | jq -r .jobId)

curl -s http://127.0.0.1:8083/api/v1/translations/batch/$JOB   # poll status

curl -OJ "http://127.0.0.1:8083/api/v1/translations/batch/$JOB/result.cbz"
```

## Build from source

```bash
# engine + service (needs ONNX Runtime dylib in engine-rust/ort-dylib)
cd engine-rust  && cargo build --release -p simple-runtime
cd service-rust && cargo build --release

# desktop app (bundles the sidecars automatically)
cd desktop && npm install && npm run prepare-sidecar && npx tauri build
```

Models (detectors/OCR weights) are fetched on first run into `engine-rust/files/models`; the Hy-MT3 GGUF lives wherever you point the downloader.

### Optional anatomy LoRA for the FLUX.2-klein generative fill

The FLUX.2-klein fill in the page editor removes black censor bars automatically. To also redraw the anatomy underneath, drop any LoRA named `flux_klein_nsfw*.safetensors` (must be trained for FLUX.2-Klein 9B — e.g. NSFW Klein LoRAs on Civitai) into the app's model folder:

- Linux: `~/.local/share/id.shemhazai.suiren-translate/models/inpainter/flux2_klein/`
- Windows: `%APPDATA%\id.shemhazai.suiren-translate\models\inpainter\flux2_klein\`

If the file is present the engine chains it automatically at strength 0.75 (raise to ~0.9 with `SUIREN_FLUX_LORA2_MULT` for stronger anatomy at the cost of some style drift; set `SUIREN_FLUX_LORA2=off` or remove the file to disable). Leave the fill prompt empty for best results — custom prompts weaken the bar-removal LoRA.

## Credits & license

This project builds on the open manga-translation ecosystem: the detection/OCR/inpaint engine lineage derives from [manga-image-translator](https://github.com/zyddnys/manga-image-translator) (GPL-3.0) and its Rust engine work; lettering fonts from the OCRFeeder/Comic-Shanns families; models: Tencent Hy-MT2/Hy-MT3; runtime: llama.cpp, ONNX Runtime, Tauri, Next.js, ag-psd.

The whole stack is licensed **GPL-3.0** (see `LICENSE`) to stay consistent with that lineage. Free to run, modify, and share — keep the license text along.

*Repo named after the acronym. No manga content is shipped in this repo; all samples used in screenshots are SFW.*
