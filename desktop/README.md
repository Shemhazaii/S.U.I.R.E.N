# Suiren Desktop (Tauri v2)

Native desktop app (Windows + Linux) for the Suiren manga-translation stack.

## What it is

- **Window**: system webview (WebView2 on Windows, WebKitGTK on Linux) loading
  the Next.js app from `web/`, built as a **static export** with
  `NEXT_PUBLIC_SERVICE_URL` set, so all API calls go **directly** to the Rust
  queue/API service (`http://127.0.0.1:8083`) — CORS is enabled on the service
  for exactly this. The Next.js route-handler proxy stays only in the browser
  build and is stashed out during the desktop export.
- **Sidecar**: the small Rust binary
  (`service-rust → translation-service-rs`) is bundled and auto-spawned on
  launch (storage root = `$SUIREN_STORAGE_ROOT`, else the app data dir), and
  killed on exit. Set `SUIREN_NO_SIDECAR=1` when a dev service is already
  running.
  The app passes the full framework env explicitly
  (`APP_NAME/APP_ENV/APP_DEBUG/APP_URL/APP_KEY/SERVER_HOST/SERVER_PORT`) —
  the Laravel-Rust service returns a bare **400 on every app route** when
  config env is missing (and treats `APP_ENV=production` + `APP_DEBUG=true`
  as invalid). A stable per-install `APP_KEY` is generated once into the app
  data dir (`app.key`).
  Only one service may own port 8083 at a time: if a dev service is running,
  the sidecar exits instantly (port conflict) — use `SUIREN_NO_SIDECAR=1`.
- **Sidecar spawning** uses plain `std::process::Command` (stdio inherited),
  **not** the Tauri shell plugin: the plugin pipes child stdio and the
  receiver gets dropped, so the engine deadlocks once its logs fill the
  64 KB pipe buffer mid-translation. Binaries resolve next to the app
  executable (`usr/bin` in bundles, `target/debug` in dev).
- **Engine sidecar**: `simple-runtime` (the Rust translation engine) is also
  bundled and auto-spawned on launch — port 30790, `ENGINE_ROOT` = parent of
  the storage root (dev: `SUIREN_STORAGE_ROOT=<stack>/engine-rust/files` ⇒
  `ENGINE_ROOT=<stack>/engine-rust`), cwd = engine root, ONNX runtime
  (`libonnxruntime.so`) shipped as a bundled resource (`src-tauri/ort/`,
  `ORT_DYLIB_PATH` + `LD_LIBRARY_PATH` set). Lettering fonts ship as
  resources (`src-tauri/fonts/`) and are mirrored into
  `<engine_root>/fonts/` on engine start. The engine only starts once its
  5 ONNX model files exist under `<engine_root>/models/` — otherwise the
  dashboard's **setup wizard** (shown whenever files are missing) downloads
  them one-by-one with a progress bar + sha256 verification, and a watcher
  thread starts the engine the moment the files land: **no relaunch**. Set
  `SUIREN_NO_ENGINE=1` to use an already-running dev engine;
  `SUIREN_ENGINE_ROOT` overrides the engine root.
- **Translator runtime (llama-server, CUDA build)**: also bundled — the shim
  and ggml/llama `.so`s all live in the resource dir `llama/` (~115 MB; NOT
  an externalBin, see the CUDA-exclude note under Build). On launch the app
  probes the translator endpoint
  (`CUSTOM_OPENAI_API_BASE`, default `http://127.0.0.1:8180/v1`):
  something already answers (your dev llama, **Strata**, any OpenAI-compat
  server) ⇒ nothing is started; endpoint dead ⇒ it finds a GGUF
  (`<engine_root>/models/Hy-MT3-7B-Q4_K_M.gguf` preferred, then lighter
  models, then any `*.gguf`; override with `SUIREN_GGUF`) and auto-starts
  llama-server (`-ngl 99 --fit on`). No GGUF yet ⇒ the setup wizard fetches
  one and the same watcher starts llama-server when it appears (no
  relaunch). `SUIREN_NO_LLAMA=1`
  opts out. The engine re-probes the endpoint every 10 s while it is down,
  so the Translator chip turns green by itself once the model finishes
  loading — no restart, no first-job requirement.
  Caveat: the bundled build links CUDA 13 runtime libs (`libcublas*`,
  `libcudart*`) plus the NVIDIA driver — these are intentionally NOT bundled
  (see the CUDA-exclude note under Build) and must exist on the host; needs
  an NVIDIA machine. On others use Strata/BYOK or a CPU build
  (`LLAMA_BIN=/path … npm run prepare-sidecar`).

## Build (Linux)

```
# prerequisites: webkit2gtk-4.1, librsvg, tauri-cli
cargo install tauri-cli --locked          # or cargo binstall tauri-cli
npm run prepare-sidecar                  # builds service+engine release,
                                         # copies both into src-tauri/binaries/
                                         # and ORT dylib into src-tauri/ort/
npx tauri build                          # from desktop/
# artifact: src-tauri/target/release/bundle/
```

### Keeping CUDA out of the AppImage (one-time setup)

The bundled llama `.so` set needs `libcublas*`/`libcudart*`/`libcuda.so.1`.
If linuxdeploy (tauri's AppImage bundler) is left alone it copies the build
host's whole CUDA stack into the AppImage (+750 MB, including the system's
duplicate `libggml*`). `scripts/linuxdeploy-exclude-cuda.c` is a small ELF
wrapper installed over tauri's cached linuxdeploy that excludes those and
packages the AppImage itself. One-time install:

```
cd ~/.cache/tauri/linuxdeploy-<hash>-x86_64      # hash per linuxdeploy build
mv linuxdeploy-<hash>-x86_64.AppImage linuxdeploy-<hash>-x86_64.real.AppImage
gcc -O2 -static -o linuxdeploy-<hash>-x86_64.AppImage \
    <stack>/desktop/scripts/linuxdeploy-exclude-cuda.c
```

If the cache dir is ever deleted, tauri re-downloads the real linuxdeploy and
the wrapper must be reinstalled. (A shell-script wrapper does **not** work:
linuxdeploy's nested-AppImage patcher corrupts any `*.AppImage` file in
`tools/`, hence the compiled ELF.)

The AppImage therefore needs the NVIDIA driver + CUDA runtime on the host
(libcuda from the driver; libcublas/libcudart resolved from
`/usr/local/cuda/lib64`, `/opt/cuda/lib64` or `/usr/lib/cuda` — the app adds
these to `LD_LIBRARY_PATH` when it starts llama-server). Resulting size:
AppImage ~262 MB, deb ~146 MB.


Gotcha: when running the debug binary directly (`./target/debug/suiren-desktop`),
sidecars are resolved next to the **executable** (`target/debug/`), not
`src-tauri/binaries/` — re-copy after rebuilding engine/service.

## Offline mode: model downloads & BYOK

- **BYOK**: pick **Cloud (BYOK)** in the translator dropdown and fill
  Base URL + API key (+ optional model). Any OpenAI-compatible
  `/chat/completions` endpoint works (OpenRouter, cloud APIs, another
  llama-server). The config is stored locally (browser localStorage /
  app webview storage), sent per job, and never leaves your machine
  except to the endpoint you typed. An unreachable BYOK endpoint fails
  the job loudly — it never silently falls back to the local model.
- **Model downloads**: with a local translator selected, missing GGUF
  models appear as a download card (progress bar, resumable via `.part`).
  Files land in `<storage>/models/`. The service `GET /api/v1/models`
  also recognizes models in `SUIREN_MODEL_SEARCH_DIRS` (run-all sets the
  existing `~/Projects/suiren/models/translation` dir), and run-all points
  llama-server at `engine-rust/files/models/Hy-MT3-7B-Q4_K_M.gguf` when
  the legacy path is absent. In the desktop app llama-server itself is
  bundled and auto-started (see above) — the download card only fetches
  the model weights.
  Catalog override for mirrors/testing: write `models.catalog.json`
  (`[{id,label,filename,url,approxBytes}]`) next to `jobs.json`.
- **Health chips**: the engine now marks its translator backend active at
  boot and on every job, so the Translator chip turns green once
  llama-server is reachable — no manual set_translator needed.

## Build (Windows)

Fully automated in CI: run the **Windows desktop build** workflow
(`.github/workflows/windows-desktop.yml`, workflow_dispatch) — it builds
service + engine natively on `windows-latest` (choco OpenCV recipe copied
from `engine-rust/.github/actions/setup-windows`), stages the Windows
ONNX runtime (`onnxruntime.dll`, load-dynamic) and a CPU llama.cpp
prebuilt as bundled resources, and runs `npx tauri build` → NSIS setup
`.exe`. With `release_tag` set (default `v0.1.0`) the installer is
attached to that GitHub Release.

Notes:
- `tauri.windows.conf.json` swaps the Linux resource list for
  `ort/onnxruntime.dll`, the DLL dir `bin/`, and the deb/appimage targets
  for `nsis`.
- OpenCV is pinned to the official **5.1.0** Windows prebuilt (GitHub
  release SFX), not choco (stuck at 4.13): the engine code uses the 5.x
  API (`opencv::geometry`, `AlgorithmHint` on `warp_perspective`) — same
  version the Linux dev box links.
- After the engine links, CI scans its imports with `dumpbin //DEPENDENTS`
  and bundles every non-system DLL found (opencv_world, ctranslate2,
  MSVC redist) as the `bin/` resource; `start_engine` prepends that dir
  to the engine child's PATH.
- `src-tauri/src/lib.rs` resolves `onnxruntime.dll` / `llama-server.exe`
  on Windows via `cfg(windows)`.
- The bundled llama.cpp runtime is the CPU build (works on any machine);
  NVIDIA users get GPU speed via Strata/BYOK instead.
- ONNX models + the translator GGUF still download on first run through
  the setup wizard — the installer itself is model-free.
- Manual local build (MSVC toolchain, no CI): download the OpenCV 5.1.0
  Windows prebuilt from opencv GitHub releases, set `OPENCV_LINK_LIBS/
  OPENCV_LINK_PATHS/OPENCV_INCLUDE_PATHS/OPENCV_MODULES`, copy the sidecar
  exes into `src-tauri/binaries/*-x86_64-pc-windows-msvc.exe`, drop
  `onnxruntime.dll` into `src-tauri/ort/`, llama's win-cpu zip into
  `src-tauri/llama/` and the engine's DLL deps (dumpbin //DEPENDENTS) into
  `src-tauri/bin/`, then `npx tauri build`.

## Dev

```
cargo tauri dev        # loads http://localhost:3005 (Next dev, proxy mode)
# or desktop mode during dev:
cd ../../web && NEXT_PUBLIC_SERVICE_URL=http://127.0.0.1:8083 npm run dev
```
