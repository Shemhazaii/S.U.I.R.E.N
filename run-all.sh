#!/usr/bin/env bash
# Start the whole manga-translation stack (idempotent: skips anything already up).
#   1. llama-server (Hy-MT3 translator)  :8180
#   2. Rust engine (Suiren WS)           :30790
#   3. translation-service-rs (queue)    :8083
#   4. Next.js frontend                  :3005
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
LOGS="$ROOT/logs"; mkdir -p "$LOGS"
LLAMA_BIN="$HOME/Projects/llama.cpp-cuda/build/bin/llama-server"
LLAMA_MODEL="$HOME/Projects/suiren/models/translation/Hy-MT3-7B-Q4_K_M.gguf"
# fall back to a model fetched through the app's model-download UI
[ -f "$LLAMA_MODEL" ] || LLAMA_MODEL="$ROOT/engine-rust/files/models/Hy-MT3-7B-Q4_K_M.gguf"

up() { (echo >/dev/tcp/127.0.0.1/"$1") 2>/dev/null; }
start_pid() { printf '%s\n' "$1" > "$LOGS/$2.pid"; }

# 1. translator ---------------------------------------------------------
# RUN_LLAMA=0 skips llama-server entirely: submit jobs with
# translator=local_llama and the engine loads Hy-MT3 in-process, fitting it
# into free VRAM only during the translate stage (see crates/translator/local-llama).
if [ "${RUN_LLAMA:-1}" = "0" ]; then
  echo "llama-server skipped (RUN_LLAMA=0 — use translator=local_llama)"
elif up 8180; then echo "llama-server :8180 already up"
else
  echo "starting llama-server (Hy-MT3)…"
  "$LLAMA_BIN" -m "$LLAMA_MODEL" -c 4096 -ngl 99 -fa on \
    --host 127.0.0.1 --port 8180 > "$LOGS/llama.log" 2>&1 &
  start_pid $! llama
  for i in $(seq 1 60); do up 8180 && break; sleep 1; done
  up 8180 && echo "  ok" || echo "  FAILED (see $LOGS/llama.log)"
fi

# 2. engine (Rust) ------------------------------------------------------
if up 30790; then echo "rust engine :30790 already up"
else
  echo "starting simple-runtime ws (:30790)…"
  # llama/ggml are built as shared libs (LLAMA_BUILD_SHARED_LIBS=1, see
  # .cargo/config.toml); expose their cmake output dir to the loader.
  LLAMA_LIBS="$(ls -d "$ROOT/engine-rust/target/release/build"/llama-cpp-sys-2-*/out/build/bin 2>/dev/null | tr '\n' ':')"
  # TensorRT 10.13 (cu13) provider libs, used by the RF-DETR @1920 fp16
  # detector path; absent on machines without the trt-libs seed -> the
  # engine falls back to the CPU @1152 session.
  TRT_LIBS=""
  [ -d "$ROOT/engine-rust/trt-libs" ] && TRT_LIBS=":$ROOT/engine-rust/trt-libs"
  ( cd "$ROOT/engine-rust" && ORT_DYLIB_PATH="$PWD/ort-dylib/libonnxruntime.so.1.32.0" \
      LD_LIBRARY_PATH="$PWD/ort-dylib:${LLAMA_LIBS%:}$TRT_LIBS" ENGINE_ROOT="$PWD" ENGINE_EP="${ENGINE_EP:-cuda}" \
      LOCAL_LLAMA_MARGIN_MB="${LOCAL_LLAMA_MARGIN_MB:-900}" LOCAL_LLAMA_N_CTX="${LOCAL_LLAMA_N_CTX:-2048}" \
      CUSTOM_OPENAI_API_BASE=http://localhost:8180/v1 \
      nohup ./target/release/simple-runtime ws --port 30790 >> "$LOGS/engine-rust.log" 2>&1 & \
    start_pid $! engine-rust )
  for i in $(seq 1 60); do up 30790 && break; sleep 1; done
  if up 30790; then echo "  ok"
    ss -ltnp | grep ':30790' | grep -oP 'pid=\K[0-9]+' | head -1 > "$LOGS/engine-rust.pid"
  else echo "  FAILED (see $LOGS/engine-rust.log)"; fi
fi
WS_URL=ws://localhost:30790
STORAGE="$ROOT/engine-rust/files"

# 3. laravel-rust queue/API service -------------------------------------
BIN="$ROOT/service-rust/target/release/translation-service-rs"
if up 8083; then echo "translation-service-rs :8083 already up"
else
  if [ ! -x "$BIN" ]; then
    echo "building translation-service-rs (first run)…"
    ( cd "$ROOT/service-rust" && cargo build --release >> "$LOGS/service-rust-build.log" 2>&1 ) \
      || echo "  BUILD FAILED (see $LOGS/service-rust-build.log)"
  fi
  if [ -x "$BIN" ]; then
    echo "starting translation-service-rs (:8083)…"
    # laravel-rs answers 400 to EVERY route without framework config; the
    # desktop app passes these explicitly, the dev stack must too.
    APPK_FILE="$HOME/.local/share/id.shemhazai.suiren-translate/app.key"
    APPK="${APP_KEY:-$( [ -f "$APPK_FILE" ] && cat "$APPK_FILE" || echo "dev-only-key-change-me-0123456789ab")}"
    SERVER_HOST=127.0.0.1 \
    SERVER_PORT=8083 \
    APP_NAME=Suiren \
    APP_ENV=production \
    APP_DEBUG=false \
    APP_URL=http://127.0.0.1:8083 \
    APP_KEY="$APPK" \
    TRANSLATION_STORAGE_ROOT="$STORAGE" \
    SUIREN_WS_URL="$WS_URL" \
    SUIREN_MODEL_SEARCH_DIRS="$HOME/Projects/suiren/models/translation" \
    ENGINE_EP="${ENGINE_EP:-cpu}" \
    nohup "$BIN" > "$LOGS/service-rust.log" 2>&1 &
    start_pid $! service-rust
    for i in $(seq 1 30); do up 8083 && break; sleep 1; done
    up 8083 && echo "  ok" || echo "  FAILED (see $LOGS/service-rust.log)"
  fi
fi

# 4. web ----------------------------------------------------------------
if up 3005; then echo "frontend :3005 already up"
else
  echo "starting frontend (:3005)…"
  PORT=3005 nohup npm run start --prefix "$ROOT/web" > "$LOGS/web.log" 2>&1 &
  start_pid $! web
  for i in $(seq 1 30); do up 3005 && break; sleep 1; done
  up 3005 && echo "  ok" || echo "  FAILED (see $LOGS/web.log)"
fi

echo
echo "stack: web http://localhost:3005 · api http://localhost:8083 · engine $WS_URL · llama :8180"
