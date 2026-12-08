#!/usr/bin/env bash
# Copy release binaries (+ ONNX runtime dylib) into the Tauri sidecar/resource
# locations. Run before `npx tauri build`.
set -euo pipefail
cd "$(dirname "$0")/.."

( cd ../service-rust && cargo build --release )
( cd ../engine-rust && cargo build --release -p simple-runtime )

T="$(rustc -Vv | grep host | cut -d' ' -f2)"
cp ../service-rust/target/release/translation-service-rs \
   "src-tauri/binaries/translation-service-rs-$T"
cp ../engine-rust/target/release/simple-runtime \
   "src-tauri/binaries/simple-runtime-$T"

mkdir -p src-tauri/ort
cp ../engine-rust/ort-dylib/libonnxruntime.so.1.32.0 src-tauri/ort/

# bundled translator runtime: llama-server CUDA build (shim + ggml/llama libs).
# Only real files, renamed to their SONAME (.so.1): tauri's resource glob
# follows symlinks and would ship every link as a full copy (92 MB x3!).
LLAMA_BIN="${LLAMA_BIN:-$HOME/Projects/llama.cpp-cuda/build/bin}"
rm -rf src-tauri/llama && mkdir -p src-tauri/llama
( cd "$LLAMA_BIN"
  for f in libggml-base.so.* libggml-cpu.so.* libggml-cuda.so.* \
           libggml.so.* libllama.so.* libllama-common.so.* libmtmd.so.*; do
    [ -L "$f" ] && continue            # skip the symlink aliases
    base="${f%%.so*}"
    cp "$f" "$OLDPWD/src-tauri/llama/$base.so.1"
  done
  cp libllama-server-impl.so libllama-server-impl.so.1 "$OLDPWD/src-tauri/llama/" 2>/dev/null || cp libllama-server-impl.so "$OLDPWD/src-tauri/llama/"
  cp llama-server "$OLDPWD/src-tauri/llama/" )
echo "sidecars ready ($T; llama from $LLAMA_BIN)"
