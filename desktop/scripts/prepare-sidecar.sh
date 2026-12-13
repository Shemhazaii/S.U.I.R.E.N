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
# CUDA execution provider: without these two the packaged engine silently
# falls back to CPU ("Execution provider CUDA failed: ...providers_shared.so
# No such file or directory" in the engine log). The TensorRT provider .so
# IS shipped (small): it is inert unless the user seeds <app_data>/trt-libs
# with the ~3 GB TRT runtime libs, which is how the 1920px detector opts in.
for lib in libonnxruntime_providers_shared.so libonnxruntime_providers_cuda.so \
           libonnxruntime_providers_tensorrt.so; do
  cp ../engine-rust/ort-dylib/$lib src-tauri/ort/
done

# translator runtime: the engine loads the GGUF in-process (local-llama
# crate) via the VENDORED llama.cpp shared build below — no llama-server
# sidecar ships. (Historical: an external CUDA llama-server set used to be
# bundled here; it only added ~250 MB and a permanently resident VRAM model.)

# engine-local-llama runtime: simple-runtime links the llama-cpp-2 vendored
# SHARED build (SONAME .so.0) — bundle those; the engine resolves them via
# the llama resource dir on LD_LIBRARY_PATH.
rm -rf src-tauri/llama && mkdir -p src-tauri/llama
VEND="$(ls -d ../engine-rust/target/release/build/llama-cpp-sys-2-*/out/build/bin | head -1)"
echo "vendored llama libs: $VEND"
( cd "$VEND"
  for f in libggml-base.so.0.* libggml-cpu.so.0.* libggml-cuda.so.0.* \
           libggml.so.0.* libllama-common.so.0.* libllama.so.0.*; do
    [ -L "$f" ] && continue            # skip the symlink aliases
    base="${f%%.so.0.*}"
    cp "$f" "$OLDPWD/src-tauri/llama/$base.so.0"
  done )
echo "sidecars ready ($T; engine llama from $VEND)"
