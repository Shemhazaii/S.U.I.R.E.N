#!/usr/bin/env bash
# Copy release binaries (+ ONNX runtime dylib) into the Tauri sidecar/resource
# locations. Run before `npx tauri build`.
set -euo pipefail
cd "$(dirname "$0")/.."

( cd ../service-rust && cargo build --release )
( cd ../engine-rust && cargo build --release -p simple-runtime -p wd-tagger )

T="$(rustc -Vv | grep host | cut -d' ' -f2)"
cp ../service-rust/target/release/translation-service-rs \
   "src-tauri/binaries/translation-service-rs-$T"
cp ../engine-rust/target/release/simple-runtime \
   "src-tauri/binaries/simple-runtime-$T"
# content tagger CLI: the service resolves it next to its own binary at
# runtime (Auto-Tag menu); bundles as a plain externalBin, never exec'd by tauri.
cp ../engine-rust/target/release/taggerd \
   "src-tauri/binaries/taggerd-$T"

mkdir -p src-tauri/ort
cp ../engine-rust/ort-dylib/libonnxruntime.so.1.32.0 src-tauri/ort/
# CUDA execution provider is NOT bundled anymore — it is part of the lazy
# GPU-runtime pack (<app_data>/runtime-libs, installed by the setup wizard).
# The TensorRT provider .so IS shipped (small): it is inert unless the user
# seeds <app_data>/trt-libs with the ~3 GB TRT runtime libs, which is how
# the 1920px detector opts in.
for lib in libonnxruntime_providers_shared.so \
           libonnxruntime_providers_tensorrt.so; do
  cp ../engine-rust/ort-dylib/$lib src-tauri/ort/
done
# stale CUDA provider from older staging runs must never leak into the bundle
rm -f src-tauri/ort/libonnxruntime_providers_cuda.so

# translator runtime: the engine loads the GGUF in-process (local-llama
# crate) via the VENDORED llama.cpp shared build below — no llama-server
# sidecar ships. (Historical: an external CUDA llama-server set used to be
# bundled here; it only added ~250 MB and a permanently resident VRAM model.)

# engine-local-llama runtime: simple-runtime links the llama-cpp-2 vendored
# SHARED build (SONAME .so.0) — bundle the CORE libs; the ggml backends
# (dynamic-backends feature) are MODULE libs under out/build/backends that
# ggml dlopens at model-load time. CPU variants ship in the bundle under
# llama/backends/ (the shell mirrors them into ENGINE_ROOT, which ggml
# searches); the CUDA backend module ships in the lazy GPU-runtime pack.
rm -rf src-tauri/llama && mkdir -p src-tauri/llama/backends gpu-pack
VEND="$(ls -dt ../engine-rust/target/release/build/llama-cpp-sys-2-*/out/build/bin | head -1)"
echo "vendored llama libs: $VEND"
# core shared libs (thin libggml + base + llama); the ggml backends are the
# libggml-cpu-* / libggml-cuda MODULEs living in the same bin dir
# (GGML_CPU_ALL_VARIANTS) or in the sibling backends/ dir depending on
# cmake version — harvest both locations by name.
( cd "$VEND"
  for f in libggml-base.so.0.* libggml.so.0.* libllama-common.so.0.* libllama.so.0.*; do
    [ -L "$f" ] && continue            # skip the symlink aliases
    base="${f%%.so.0.*}"
    cp "$f" "$OLDPWD/src-tauri/llama/$base.so.0"
  done )
found_backend=0
for f in "$VEND"/libggml-cpu-*.so "$VEND"/libggml-cuda*.so \
         "$(dirname "$VEND")"/backends/libggml-cpu-*.so "$(dirname "$VEND")"/backends/libggml-cuda*.so; do
  [ -f "$f" ] || continue
  found_backend=1
  case "$(basename "$f")" in
    libggml-cuda*) cp -L "$f" gpu-pack/libggml-cuda.so ;;
    *) cp -L "$f" src-tauri/llama/backends/ ;;
  esac
done
ls src-tauri/llama/backends/ gpu-pack/ 2>/dev/null
[ "$found_backend" = 1 ] || { echo "ERROR: no ggml backend MODULEs — llama built without dynamic-backends?" >&2; exit 1; }
echo "sidecars ready ($T; engine llama from $VEND)"
