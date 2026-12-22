#!/usr/bin/env bash
# Build the lazy GPU-runtime pack the CPU-only AppImage does NOT ship.
# Contents land flat in <app_data>/runtime-libs on the user's machine:
#   - CUDA math libs (cublas/cublasLt/curand/cudart)  — real libs, NOT the
#     libcuda.so driver stub (that must come from the host's NVIDIA driver)
#   - the ggml CUDA backend MODULE built by the dynamic-backends llama build
#   - the ONNX Runtime CUDA execution provider
# TensorRT stays a manual <app_data>/trt-libs seed (unchanged).
#
# Usage:
#   sh scripts/build-gpu-runtime.sh           # build tarball only
#   sh scripts/build-gpu-runtime.sh --upload  # + gh release upload (gpu-runtime-v1)
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="gpu-pack"
STAGE="$OUT/stage"
ASSET="suiren-gpu-runtime-linux-x86_64.tar.gz"
TAG="gpu-runtime-v1"
REPO="Shemhazaii/S.U.I.R.E.N"

rm -rf "$STAGE" && mkdir -p "$STAGE"

# 1) CUDA math libs from the build box's CUDA toolkit (dereference symlinks).
CUDA="${CUDA_HOME:-/opt/cuda}/lib64"
for l in libcublas.so.13 libcublasLt.so.13 libcurand.so.10 libcudart.so.13 libcufft.so.12; do
  src="$(readlink -f "$CUDA/$l")"
  [ -f "$src" ] || { echo "missing $l under $CUDA (set CUDA_HOME?)" >&2; exit 1; }
  cp -L "$src" "$STAGE/$l"
done

# 1b) cuFFT custom-op library (ai.onnx.suiren.Dft; see engine-rust/third_party/suirenfft).
# Build it first: cd ../engine-rust/third_party/suirenfft && ./build.sh
[ -f ../engine-rust/third_party/suirenfft/libsuirenfft.so ] || {
  echo "missing ../engine-rust/third_party/suirenfft/libsuirenfft.so (run its build.sh)" >&2; exit 1; }
cp ../engine-rust/third_party/suirenfft/libsuirenfft.so "$STAGE/"

# 2) ggml CUDA backend MODULE (from prepare-sidecar's gpu-pack staging).
cuda_backend="$(ls "$OUT"/libggml-cuda*.so 2>/dev/null | head -1 || true)"
[ -n "$cuda_backend" ] || { echo "run prepare-sidecar first (need $OUT/libggml-cuda*.so)" >&2; exit 1; }
cp "$cuda_backend" "$STAGE/libggml-cuda.so"

# 3) ORT CUDA provider.
cp ../engine-rust/ort-dylib/libonnxruntime_providers_cuda.so "$STAGE/"
cp ../engine-rust/ort-dylib/libonnxruntime_providers_shared.so "$STAGE/"

chmod 755 "$STAGE"/*.so*
tar -czf "$OUT/$ASSET" -C "$STAGE" .
ls -la "$OUT/$ASSET"
sha256sum "$OUT/$ASSET"

if [ "${1:-}" = "--upload" ]; then
  gh release create "$TAG" --repo "$REPO" --title "GPU runtime pack v1" \
    --notes "Lazy-installed CUDA runtime for Suiren Translate Linux (installed by the desktop app's setup wizard into <app_data>/runtime-libs). Contains CUDA 13 math libs, the ggml CUDA backend, and the ONNX Runtime CUDA EP. NVIDIA driver must be installed by the user." \
    2>/dev/null || true
  gh release upload "$TAG" "$OUT/$ASSET" --clobber --repo "$REPO"
  echo "uploaded: https://github.com/$REPO/releases/tag/$TAG"
fi
