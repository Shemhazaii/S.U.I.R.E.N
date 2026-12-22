#!/usr/bin/env bash
# Build libsuirenfft.so (cuFFT DFT custom op) + bench harness.
# Usage: ./build.sh [ORT_INC_DIR] [ORT_LINK_DIR]
#   ORT headers must match the ORT the engine loads (1.32).
#   ORT_LINK_DIR must contain libonnxruntime.so.1.32.0 for the bench binary.
set -euo pipefail
cd "$(dirname "$0")"

ORT_INC="${1:-$HOME/.hermes/cache/scratch/onnxruntime-linux-x64-1.32.0/include}"
ORT_LINK="${2:-$HOME/.local/share/id.shemhazai.suiren-translate/runtime-libs}"
CUDA=/opt/cuda

g++ -O2 -std=c++17 -fPIC -shared fft_op.cpp -o libsuirenfft.so \
  -I"$ORT_INC" -I"$CUDA/include" \
  -L"$CUDA/lib64" -lcufft -lcudart -lcublas
echo "built libsuirenfft.so"

g++ -O1 -g -std=c++17 bench_fft.cpp -o bench_fft \
  -I"$ORT_INC" -L"$ORT_LINK" -Wl,-rpath,"$ORT_LINK" -l:libonnxruntime.so.1.32.0
echo "built bench_fft"
