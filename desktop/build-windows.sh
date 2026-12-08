#!/usr/bin/env bash
# Build the Suiren Windows desktop installer from Linux (cross-compile).
# One-time prerequisite (needs your sudo password):
#   sudo pacman -S --needed mingw-w64-gcc mingw-w64-winpthreads-static
set -euo pipefail
cd "$(dirname "$0")"

TRIPLE=x86_64-pc-windows-gnu

# 1. service sidecar (pure Rust — cross-compiles cleanly)
( cd ../service-rust && cargo build --release --target $TRIPLE )
mkdir -p src-tauri/binaries
cp ../service-rust/target/$TRIPLE/release/translation-service-rs.exe \
   src-tauri/binaries/translation-service-rs-$TRIPLE.exe

# 2. the app itself (webview via WebView2 import libs, resources via windres)
npx tauri build --target $TRIPLE

echo
echo "artifact: src-tauri/target/$TRIPLE/release/bundle/"
echo
echo "NOTE (engine side, Windows): simple-runtime + ONNX models + llama-server"
echo "must be built/run natively on Windows — see README.md."
