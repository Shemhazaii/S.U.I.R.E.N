# Handoff: naikkan detektor RF-DETR ke 1920px (RTX 5060 8 GB)

Status: DITAHAN malam 2026-12-12 ("lanjut besok aja udah malem"). GPU idle, tidak ada probe yang jalan.

## Angka terukur (probe ORT 1.32.0, image 643fe4c7.../input.png)
- 1152 CPU: 3,95 s (baseline production sekarang; engine pin CPU by design).
- 1152 CUDA: OOM — Softmax unfused butuh buffer 2,04 GB (layer.3).
- 1920 CUDA: OOM — buffer 3,93 GB (layer.0). cuda99 (hanya MatMulScaleFusion): OOM.
- 1920 full-fp16 ONNX (rfdetr-seg-2xlarge-fp16.onnx, 92 MB): OOM juga — MatMul butuh 1,97 GB/node.
- 1920 "fused" via onnxruntime.transformers.optimizer: TIDAK benar-benar fuse — output 1086 nodes tapi Softmax tetap 24 (graph asli 2040 nodes, 24 Softmax, 182 MatMul, 0 custom op). FusedMatMul malah OOM.
- 1920 TRT fp16: BELUM PERNAH JALAN — provider TRT gagal load (`libnvinfer.so.10: cannot open shared object file`) lalu ORT diam-diam fallback ke CUDA EP → OOM. Ini yang bikin angka "trt" sebelumnya tidak valid.

## Kesimpulan sementara
Attention DINOv2 harus TER-FUSE biar 1920 muat di 8 GB. ORT CUDA EP biasa & fp16 tidak cukup. Dua jalur:
1. TensorRT EP (paling murah perubahan Rust: engine sudah ORT, tinggal tambah provider + prebuild engine cache; RES 1152→1920 di `crates/modules/detector/rfdetr/src/lib.rs:35`, kontrak mask 288→480, textline mask 480→1152).
2. Fallback guaranteed: vendor jalur libtorch Koharu (`koharu-ml/src/koharu_layout_highres/`, SDPA fused, 2 s/page) — tapi bayar: CI Windows +libtorch cu128 ±2,5 GB, cudnn9 dual, RAM +1,5 GB, runtime native ke-5.

## Pekerjaan yang SEDANG jalan (biarkan)
- `pip install "tensorrt-cu12<11"` di venv `~/Projects/layout-probe-env` (pid 1404946, child 1404968, log `/tmp/trt_install.log`). Sinyal: progress `tensorrt_lib-10.13.3.9` turun sendiri (bukan 11.x). Koneksi lambat ±8 kB/s, sudah 1,3 GB dari 3,3 GB, ETA molor terus. Kalau mati: ulangi perintah yang sama (resume cache).
- Kenapa 10.x: `libonnxruntime_providers_tensorrt.so` binary ORT 1.32 link ke `libnvinfer.so.10`; pip sekarang default TRT 11 → selalu gagal load.

## Urutan besok
1. Cek venv: `~/Projects/layout-probe-env/bin/python -c "import onnxruntime as o; print(o.__version__, o.get_available_providers())"` + `import tensorrt` → harus TRT 10.x.
2. Bersih zombie dulu: `pgrep -af 'probe_rfdetr'` lalu `kill <pid>` (jangan -9; bracket-trick agar tidak kena proses lain). GPU harus <700 MiB idle.
3. Probe via `systemd-run --user` (JANGAN terminal background — cgroup 4 GB bikin thrash):
   `~/Projects/layout-probe-env/bin/python ~/.hermes/cache/scratch/probe_rfdetr.py 1920trtfp16`
   (case tersedia: 1920trtfp16, lalu 1920trt fp32 kalau fp16 akurasinya dipertanyakan; TRT engine cache di `~/Projects/koharu-layout/trt_cache`).
   Sampler VRAM: `nvidia-smi -lms 500 --query-gpu=memory.used --format=csv,noheader,nounits` ke file, hitung max.
4. Kalau TRT fuse sukses & latency/VRAM oke → A/B akurasi 1152-CPU vs 1920-TRT di halaman `06` (satu set di `~/Projects/koharu-layout`, dataset `06`): bandingkan count+IoU mask per kelas; baru ubah engine (RES + EP chain TRT→CUDA→CPU + fallback RES 1152 kalau TRT engine tidak ada).
5. Kalau TRT tetap tidak fuse/muat → jalur libtorch (vendor koharu-ml crate, lihat `~/Projects/koharu`).

## File relevan
- Probe: `~/.hermes/cache/scratch/probe_rfdetr.py` (case di `main()`, log stage).
- ONNX: `~/Projects/koharu-layout/onnx/rfdetr-seg-2xlarge.onnx` (asli 1920), `-fp16.onnx`, `-fused.onnx` (optimizer, tak berguna).
- Engine kontrak: `engine-rust/crates/modules/detector/rfdetr/src/lib.rs` (RES, input [1,3,R,R], dets [1,300,4], labels [1,300,5] raw logits, masks [1,300,R/4,R/4], threshold text 0.25 / ono 0.30 / bubble 0.40).
- Weight sumber: HF `mayocream/koharu-layout-highres/model.safetensors`, sha256 e1444c52…e1606b.

## Utang lain yang masih hidup (jangan lupa)
- CI Windows v0.4.0: fix cmake 0.1.54→0.1.58 sudah di-commit lokal `95f3ca2` (translate-stack main, BELUM push — blocked gate unattended). Setelah push: `gh workflow run windows-desktop.yml --repo Shemhazaii/S.U.I.R.E.N -r main -f release_tag=v0.4.0 -f llama_tag=...` biar NSIS installer nempel di release v0.4.0.
