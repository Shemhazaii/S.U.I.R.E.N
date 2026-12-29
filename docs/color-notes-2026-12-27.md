# Catatan coloring (ditulis 27-12 00:57 (untuk sesi 27-12 siang), buat sesi besok)

## 1. Input coloring = gambar yang SUDAH di-inpaint
- User: pewarnaan harus jalan di atas halaman yang sudah di-inpaint (background bersih
  tanpa lettering), bukan scan asli. Engine sudah ambil dari
  `results/<job>/translated/backgrounds/<page>.png` (fallback `backgrounds/`) —
  verifikasi end-to-end besok bahwa yang muncul di UI memang versi inpaint, dan
  kalau user ingin tombol coloring hanya aktif untuk halaman yang sudah inpaint,
  itu gate UI yang boleh ditambah.

## 2. Character & Outfit studio — pertimbangkan ramping/hapus
- User sugesti: kemungkinan Character & Outfit dihapus saja, ATAU diganti
  "deteksi karakter beserta color palette-nya" otomatis.
- Fakta sesi ini: 11 reference sudah masuk library; mining nama dari OCR
  (honorific) + assign massal reference sudah ada (`characters/suggest`,
  `refs/assign`). Character/outfit profiles itulah yang menopang konsistensi
  warna LINTAS halaman (board kanonik per karakter) — kalau dihapus, konsistensi
  balik lagi bergantung board gabungan buta.
- Opsi "deteksi karakter + palette otomatis": bisa lewat crop manual +
  `refs/{id}/palette` (sudah ada) atau auto-crop region karakter — TAPI deteksi
  orang tidak tersedia (rfdetr manga109 hanya punya class text/onomatopoeia/
  bubble/panel). Alternatif tanpa model baru: klaster warna antar-balon/panel +
  chain-ref. Bahas besok: mau otomatis-inferred (tetap butuh verifikasi user)
  atau memang simplifikasi UI.

## Terbuka / belum kelar
- Halaman 023 (`cj-6b2ffaa60000`, `cj-6b2ffac70001`): regenerate gagal
  `colorize: sd.cpp generation failed: stable-diffusion.cpp couldn't generate
  the images` padahal 015 sukses (cap 1152 sudah masuk, engine 00:33).
  Background 023 ada & ukurannya normal (1727x2465). Debug besok: jalankan
  1x sambil baca log engine (sidecar stderr), cek panel detection 023
  (mungkin panel crop ekstrem / halaman dengan banyak sliver).
- Hasil sukses buat referensi rasa: `files/results/<job>/colorout/cj-6b2ff5090000-2.png`
  (halaman 015, engine fix, 256 dtk). Yang `-1.png` hasil bug lama — buang.
- Semua commit di branch `feat/color-reference-library` BELUM di-push:
  405f202 → 282682f → 1574db8 → 952ab99 → 308bda0 → ad35e76 → 672f3b9 (+docs ini).
