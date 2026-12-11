'use client';

import { createContext, useCallback, useContext, useEffect, useState } from 'react';

export type Lang = 'id' | 'en';

const STRINGS = {
  id: {
    'app.title': 'Suiren Translate',
    'app.tagline': 'Upload halaman manga, terjemahkan, lalu poles lettering di editor.',
    'nav.logout': 'Keluar',
    'nav.lang': 'EN',

    'form.new': 'Terjemahkan baru',
    'form.drop.title': 'Letakkan file di sini, atau klik untuk memilih',
    'form.drop.hint': 'ZIP/CBZ (banyak halaman) atau gambar (satu halaman)',
    'form.from': 'Dari',
    'form.to': 'Ke',
    'form.translator': 'Translator',
    'form.font': 'Font lettering',
    'form.font.default': 'Default engine',
    'form.font.manga': 'Manga (Anime Ace)',
    'form.font.western': 'Barat (Comic Shanns)',
    'form.proofread': 'Proofread hasil terjemahan (lebih lama, perlu endpoint cloud)',
    'form.reviewGate': 'Tahan deteksi kurang yakin: teks low-confidence tidak di-inpaint otomatis, disimpen buat diedit manual',
    'form.ocr': 'Model OCR',
    'form.detector': 'Model Deteksi Teks',
    'form.detector.auto': 'Otomatis (DBNet, per baris teks)',
    'form.detector.rfdetr': 'RF-DETR (bubble utuh — lebih pas komik Barat)',
    'form.ocr.auto': 'Otomatis (ikuti bahasa sumber)',
    'form.ocr.manga': 'Manga OCR (Jepang/CJK)',
    'form.ocr.baberu': 'Baberu OCR (Jepang, lebih baru)',
    'form.ocr.hayai': 'Hayai OCR v2.7 (Jepang, paling akurat — unduhan ~630MB)',
    'form.ocr.tesseract': 'Tesseract (lettering Barat/Inggris)',
    'form.ocr.master': 'MASTER (Barat; butuh sidecar OCR)',
    'form.submit': 'Kirim ke antrean',
    'form.sending': 'Mengirim…',
    'form.batch': 'batch (banyak halaman)',
    'form.single': 'single page',
    'form.change': ' — klik untuk ganti',
    'form.err.nofile': 'Pilih file dulu (ZIP/CBZ untuk banyak halaman, gambar untuk satu)',
    'form.err.format': 'Format file tidak didukung — pakai ZIP/CBZ atau gambar.',
    'form.err.submit': 'Submit gagal',
    'form.err.byok': 'Isi Base URL endpoint cloud dulu.',
    'form.byok.base': 'Base URL (mis. https://openrouter.ai/api/v1)',
    'form.byok.key': 'API key',
    'form.byok.model': 'Model (opsional)',
    'models.title': 'Model offline (GGUF)',
    'models.hint': 'Mode lokal butuh llama-server + file GGUF. Unduh model di sini, lalu arahkan llama-server ke folder models pada storage.',
    'models.present': 'tersedia',
    'models.download': 'Unduh model',
    'models.downloading': 'Mengunduh…',
    'models.retry': 'Coba lagi',

    'wizard.title': 'Siapkan perangkat',
    'wizard.hint': 'Sekali jalan — setelah file terunduh, engine dan translator menyala otomatis tanpa restart.',
    'wizard.step1': '1 · File engine (deteksi teks, OCR, penghapus)',
    'wizard.step2': '2 · Model translator (offline, jalan di GPU/CPU-mu)',
    'wizard.step3': '3 · Status',
    'wizard.start': 'Mulai setup',
    'wizard.running': 'Mengunduh berurutan…',
    'wizard.autostart': 'Setelah unduhan selesai, app menjalankan semuanya sendiri.',
    'wizard.autostartWeb': 'Setelah unduhan selesai, jalankan ulang stack (run-all.sh) — model sudah siap.',
    'wizard.waitingStart': 'menyala…',
    'wizard.mtReady': 'Model translator sudah tersedia.',
    'wizard.byokalt': 'Punya endpoint cloud sendiri? Pilih Cloud (BYOK) di form — tanpa unduhan apa pun.',
    'wizard.noCatalog': 'Katalog model tidak tersedia dari service.',

    'jobs.title': 'Job',
    'jobs.running': 'berjalan',
    'jobs.allDone': 'semua selesai',
    'jobs.filter.all': 'Semua',
    'jobs.filter.running': 'Berjalan',
    'jobs.filter.done': 'Selesai',
    'jobs.empty': 'Belum ada job. Kirim file untuk mulai.',
    'jobs.emptyFilter': 'Tidak ada job di filter ini.',
    'jobs.waiting': 'menunggu status…',
    'jobs.pages': 'halaman',
    'jobs.failed': 'gagal',

    'login.username': 'Username',
    'login.password': 'Password',
    'login.submit': 'Masuk',
    'login.error': 'Login gagal',

    'footer.jobs': 'job tersimpan',
    'detail.back': 'Kembali',
    'detail.loading': 'memuat status…',
    'detail.download': 'Unduh ZIP',
    'detail.saved': 'File tersimpan.',
    'opt.ja': 'Jepang',
    'opt.zh': 'Mandarin',
    'opt.en': 'Inggris',
    'opt.ko': 'Korea',
    'opt.id': 'Indonesia',
    'opt.custom_openai': 'Hy-MT3 (lokal, terbaik)',
    'opt.offline': 'Offline (model lama)',
    'opt.byok': 'Cloud (BYOK)',
    'detail.pagesDone': 'selesai',
    'detail.failed': 'gagal',
    'detail.pages': 'halaman',
    'detail.close': 'Tutup',
    'page.preview': 'Pratinjau',
    'page.retried': 'Halaman sedang diproses ulang…',
    'model.device': 'Perangkat inferensi',
    'model.gpu': 'GPU',
    'model.cpu': 'CPU',
    'model.deviceHint': 'Ganti perangkat akan restart translator sebentar.',
    'engine.device': 'Perangkat engine',
    'engine.deviceHint':
      'GPU mempercepat deteksi/OCR/inpaint saat edit, tapi rebutan VRAM dengan model translate (model translate otomatis tidur setelah 2 menit idle).',
    'settings.title': 'Pengaturan',
    'settings.defaultFont': 'Font default',
    'settings.defaultFontHint': 'Dipakai untuk job baru; bisa diganti per job di form.',
    'settings.steps': 'Model per langkah',
    'settings.step.detector': 'Deteksi teks',
    'settings.step.ocr': 'OCR',
    'settings.step.inpaint': 'Penghapus teks',
    'settings.step.gguf': 'Model translate (lokal)',
    'settings.step.proofread': 'Proofread',
    'settings.step.render': 'Render',
    'settings.model.auto': 'Otomatis (terbaik)',
    'settings.model.mangaOcr': 'Manga OCR',
    'settings.model.proofreadSame': 'Sama dengan model translate',
    'settings.byok': 'BYOK — endpoint sendiri',
    'settings.byokHint':
      'API OpenAI-compatible sendiri untuk translate; tersimpan di aplikasi dan otomatis terisi saat memilih BYOK di form.',
    'settings.theme': 'Tema',
    'theme.night': 'Malam (manga-ink)',
    'theme.day': 'Siang (kertas)',
    'theme.glassy': 'Glassy (kaca)',
    'theme.cute': 'Cute (sakura)',
    'theme.synth': 'Synthwave',
    'status.api': 'API',
    'status.engine': 'Engine',
    'status.mt': 'Translator',
    'status.ok': 'tersambung',
    'status.down': 'terputus',

    'page.edit': 'Edit lettering',
    'page.editShort': 'Edit',
    'page.original': 'Lihat halaman asli',
    'page.retry': 'Render ulang',
    'page.editing': 'memuat editor…',
    'page.retryNoOrig': 'Original halaman ini sudah dibersihkan, tidak bisa retry',
    'page.retryFail': 'Retry gagal',
  },
  en: {
    'app.title': 'Suiren Translate',
    'app.tagline': 'Upload manga pages, translate them, then polish lettering in the editor.',
    'nav.logout': 'Log out',
    'nav.lang': 'ID',

    'form.new': 'New translation',
    'form.drop.title': 'Drop a file here, or click to choose',
    'form.drop.hint': 'ZIP/CBZ (multiple pages) or an image (single page)',
    'form.from': 'From',
    'form.to': 'To',
    'form.translator': 'Translator',
    'form.font': 'Lettering font',
    'form.font.default': 'Engine default',
    'form.font.manga': 'Manga (Anime Ace)',
    'form.font.western': 'Western (Comic Shanns)',
    'form.proofread': 'Proofread translation output (slower, needs cloud endpoint)',
    'form.reviewGate': 'Hold low-confidence detections: not auto-inpainted, kept for manual editing',
    'form.ocr': 'OCR model',
    'form.detector': 'Text Detector',
    'form.detector.auto': 'Auto (DBNet, per text line)',
    'form.detector.rfdetr': 'RF-DETR (whole bubbles — better for Western comics)',
    'form.ocr.auto': 'Auto (follows source language)',
    'form.ocr.manga': 'Manga OCR (Japanese/CJK)',
    'form.ocr.baberu': 'Baberu OCR (Japanese, newer)',
    'form.ocr.hayai': 'Hayai OCR v2.7 (Japanese, most accurate — ~630MB download)',
    'form.ocr.tesseract': 'Tesseract (Western/English lettering)',
    'form.ocr.master': 'MASTER (Western; requires OCR sidecar)',
    'form.submit': 'Send to queue',
    'form.sending': 'Sending…',
    'form.batch': 'batch (multiple pages)',
    'form.single': 'single page',
    'form.change': ' — click to change',
    'form.err.nofile': 'Pick a file first (ZIP/CBZ for many pages, image for one)',
    'form.err.format': 'Unsupported file format — use ZIP/CBZ or an image.',
    'form.err.submit': 'Submit failed',
    'form.err.byok': 'Fill in the cloud endpoint Base URL first.',
    'form.byok.base': 'Base URL (e.g. https://openrouter.ai/api/v1)',
    'form.byok.key': 'API key',
    'form.byok.model': 'Model (optional)',
    'models.title': 'Offline models (GGUF)',
    'models.hint': 'Local mode needs llama-server + a GGUF file. Download models here, then point llama-server at the models folder in storage.',
    'models.present': 'available',
    'models.download': 'Download model',
    'models.downloading': 'Downloading…',
    'models.retry': 'Retry',

    'wizard.title': 'Set up your device',
    'wizard.hint': 'One-time — once the files are downloaded, the engine and translator start automatically, no restart.',
    'wizard.step1': '1 · Engine files (text detection, OCR, inpainting)',
    'wizard.step2': '2 · Translator model (offline, runs on your GPU/CPU)',
    'wizard.step3': '3 · Status',
    'wizard.start': 'Start setup',
    'wizard.running': 'Downloading in sequence…',
    'wizard.autostart': 'Once downloads finish the app starts everything by itself.',
    'wizard.autostartWeb': 'Once downloads finish, restart the stack (run-all.sh) — the models are ready.',
    'wizard.waitingStart': 'starting…',
    'wizard.mtReady': 'Translator model already available.',
    'wizard.byokalt': 'Have your own cloud endpoint? Pick Cloud (BYOK) in the form — no downloads needed.',
    'wizard.noCatalog': 'The service did not expose a model catalog.',

    'jobs.title': 'Jobs',
    'jobs.running': 'running',
    'jobs.allDone': 'all done',
    'jobs.filter.all': 'All',
    'jobs.filter.running': 'Running',
    'jobs.filter.done': 'Done',
    'jobs.empty': 'No jobs yet. Send a file to get started.',
    'jobs.emptyFilter': 'No jobs match this filter.',
    'jobs.waiting': 'waiting for status…',
    'jobs.pages': 'pages',
    'jobs.failed': 'failed',

    'login.username': 'Username',
    'login.password': 'Password',
    'login.submit': 'Sign in',
    'login.error': 'Login failed',

    'footer.jobs': 'saved jobs',
    'detail.back': 'Back',
    'detail.loading': 'loading status…',
    'detail.download': 'Download ZIP',
    'detail.saved': 'File saved.',
    'opt.ja': 'Japanese',
    'opt.zh': 'Chinese',
    'opt.en': 'English',
    'opt.ko': 'Korean',
    'opt.id': 'Indonesian',
    'opt.custom_openai': 'Hy-MT3 (local, best)',
    'opt.offline': 'Offline (legacy model)',
    'opt.byok': 'Cloud (BYOK)',
    'detail.pagesDone': 'done',
    'detail.failed': 'failed',
    'detail.pages': 'pages',
    'detail.close': 'Close',
    'page.preview': 'Preview',
    'page.retried': 'Page re-queued for processing…',
    'model.device': 'Inference device',
    'model.gpu': 'GPU',
    'model.cpu': 'CPU',
    'model.deviceHint': 'Switching device briefly restarts the translator.',
    'engine.device': 'Engine device',
    'engine.deviceHint':
      'GPU speeds up detection/OCR/inpaint while editing but shares VRAM with the translation model (which auto-sleeps after 2 idle minutes).',
    'settings.title': 'Settings',
    'settings.defaultFont': 'Default font',
    'settings.defaultFontHint': 'Used for new jobs; still overridable per job in the form.',
    'settings.steps': 'Models per step',
    'settings.step.detector': 'Text detection',
    'settings.step.ocr': 'OCR',
    'settings.step.inpaint': 'Text eraser',
    'settings.step.gguf': 'Translation model (local)',
    'settings.step.proofread': 'Proofread',
    'settings.step.render': 'Render',
    'settings.model.auto': 'Auto (best)',
    'settings.model.mangaOcr': 'Manga OCR',
    'settings.model.proofreadSame': 'Same as translation model',
    'settings.byok': 'BYOK — your own endpoint',
    'settings.byokHint':
      'Your own OpenAI-compatible API for translation; stored in the app and prefilled when the form uses BYOK.',
    'settings.theme': 'Theme',
    'theme.night': 'Night (manga-ink)',
    'theme.day': 'Day (paper)',
    'theme.glassy': 'Glassy',
    'theme.cute': 'Cute (sakura)',
    'theme.synth': 'Synthwave',
    'status.api': 'API',
    'status.engine': 'Engine',
    'status.mt': 'Translator',
    'status.ok': 'connected',
    'status.down': 'down',

    'page.edit': 'Edit lettering',
    'page.editShort': 'Edit',
    'page.original': 'View original page',
    'page.retry': 'Re-render',
    'page.editing': 'loading editor…',
    'page.retryNoOrig': 'This page original was cleaned up; cannot retry',
    'page.retryFail': 'Retry failed',
  },
} as const;

export type TKey = keyof (typeof STRINGS)['id'];

interface I18nCtx {
  lang: Lang;
  t: (key: TKey) => string;
  toggle: () => void;
}

const Ctx = createContext<I18nCtx>({
  lang: 'id',
  t: (k) => STRINGS.id[k],
  toggle: () => {},
});

export function I18nProvider({ children }: { children: React.ReactNode }) {
  const [lang, setLang] = useState<Lang>('id');

  useEffect(() => {
    const saved = localStorage.getItem('ui-lang');
    if (saved === 'id' || saved === 'en') setLang(saved);
  }, []);

  const toggle = useCallback(() => {
    setLang((prev) => {
      const next: Lang = prev === 'id' ? 'en' : 'id';
      try {
        localStorage.setItem('ui-lang', next);
      } catch {
        /* private mode etc. */
      }
      return next;
    });
  }, []);

  const t = useCallback((key: TKey) => STRINGS[lang][key] ?? STRINGS.id[key], [lang]);

  return <Ctx.Provider value={{ lang, t, toggle }}>{children}</Ctx.Provider>;
}

export function useI18n() {
  return useContext(Ctx);
}
