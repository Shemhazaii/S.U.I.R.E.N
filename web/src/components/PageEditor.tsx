'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { apiUrl as svcUrl } from '@/lib/api';import { Button } from '@/components/ui/button';
import { X } from 'lucide-react';

type Pt = { x: number; y: number };

// engine TextBlock JSON (serde); we only edit lines + text + fixed_size, everything else round-trips
type Block = {
  lines: Pt[][];
  text: string;
  font_size?: number;
  fixed_size?: number | null; // per-box px override (null/undefined = auto-fit)
  [k: string]: unknown;
};

type Box = { x: number; y: number; w: number; h: number };

function bboxOf(block: Block): Box {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const quad of block.lines || []) {
    for (const p of quad || []) {
      if (p.x < minX) minX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.x > maxX) maxX = p.x;
      if (p.y > maxY) maxY = p.y;
    }
  }
  if (!isFinite(minX)) return { x: 40, y: 40, w: 220, h: 60 };
  return { x: minX, y: minY, w: maxX - minX, h: maxY - minY };
}

function withBox(block: Block, box: Box): Block {
  const old = bboxOf(block);
  const sx = old.w > 0 ? box.w / old.w : 1;
  const sy = old.h > 0 ? box.h / old.h : 1;
  const lines = (block.lines || []).map((quad) =>
    quad.map((p) => ({
      x: Math.round(box.x + (p.x - old.x) * sx),
      y: Math.round(box.y + (p.y - old.y) * sy),
    }))
  );
  return { ...block, lines };
}

type Opts = {
  font: string;
  size: number;
  fgOn: boolean;
  fg: string;
  outOn: boolean;
  out: string;
  outW: number;
};

// --- preview auto-fit: mirrors PngRenderer's manual-mode algorithm
// (inset clamp 3..12, max_fontsize fit at 3 lines, grow to 6/8 when far
// below the detected size, clamp 8..128, manual floor 15, line-height 1.2)
let mctx: CanvasRenderingContext2D | null = null;
function measureCtx(): CanvasRenderingContext2D | null {
  if (!mctx && typeof document !== 'undefined') {
    mctx = document.createElement('canvas').getContext('2d');
  }
  return mctx;
}

function wrapLines(text: string, font: string, maxWidth: number): string[] {
  const ctx = measureCtx();
  const out: string[] = [];
  if (!ctx) return out;
  ctx.font = font;
  for (const para of text.split('\n')) {
    const words = para.split(/\s+/).filter(Boolean);
    if (!words.length) {
      out.push('');
      continue;
    }
    let cur = '';
    for (const w of words) {
      const cand = cur ? cur + ' ' + w : w;
      if (!cur || ctx.measureText(cand).width <= maxWidth) {
        cur = cand;
      } else {
        out.push(cur);
        cur = w;
      }
    }
    out.push(cur);
  }
  return out;
}

function wrappedMetrics(text: string, font: string, maxWidth: number) {
  const ctx = measureCtx();
  if (!ctx) return null;
  ctx.font = font;
  const lines = wrapLines(text, font, maxWidth);
  let maxW = 0;
  for (const ln of lines) maxW = Math.max(maxW, ctx.measureText(ln).width);
  return { lines: lines.length, w: maxW };
}

function fitEngineFs(text: string, family: string, innerW: number, innerH: number, maxLines: number): number {
  const fits = (fs: number) => {
    const m = wrappedMetrics(text, `${fs}px ${family ? `"${family}"` : 'sans-serif'}`, innerW);
    if (!m) return false;
    return m.w <= innerW && m.lines * fs * 1.2 <= innerH && m.lines <= maxLines;
  };
  let low = 0;
  let high = 1;
  while (fits(high)) high *= 2;
  while (high - low > 1) {
    const mid = (low + high) / 2;
    if (fits(mid)) low = mid;
    else high = mid;
  }
  return low;
}

function insetOf(box: Box): number {
  return Math.min(12, Math.max(3, Math.min(box.w, box.h) * 0.07));
}

function engineFsForBlock(block: Block, opts: Opts, box: Box): number {
  const inset = insetOf(box);
  const innerW = Math.max(box.w - 2 * inset, 8);
  const innerH = Math.max(box.h - 2 * inset, 8);
  const text = block.text ?? '';
  const fsOf = (raw: number) => Math.max(15, Math.min(128, Math.max(8, Math.round(raw))));
  if (typeof block.fixed_size === 'number' && block.fixed_size > 0) return fsOf(block.fixed_size);
  if (opts.size > 0) return fsOf(opts.size);
  let fs = fitEngineFs(text, opts.font, innerW, innerH, 3);
  const detected = block.font_size ?? 0;
  if (fs + 6 < detected) fs = Math.max(fs, fitEngineFs(text, opts.font, innerW, innerH, 6));
  if (fs + 6 < detected) fs = Math.max(fs, fitEngineFs(text, opts.font, innerW, innerH, 8));
  return fsOf(fs);
}

export default function PageEditor({
  jobId,
  page,
  resultPath,
  onClose,
  onSaved,
}: {
  jobId: string;
  page: string;
  resultPath: string; // e.g. translated/010.png
  onClose: () => void;
  onSaved: () => void;
}) {
  const [blocks, setBlocks] = useState<Block[]>([]);
  const [natural, setNatural] = useState<{ w: number; h: number } | null>(null);
  const [imgV, setImgV] = useState(() => Date.now());
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [dirty, setDirty] = useState(false);
  // actual text-patch rectangles the engine painted on the last render
  const [rendered, setRendered] = useState<{ x: number; y: number; w: number; h: number }[]>([]);
  // preview-card offset from its bracket, in image px — pure UI state,
  // never saved, never affects render geometry
  const [previewOff, setPreviewOff] = useState<Record<number, { dx: number; dy: number }>>({});
  // canvas tools (Koharu-style): brush re-inpaint, marquee box, original toggle, undo
  const [mode, setMode] = useState<'edit' | 'brush' | 'marquee'>('edit');
  const [showOrig, setShowOrig] = useState(false);
  const [origName, setOrigName] = useState<string | null>(null);
  const [brushDirty, setBrushDirty] = useState(false);
  const [marqueeRect, setMarqueeRect] = useState<{ x: number; y: number; w: number; h: number } | null>(null);
  const undoStack = useRef<Block[][]>([]);
  const [undoN, setUndoN] = useState(0);
  const brushCanvasRef = useRef<HTMLCanvasElement>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement>(null);
  const dragPt = useRef<{ x: number; y: number } | null>(null);
  const [opts, setOpts] = useState<Opts>({
    font: '', // '' = default; values are exact families registered by the engine
    size: 0, // 0 = auto-fit ke kotak
    fgOn: false,
    fg: '#111111',
    outOn: false,
    out: '#000000',
    outW: 0, // 0 = lebar otomatis engine
  });
  const imgWrapRef = useRef<HTMLDivElement>(null);
  const [dispW, setDispW] = useState(0);
  // canvas measureText only matches the engine once the lettering fonts are
  // actually loaded in the browser; bump a version so previews recompute
  const [fontV, setFontV] = useState(0);
  useEffect(() => {
    if (typeof document === 'undefined' || !document.fonts) return;
    Promise.all([
      document.fonts.load('300 24px "Anime Ace v05"'),
      document.fonts.load('400 24px "Comic Shanns"'),
    ])
      .then(() => setFontV((v) => v + 1))
      .catch(() => {});
  }, []);

  const apiUrl = svcUrl(`/translations/batch/${jobId}`);

  const load = useCallback(async () => {
    setError('');
    undoStack.current = [];
    setUndoN(0);
    const res = await fetch(`${apiUrl}/blocks/${encodeURIComponent(page)}`);
    if (!res.ok) {
      setError('Gagal memuat blocks: ' + res.status);
      setBlocks([]);
      return;
    }
    const data = await res.json();
    setBlocks(Array.isArray(data) ? data : []);
    setPreviewOff({});
    setRendered([]);
    setDirty(false);
  }, [apiUrl, page]);

  useEffect(() => {
    load();
  }, [load]);

  // resolve the untouched scan for this page (stem match, ext may differ)
  useEffect(() => {
    let alive = true;
    setOrigName(null);
    fetch(`${apiUrl}/originals`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (!alive) return;
        const list: { name: string }[] = d?.originals ?? [];
        const stem = page.replace(/\.[^.]+$/, '');
        const hit = list.find((o) => o.name.replace(/\.[^.]+$/, '') === stem);
        if (hit) setOrigName(hit.name);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [apiUrl, page]);

  // keep overlay aligned with the rendered image
  useEffect(() => {
    const el = imgWrapRef.current;
    if (!el) return;
    const measure = () => setDispW(el.clientWidth);
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const scale = natural && dispW ? dispW / natural.w : 0;

  const patch = (idx: number, next: Block) => {
    setBlocks((bs) => bs.map((b, i) => (i === idx ? next : b)));
    setDirty(true);
    setRendered([]);
  };

  // option changes invalidate the last-render overlay (new geometry expected)
  function updateOpts(next: Opts) {
    setOpts(next);
    setRendered([]);
  }

  function addBlock() {
    const x = 60, y = 60, w = 240, h = 70;
    setBlocks((bs) => [
      ...bs,
      {
        lines: [[
          { x, y }, { x: x + w, y }, { x: x + w, y: y + h }, { x, y: y + h },
        ]],
        text: 'teks baru',
        font_size: 20,
      },
    ]);
    setDirty(true);
  }

  function pushUndo() {
    undoStack.current.push(blocks.map((b) => JSON.parse(JSON.stringify(b))));
    if (undoStack.current.length > 30) undoStack.current.shift();
    setUndoN(undoStack.current.length);
  }

  function undo() {
    const prev = undoStack.current.pop();
    setUndoN(undoStack.current.length);
    if (!prev) return;
    setBlocks(prev);
    setDirty(true);
    setRendered([]);
  }

  // paint one stroke segment on the visible brush layer AND the export mask
  function strokeTo(x: number, y: number) {
    const from = dragPt.current ?? { x, y };
    for (const [cv, style, alpha] of [
      [brushCanvasRef.current, '#ff3c3c', 0.45],
      [maskCanvasRef.current, '#ffffff', 1],
    ] as [HTMLCanvasElement | null, string, number][]) {
      if (!cv) continue;
      const ctx = cv.getContext('2d');
      if (!ctx) continue;
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = style;
      ctx.lineWidth = 28;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(from.x, from.y);
      ctx.lineTo(x, y);
      ctx.stroke();
    }
    dragPt.current = { x, y };
    setBrushDirty(true);
  }

  function clearBrush() {
    for (const cv of [brushCanvasRef.current, maskCanvasRef.current]) {
      if (!cv) continue;
      cv.getContext('2d')?.clearRect(0, 0, cv.width, cv.height);
    }
    dragPt.current = null;
    setBrushDirty(false);
  }

  async function applyBrush() {
    const mask = maskCanvasRef.current;
    if (!mask || !brushDirty) return;
    setBusy(true);
    setError('');
    try {
      const data = mask.toDataURL('image/png');
      const res = await fetch(`${apiUrl}/inpaint/${encodeURIComponent(page)}`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ mask: data }),
      });
      const body = await res.json().catch(() => null);
      if (!res.ok) {
        setError('Inpaint gagal: ' + (body?.error || res.status));
        return;
      }
      clearBrush();
      setImgV(Date.now());
      // repaint text over the freshly inpainted background
      await save();
    } finally {
      setBusy(false);
    }
  }

  function finishMarquee(x: number, y: number) {
    const start = dragPt.current;
    dragPt.current = null;
    setMarqueeRect(null);
    if (!start) return;
    const bx = Math.min(start.x, x), by = Math.min(start.y, y);
    const bw = Math.abs(x - start.x), bh = Math.abs(y - start.y);
    if (bw < 20 || bh < 15) return;
    pushUndo();
    setBlocks((bs) => [
      ...bs,
      {
        lines: [[
          { x: bx, y: by }, { x: bx + bw, y: by },
          { x: bx + bw, y: by + bh }, { x: bx, y: by + bh },
        ]],
        text: 'teks baru',
        font_size: 20,
      },
    ]);
    setDirty(true);
  }

  function overlayPos(e: React.PointerEvent): { x: number; y: number } {
    const rect = (e.target as HTMLElement).getBoundingClientRect();
    return { x: (e.clientX - rect.left) / scale, y: (e.clientY - rect.top) / scale };
  }

  async function save() {
    setBusy(true);
    setError('');
    const options: Record<string, unknown> = {};
    if (opts.font) options.font_family = opts.font;
    if (opts.size > 0) options.font_size = opts.size;
    if (opts.fgOn) options.fg_color = opts.fg;
    if (opts.outOn) {
      options.outline_color = opts.out;
      if (opts.outW > 0) options.outline_width = opts.outW;
    }
    const payload = Object.keys(options).length > 0 ? { blocks, options } : blocks;
    try {
      const res = await fetch(
        `${apiUrl}/render/${encodeURIComponent(page)}`,
        {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify(payload),
        }
      );
      const data = await res.json().catch(() => null);
      if (!res.ok) {
        setError('Render gagal: ' + (data?.error || res.status));
        return;
      }
      setRendered(Array.isArray(data?.renderedRects) ? data.renderedRects : []);
      setImgV(Date.now());
      setDirty(false);
      onSaved();
    } finally {
      setBusy(false);
    }
  }

  // paste-render in the browser: composite preview straight onto the
  // inpainted background via canvas, then upload — WYSIWYG by construction
  async function renderBrowser() {
    setBusy(true);
    setError('');
    try {
      if (typeof document !== 'undefined' && document.fonts) {
        await Promise.all([
          document.fonts.load(`300 24px "Anime Ace v05"`),
          document.fonts.load(`400 24px "Comic Shanns"`),
        ]).catch(() => {});
      }
      const bgRes = await fetch(`${apiUrl}/background/${encodeURIComponent(page)}`);
      if (!bgRes.ok) {
        setError('Background halaman tidak tersedia: ' + bgRes.status);
        return;
      }
      const bmp = await createImageBitmap(await bgRes.blob());
      const canvas = document.createElement('canvas');
      canvas.width = bmp.width;
      canvas.height = bmp.height;
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        setError('Canvas tidak tersedia di browser ini');
        return;
      }
      ctx.drawImage(bmp, 0, 0);
      for (const b of blocks) {
        const box = bboxOf(b);
        const fs = engineFsForBlock(b, opts, box);
        const fontStr = `${fs}px ${opts.font ? `"${opts.font}"` : 'sans-serif'}`;
        const inset = insetOf(box);
        const innerW = Math.max(box.w - 2 * inset, 8);
        const lines = wrapLines(b.text ?? '', fontStr, innerW);
        const lh = fs * 1.2;
        const totalH = lines.length * lh;
        const cx = box.x + box.w / 2;
        const cy = box.y + box.h / 2;
        ctx.font = fontStr;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'alphabetic';
        const fill = opts.fgOn ? opts.fg : '#111111';
        const outW = opts.outW > 0 ? opts.outW : Math.max(2, fs / 9);
        lines.forEach((ln, i) => {
          if (!ln) return;
          const y = cy - totalH / 2 + i * lh + lh * 0.78;
          if (opts.outOn) {
            ctx.strokeStyle = opts.out;
            ctx.lineWidth = outW * 2;
            ctx.lineJoin = 'round';
            ctx.miterLimit = 2;
            ctx.strokeText(ln, cx, y);
          }
          ctx.fillStyle = fill;
          ctx.fillText(ln, cx, y);
        });
      }
      const out = await new Promise<Blob | null>((res) => canvas.toBlob(res, 'image/png'));
      if (!out) {
        setError('Gagal membuat PNG dari canvas');
        return;
      }
      const res = await fetch(`${apiUrl}/translated/${encodeURIComponent(page)}`, {
        method: 'PUT',
        headers: { 'content-type': 'image/png' },
        body: out,
      });
      if (!res.ok) {
        const data = await res.json().catch(() => null);
        setError('Simpan gagal: ' + (data?.error || res.status));
        return;
      }
      setRendered([]);
      setImgV(Date.now());
      setDirty(false);
      onSaved();
    } catch (e) {
      setError('Render browser gagal: ' + String(e));
    } finally {
      setBusy(false);
    }
  }

  const boxes = useMemo(() => blocks.map(bboxOf), [blocks]);

  return (
    <div className="fixed inset-0 z-50 bg-background" onClick={onClose}>
      <div className="h-dvh flex flex-col" onClick={(e) => e.stopPropagation()}>
        {/* editor toolbar, same shell as the rest of the app */}
        <div className="h-12 shrink-0 border-b bg-card/50 px-3 flex items-center gap-2">
          <Button size="icon-sm" variant="ghost" aria-label="Tutup" onClick={onClose}>
            <X className="size-4" />
          </Button>
          <div className="text-sm font-medium truncate">Editor — halaman {page}</div>
          <div className="ml-auto flex gap-1.5">
            <Button size="sm" variant="outline" onClick={addBlock}>+ Tambah teks</Button>
            <Button size="sm" variant="outline" onClick={load}>Reset</Button>
            <Button size="sm" variant="secondary" onClick={renderBrowser} disabled={busy}
              title="composite preview langsung di browser (canvas), lalu simpan hasil — WYSIWYG 100% dengan preview">
              Render di browser
            </Button>
            <Button size="sm" onClick={save} disabled={busy}>
              {busy ? 'merender…' : 'Simpan & render'}
            </Button>
          </div>
        </div>

        <div className="flex-1 min-h-0 overflow-y-auto p-3 grid gap-2 content-start">
        <p className="text-xs text-muted-foreground">
          teks tiap kartu Preview = hasil terjemahan AI — koreksi langsung di kolomnya.
          Simpan & render menggambar ulang halaman tanpa OCR/translate ulang.
        </p>

        <div className="flex flex-wrap items-center gap-4 text-xs text-neutral-800 dark:text-neutral-200 border-b pb-2">
          <label className="flex items-center gap-1">
            Font
            <select
              value={opts.font}
              onChange={(e) => updateOpts({ ...opts, font: e.target.value })}
              className="border rounded px-1 py-0.5 bg-white dark:bg-neutral-900"
            >
              <option value="">Default</option>
              <option value="Anime Ace v05">Manga (Anime Ace)</option>
              <option value="Comic Shanns">Barat (Comic Shanns)</option>
            </select>
          </label>
          <label className="flex items-center gap-1">
            Ukuran
            <input
              type="number" min={0} max={200} placeholder="auto"
              value={opts.size || ''}
              onChange={(e) => updateOpts({ ...opts, size: Number(e.target.value) || 0 })}
              className="w-14 border rounded px-1 py-0.5 bg-white dark:bg-neutral-900"
              title="ukuran font px global (kosong = auto-fit; bisa di-override per box)"
            />
          </label>
          <label className="flex items-center gap-1">
            <input
              type="checkbox" checked={opts.fgOn}
              onChange={(e) => updateOpts({ ...opts, fgOn: e.target.checked })}
            />
            Warna teks
            <input
              type="color" value={opts.fg}
              onChange={(e) => updateOpts({ ...opts, fg: e.target.value })}
              className="w-7 h-6 border rounded"
            />
          </label>
          <label className="flex items-center gap-1">
            <input
              type="checkbox" checked={opts.outOn}
              onChange={(e) => updateOpts({ ...opts, outOn: e.target.checked })}
            />
            Outline
            <input
              type="color" value={opts.out}
              onChange={(e) => updateOpts({ ...opts, out: e.target.value })}
              className="w-7 h-6 border rounded"
            />
            <input
              type="number" min={0} max={20} placeholder="auto"
              value={opts.outW || ''}
              onChange={(e) => updateOpts({ ...opts, outW: Number(e.target.value) || 0 })}
              className="w-12 border rounded px-1 py-0.5 bg-white dark:bg-neutral-900"
              title="lebar outline px (kosong = otomatis)"
            />
          </label>
        </div>

        {error && <p className="text-sm text-red-500 mb-2">{error}</p>}
        {dirty && !busy && (
          <p className="text-xs text-amber-600 mb-2">ada perubahan belum dirender</p>
        )}

        <details className="mb-3 text-xs text-neutral-700 dark:text-neutral-300">
          <summary className="cursor-pointer select-none font-medium text-sky-700 dark:text-sky-400">
            ⓘ Text Placement — cara pakai
          </summary>
          <div className="mt-2 border border-sky-200 dark:border-sky-900 rounded p-3 bg-sky-50/60 dark:bg-sky-950/40 flex flex-col sm:flex-row gap-3">
            <div className="flex-1">
              <p className="mb-1">
                <b>Kurung biru (bracket)</b> di atas bubble = area penempatan teks yang
                sebenarnya. Geser lewat bar kecil di tepi atas, atau tarik
                <b> 8 titik handle</b> (sudut &amp; tengah sisi) untuk mengubah ukuran.
              </p>
              <p className="mb-1">
                Kartu <b>Preview</b> adalah editor teks melayang — geser strip-nya untuk
                memindahkannya; posisi kartu preview <b>tidak</b> memengaruhi hasil render.
                Garis putus-putus menghubungkan kartu dengan bracket, dan rect putus-putus
                di dalam bracket = batas aman teks (inset engine).
              </p>
              <p className="text-emerald-700 dark:text-emerald-400">
                ✓ Teks otomatis di-fit dan di-center di dalam bracket —
                preview di kartu identik dengan hasil render.
              </p>
            </div>
            <div className="shrink-0 w-40 h-24 relative mx-auto" aria-hidden>
              <div className="absolute inset-1 border border-sky-500 bg-sky-400/20 rounded" />
              <div className="absolute inset-4 border border-dashed border-sky-400 rounded flex items-center justify-center">
                <span className="text-[9px] text-sky-800 dark:text-sky-300">teks di-center</span>
              </div>
            </div>
          </div>
        </details>

        <div className="flex flex-wrap items-center gap-2 mb-2 text-xs">
          <button
            type="button"
            onClick={() => setShowOrig((v) => !v)}
            disabled={!origName}
            className="px-2 py-1 border rounded disabled:opacity-40"
            title="bandingkan dengan scan asli (tanpa inpaint/teks)"
          >
            {showOrig ? 'Tampilkan hasil' : 'Lihat scan asli'}
          </button>
          <button
            type="button"
            onClick={() => { setMode(mode === 'brush' ? 'edit' : 'brush'); dragPt.current = null; }}
            className={`px-2 py-1 border rounded ${mode === 'brush' ? 'bg-rose-600 text-white border-rose-600' : ''}`}
            title="lukis area yang mau di-repaint oleh model inpaint"
          >
            🖌 Rapikan area
          </button>
          <button
            type="button"
            onClick={() => { setMode(mode === 'marquee' ? 'edit' : 'marquee'); dragPt.current = null; }}
            className={`px-2 py-1 border rounded ${mode === 'marquee' ? 'bg-sky-600 text-white border-sky-600' : ''}`}
            title="tarik kotak di gambar untuk membuat kotak teks baru (balon yang terlewat OCR)"
          >
            ▭ Kotak teks
          </button>
          <button
            type="button"
            onClick={undo}
            disabled={undoN === 0}
            className="px-2 py-1 border rounded disabled:opacity-40"
          >
            ↩ Undo
          </button>
          {mode === 'brush' && (
            <>
              <button type="button" onClick={applyBrush} disabled={!brushDirty || busy}
                className="px-2 py-1 border rounded bg-emerald-600 text-white border-emerald-600 disabled:opacity-40">
                {busy ? 'Memproses…' : '✓ Terapkan inpaint'}
              </button>
              <button type="button" onClick={clearBrush} disabled={!brushDirty}
                className="px-2 py-1 border rounded disabled:opacity-40">
                ✕ Bersihkan
              </button>
              <span className="text-neutral-500">lukis coreng yang mau dihapus, lalu Terapkan</span>
            </>
          )}
        </div>

        <div ref={imgWrapRef} data-fontv={fontV} className="relative select-none touch-none">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={showOrig && origName
              ? `${apiUrl}/originals/${encodeURI(origName)}?v=${imgV}`
              : `${apiUrl}/pages/${encodeURI(resultPath)}?v=${imgV}`}
            alt={page}
            className="w-full rounded border"
            draggable={false}
            onLoad={(e) =>
              setNatural({
                w: e.currentTarget.naturalWidth,
                h: e.currentTarget.naturalHeight,
              })
            }
          />
          {natural && (
            <canvas
              ref={brushCanvasRef}
              width={natural.w}
              height={natural.h}
              className="absolute inset-0 w-full h-full"
              style={{
                zIndex: 40,
                pointerEvents: mode === 'edit' ? 'none' : 'auto',
                cursor: 'crosshair',
                touchAction: 'none',
              }}
              onPointerDown={(e) => {
                const pt = overlayPos(e);
                dragPt.current = pt;
                (e.target as HTMLElement).setPointerCapture(e.pointerId);
                if (mode === 'brush') strokeTo(pt.x, pt.y);
                else if (mode === 'marquee') setMarqueeRect({ x: pt.x, y: pt.y, w: 0, h: 0 });
              }}
              onPointerMove={(e) => {
                if (!dragPt.current) return;
                const pt = overlayPos(e);
                if (mode === 'brush') strokeTo(pt.x, pt.y);
                else if (mode === 'marquee') {
                  const s = dragPt.current;
                  setMarqueeRect({
                    x: Math.min(s.x, pt.x), y: Math.min(s.y, pt.y),
                    w: Math.abs(pt.x - s.x), h: Math.abs(pt.y - s.y),
                  });
                }
              }}
              onPointerUp={(e) => {
                const pt = overlayPos(e);
                if (mode === 'brush') dragPt.current = null;
                else if (mode === 'marquee') finishMarquee(pt.x, pt.y);
              }}
            />
          )}
          <canvas
            ref={maskCanvasRef}
            width={natural?.w ?? 0}
            height={natural?.h ?? 0}
            className="hidden"
          />
          {marqueeRect && scale > 0 && (
            <div
              className="absolute border-2 border-dashed border-sky-500 bg-sky-400/20 pointer-events-none"
              style={{
                left: marqueeRect.x * scale, top: marqueeRect.y * scale,
                width: marqueeRect.w * scale, height: marqueeRect.h * scale,
                zIndex: 45,
              }}
            />
          )}
          {scale > 0 &&
            blocks.map((b, i) => (
              <BlockBox
                key={i}
                block={b}
                box={boxes[i]}
                off={previewOff[i]}
                scale={scale}
                opts={opts}
                onChange={(next) => patch(i, next)}
                onOff={(o) => setPreviewOff((p) => ({ ...p, [i]: o }))}
                onDelete={() => {
                  pushUndo();
                  setBlocks((bs) => bs.filter((_, j) => j !== i));
                  setDirty(true);
                  setRendered([]);
                }}
              />
            ))}
          {scale > 0 &&
            rendered.map((r, i) => (
              <div
                key={'r' + i}
                className="absolute border border-dashed border-amber-500 pointer-events-none"
                style={{ left: r.x * scale, top: r.y * scale, width: r.w * scale, height: r.h * scale }}
                title="area yang benar-benar dirender engine"
              />
            ))}
        </div>
        </div>
      </div>
    </div>
  );
}

function BlockBox({
  block,
  box,
  off,
  scale,
  opts,
  onChange,
  onOff,
  onDelete,
}: {
  block: Block;
  box: Box;
  // preview-card offset relative to the bracket, in image px — UI-only,
  // never persisted, never affects rendering
  off: { dx: number; dy: number } | undefined;
  scale: number;
  opts: Opts;
  onChange: (b: Block) => void;
  onOff: (o: { dx: number; dy: number }) => void;
  onDelete: () => void;
}) {
  const left = box.x * scale;
  const top = box.y * scale;
  const width = Math.max(24, box.w * scale);
  const height = Math.max(24, box.h * scale);

  const [active, setActive] = useState(false);

  // preview mirrors the engine exactly: same auto-fit / pinned size, inner
  // box padding, line-height and font — so the card's text looks identical
  // to the final render; only its POSITION is free-floating
  const fsImg = engineFsForBlock(block, opts, box);
  const fontPx = Math.max(6, fsImg * scale);
  const insetPx = insetOf(box) * scale;
  const fontCss = opts.font ? `"${opts.font}"` : 'sans-serif';
  const metrics = wrappedMetrics(
    block.text ?? '',
    `${fontPx}px ${fontCss}`,
    Math.max(10, width - 2 * insetPx),
  );
  const stripH = 20;
  const previewH = Math.max(52, stripH + (metrics ? metrics.lines : 1) * fontPx * 1.2 + 8);

  // default: float the card just above the bracket, flipping below when
  // there is no room at the top edge of the image
  const dyDef = -(previewH / scale) - 12;
  const dx = off?.dx ?? 0;
  const dy = off?.dy ?? (box.y + dyDef >= 0 ? dyDef : box.h + 12 / scale);
  const px = left + dx * scale;
  const py = top + dy * scale;

  const drag = useRef<{
    mode: string;
    x: number;
    y: number;
    box: Box;
    block: Block;
    off: { dx: number; dy: number };
  } | null>(null);

  const onPointerDown = (mode: string) => (e: React.PointerEvent) => {
    e.preventDefault();
    e.stopPropagation();
    (e.target as Element).setPointerCapture(e.pointerId);
    setActive(true);
    drag.current = { mode, x: e.clientX, y: e.clientY, box, block, off: { dx, dy } };
  };

  const onPointerMove = (e: React.PointerEvent) => {
    if (!drag.current) return;
    const d = drag.current;
    const mvx = (e.clientX - d.x) / scale;
    const mvy = (e.clientY - d.y) / scale;
    // always map from the snapshot taken at pointerdown — the `block` prop
    // is already moved by earlier moves and would cancel them out
    if (d.mode === 'move') {
      // preview card floats freely; placement geometry is untouched
      onOff({ dx: d.off.dx + mvx, dy: d.off.dy + mvy });
      return;
    }
    if (d.mode === 'movebr') {
      onChange(withBox(d.block, { x: d.box.x + mvx, y: d.box.y + mvy, w: d.box.w, h: d.box.h }));
      return;
    }
    // 8-direction resize: edge chars n/s/e/w anchor the opposite side
    let { x, y, w, h } = d.box;
    if (d.mode.includes('e')) w = Math.max(30, d.box.w + mvx);
    if (d.mode.includes('w')) {
      w = Math.max(30, d.box.w - mvx);
      x = d.box.x + d.box.w - w;
    }
    if (d.mode.includes('s')) h = Math.max(24, d.box.h + mvy);
    if (d.mode.includes('n')) {
      h = Math.max(24, d.box.h - mvy);
      y = d.box.y + d.box.h - h;
    }
    onChange(withBox(d.block, { x, y, w, h }));
  };

  const onPointerUp = () => {
    drag.current = null;
  };

  const previewStyle: React.CSSProperties = {
    fontSize: fontPx,
    textAlign: 'center',
    lineHeight: 1.2,
    paddingLeft: insetPx,
    paddingRight: insetPx,
  };
  if (opts.font) previewStyle.fontFamily = fontCss;
  if (opts.fgOn) previewStyle.color = opts.fg;
  if (opts.outOn) {
    const o = Math.max(1, (opts.outW || 2) * scale);
    previewStyle.textShadow = [
      `${o}px 0 ${opts.out}`,
      `-${o}px 0 ${opts.out}`,
      `0 ${o}px ${opts.out}`,
      `0 -${o}px ${opts.out}`,
    ].join(', ');
  }

  // dashed connector: preview card bottom-center -> bracket top-center
  const ax = left + width / 2;
  const ay = top;
  const bx = px + width / 2;
  const by = py + previewH;
  const connLen = Math.hypot(bx - ax, by - ay);
  const connDeg = (Math.atan2(by - ay, bx - ax) * 180) / Math.PI;

  return (
    <>
      {/* placement bracket: the ACTUAL render target (block geometry) */}
      <div className="absolute pointer-events-none group/br" style={{ left, top, width, height }}>
        {/* L corners, unfilled so the artwork stays visible */}
        <div className="absolute -top-[3px] -left-[3px] w-5 h-5 border-t-[3px] border-l-[3px] border-sky-400" />
        <div className="absolute -top-[3px] -right-[3px] w-5 h-5 border-t-[3px] border-r-[3px] border-sky-400" />
        <div className="absolute -bottom-[3px] -left-[3px] w-5 h-5 border-b-[3px] border-l-[3px] border-sky-400" />
        <div className="absolute -bottom-[3px] -right-[3px] w-5 h-5 border-b-[3px] border-r-[3px] border-sky-400" />
        {/* slim grab bar to move the bracket itself */}
        <div
          className="absolute -top-[10px] left-1/4 right-1/4 h-[12px] bg-sky-400/80 rounded-full cursor-move pointer-events-auto"
          onPointerDown={onPointerDown('movebr')}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          title="geser area penempatan teks"
        />
        {/* safe text band (engine inset padding) */}
        <div
          className="absolute border border-dashed border-sky-400/70"
          style={{ left: insetPx, top: insetPx, right: insetPx, bottom: insetPx }}
          title="area teks aman (inset engine) — teks otomatis di-center di sini"
        />
        {active && (
          <span className="absolute -bottom-5 left-0 text-[9px] leading-none px-1 py-0.5 rounded bg-sky-600/90 text-white whitespace-nowrap">
            area penempatan teks
          </span>
        )}
        {/* 8 resize handles on the bracket */}
        {(
          [
            ['nw', '0%', '0%', 'nwse-resize'],
            ['n', '50%', '0%', 'ns-resize'],
            ['ne', '100%', '0%', 'nesw-resize'],
            ['e', '100%', '50%', 'ew-resize'],
            ['se', '100%', '100%', 'nwse-resize'],
            ['s', '50%', '100%', 'ns-resize'],
            ['sw', '0%', '100%', 'nesw-resize'],
            ['w', '0%', '50%', 'ew-resize'],
          ] as const
        ).map(([mode, xp, yp, cursor]) => (
          <div
            key={mode}
            className={
              'absolute w-3 h-3 rounded-[2px] border border-sky-500 pointer-events-auto ' +
              (mode === 'se' ? 'bg-sky-500' : 'bg-white hover:bg-sky-300 opacity-80')
            }
            style={{
              left: xp,
              top: yp,
              transform: 'translate(-50%, -50%)',
              cursor,
              zIndex: 2,
            }}
            onPointerDown={onPointerDown(mode)}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
          />
        ))}
      </div>

      {/* dashed visual guide: card -> bracket */}
      {connLen > 6 && (
        <div
          className="absolute pointer-events-none border-t border-dashed border-sky-400/80"
          style={{
            left: ax,
            top: ay,
            width: connLen,
            transform: `rotate(${connDeg}deg)`,
            transformOrigin: '0 50%',
          }}
        />
      )}

      {/* floating preview card — text editor; NOT a placement boundary */}
      <div
        className="absolute rounded-md border border-sky-500/80 bg-white/95 shadow-md"
        style={{ left: px, top: py, width, height: previewH, zIndex: 4 }}
        onPointerDown={() => setActive(true)}
      >
        <div
          className="h-5 cursor-move bg-sky-500/70 flex items-center justify-between gap-1 px-1 rounded-t"
          onPointerDown={onPointerDown('move')}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          title="geser kartu preview — posisi ini TIDAK memengaruhi penempatan teks"
        >
          <span className="text-white text-[10px] font-medium leading-none pointer-events-none">
            Preview
          </span>
          <span className="flex items-center gap-1">
            <input
              type="number"
              min={0}
              max={200}
              placeholder="auto"
              className="w-11 h-4 text-[10px] rounded bg-white/80 text-neutral-900 px-0.5 cursor-auto"
              value={block.fixed_size ?? ''}
              onChange={(e) => {
                const v = Number(e.target.value);
                onChange({ ...block, fixed_size: v > 0 ? v : null });
              }}
              onPointerDown={(e) => e.stopPropagation()}
              title="ukuran font px untuk blok ini (kosong = auto / ikut Ukuran global)"
            />
            <button
              className="text-white text-xs leading-none hover:text-red-300 cursor-pointer"
              onClick={onDelete}
              title="hapus blok"
            >
              ✕
            </button>
          </span>
        </div>
        <textarea
          value={block.text ?? ''}
          onChange={(e) => onChange({ ...block, text: e.target.value })}
          className="w-full bg-transparent border-0 outline-none resize-none text-neutral-900"
          style={{ ...previewStyle, height: previewH - stripH }}
        />
      </div>
    </>
  );
}
