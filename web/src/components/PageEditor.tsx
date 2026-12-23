'use client';

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';

import { apiUrl as svcUrl } from '@/lib/api';import { Button } from '@/components/ui/button';
import { FONTS } from '@/lib/fonts';

// extra lettering fonts beyond the two classic choices; codes are the exact
// engine-registered families ('Comic Shanns Regular' aliases to 'Comic Shanns'
// below, so it is not repeated)
const EXTRA_FONTS = FONTS.filter(
  (f) => !['none', 'Anime Ace v05', 'Comic Shanns Regular'].includes(f.code),
);
import {
  ArrowLeft, Check, ChevronDown, ChevronUp, CircleOff, Download, Eye, EyeOff,
  ListChecks, MousePointer2, Paintbrush, Play, Plus, Redo2, RotateCcw, Route as RouteIcon, Save, ScanText, Square, SquareDashed,
  Trash2, Undo2, Wand2, X,
} from 'lucide-react';

type Pt = { x: number; y: number };

// engine TextBlock JSON (serde); we edit lines + text + fixed_size + per-block
// style overrides (per-block typography), everything else round-trips
type Block = {
  lines: Pt[][];
  text: string;
  font_size?: number;
  fixed_size?: number | null; // per-box px override (null/undefined = auto-fit)
  // per-block style overrides; null/undefined = inherit the global options
  family?: string | null;
  italic?: boolean | null;
  weight?: number | null; // 700 = bold
  letter_spacing?: number | null; // px
  line_height?: number | null; // ratio of font size
  align?: string | null; // left | center | right
  fg_color?: [number, number, number] | null;
  bg_color?: [number, number, number] | null;
  bubble_polygon?: [number, number][] | null; // engine-computed bubble outline (display only)
  onomatopoeia?: boolean; // engine flag: SFX/onomatopoeia lettering (no balloon)
  angle?: number; // render rotation in degrees (from the detector; editable)
  skew_x?: number | null; // horizontal shear in degrees (manual 'morph')
  [k: string]: unknown;
};

type Box = { x: number; y: number; w: number; h: number };

// P5 routing overlay: routes/<page>.json as serialized by the engine
// (execute/route/mod.rs RouteReport; attempts carry P3+ telemetry)
type RouteAttempt = {
  action: string;
  region: [number, number, number, number];
  area: number;
  edge_mean?: number;
  dev_mean?: number;
  edge_ratio?: number;
  dev_ratio?: number;
  crop?: [number, number, number, number];
  painted?: number;
  ms?: number;
  result: string;
  post?: { edge_mean?: number; dev_mean?: number; edge_r?: number; dev_r?: number } | null;
};
type RouteReport = {
  requested: string;
  model: string;
  auto: boolean;
  tiered?: { filled: number; left: number } | null;
  path: string;
  windows?: { count: number; area: number; page_cost: number } | null;
  why: string[];
  evaluation?: {
    checked: number;
    failed: number;
    escalated: number;
    resolved: number;
    telea_filled: number;
    skipped?: string | null;
    attempts: RouteAttempt[];
  } | null;
};

// per-block style resolution (block beats global, same precedence as the engine)
function famOf(b: Block, opts: Opts): string {
  return (typeof b.family === 'string' && b.family) || opts.font;
}
function lhOf(b: Block): number {
  const v = Number(b.line_height);
  return v > 0 ? v : 1.2;
}
function lsOf(b: Block): number {
  const v = Number(b.letter_spacing);
  return Number.isFinite(v) ? v : 0;
}
function boldOf(b: Block): boolean {
  return Number(b.weight) >= 600;
}
function alignOf(b: Block): 'left' | 'center' | 'right' {
  return b.align === 'left' || b.align === 'right' ? b.align : 'center';
}
function fillOf(b: Block, opts: Opts): string {
  const c = b.fg_color;
  if (Array.isArray(c) && c.length === 3) return `rgb(${c[0]},${c[1]},${c[2]})`;
  return opts.fgOn ? opts.fg : '#111111';
}
function fontStrOf(fs: number, b: Block, opts: Opts): string {
  const fam = famOf(b, opts);
  return `${b.italic ? 'italic ' : ''}${boldOf(b) ? '700 ' : ''}${fs}px ${fam ? `"${fam}"` : 'sans-serif'}`;
}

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

function wrapLines(text: string, font: string, maxWidth: number, ls = 0): string[] {
  const ctx = measureCtx();
  const out: string[] = [];
  if (!ctx) return out;
  ctx.font = font;
  // ctx.letterSpacing shifts measured widths exactly like the engine's
  // letter_spacing attr; cast: the property is newer than the DOM lib types
  (ctx as CanvasRenderingContext2D & { letterSpacing: string }).letterSpacing = ls ? `${ls}px` : '0px';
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

function wrappedMetrics(text: string, font: string, maxWidth: number, ls = 0) {
  const ctx = measureCtx();
  if (!ctx) return null;
  ctx.font = font;
  (ctx as CanvasRenderingContext2D & { letterSpacing: string }).letterSpacing = ls ? `${ls}px` : '0px';
  const lines = wrapLines(text, font, maxWidth, ls);
  let maxW = 0;
  for (const ln of lines) maxW = Math.max(maxW, ctx.measureText(ln).width);
  return { lines: lines.length, w: maxW };
}

function fitEngineFs(text: string, family: string, innerW: number, innerH: number, maxLines: number, ls = 0, lh = 1.2): number {
  const fits = (fs: number) => {
    const m = wrappedMetrics(text, `${fs}px ${family ? `"${family}"` : 'sans-serif'}`, innerW, ls);
    if (!m) return false;
    return m.w <= innerW && m.lines * fs * lh <= innerH && m.lines <= maxLines;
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
  const fam = famOf(block, opts);
  const ls = lsOf(block);
  const lh = lhOf(block);
  const fsOf = (raw: number) => Math.max(15, Math.min(128, Math.max(8, Math.round(raw))));
  if (typeof block.fixed_size === 'number' && block.fixed_size > 0) return fsOf(block.fixed_size);
  if (opts.size > 0) return fsOf(opts.size);
  let fs = fitEngineFs(text, fam, innerW, innerH, 3, ls, lh);
  const detected = block.font_size ?? 0;
  if (fs + 6 < detected) fs = Math.max(fs, fitEngineFs(text, fam, innerW, innerH, 6, ls, lh));
  if (fs + 6 < detected) fs = Math.max(fs, fitEngineFs(text, fam, innerW, innerH, 8, ls, lh));
  return fsOf(fs);
}

// jobId -> (page key -> last blocks whose save failed). Module-level so it
// survives the PageEditor remount that happens on every page switch.
const failedSaves = new Map<string, Map<string, Block[]>>();
function failedFor(job: string): Map<string, Block[]> {
  let m = failedSaves.get(job);
  if (!m) {
    m = new Map();
    failedSaves.set(job, m);
  }
  return m;
}

export default function PageEditor({
  jobId,
  page,
  resultPath,
  pageList,
  onSwitch,
  onClose,
  onSaved,
  kind,
  onDownload,
  initialFont,
}: {
  jobId: string;
  page: string;
  resultPath: string; // e.g. translated/010.png
  pageList?: { key: string; name: string }[]; // sibling pages for the rail
  onSwitch?: (item: { key: string; name: string }) => void;
  onClose: () => void;
  onSaved: () => void;
  kind?: 'batch' | 'single';
  onDownload?: (path: string, fileName: string) => void;
  // font chosen on the upload form (job.fontFamily); the engine rendered the
  // first pass with it, so the editor must start from it too — otherwise the
  // panel shows "Default" and the first save silently drops the font
  initialFont?: string;
}) {
  const [blocks, setBlocks] = useState<Block[]>([]);
  const [natural, setNatural] = useState<{ w: number; h: number } | null>(null);
  const [imgV, setImgV] = useState(() => Date.now());
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [dirty, setDirty] = useState(false);
  // actual text-patch rectangles the engine painted on the last render
  const [rendered, setRendered] = useState<{ x: number; y: number; w: number; h: number }[]>([]);
  // canvas tools: brush re-inpaint, marquee box, original toggle, undo
  const [mode, setMode] = useState<'edit' | 'brush' | 'fill' | 'wand' | 'marquee' | 'ocr'>('edit');
  const [showOrig, setShowOrig] = useState(false);
  const [origName, setOrigName] = useState<string | null>(null);
  const [brushDirty, setBrushDirty] = useState(false);
  // rectangle selections painted for the generative-fill tool; kept as
  // first-class objects so they can be dragged, resized via corner
  // brackets, and deleted before being applied to the mask
  const [fillRects, setFillRects] = useState<{ x: number; y: number; w: number; h: number }[]>([]);
  const rectDrag = useRef<{
    ri: number; kind: 'move' | 'nw' | 'ne' | 'sw' | 'se';
    sx: number; sy: number; orig: { x: number; y: number; w: number; h: number };
  } | null>(null);
  // floating fill panel: anchored near the newest box, draggable by header
  const [panelPos, setPanelPos] = useState<{ x: number; y: number } | null>(null);
  const panelDrag = useRef<{ sx: number; sy: number; ox: number; oy: number } | null>(null);
  // generative fill options for the brush (sent with /inpaint)
  const [fillModel, setFillModel] = useState('flux2_klein');
  const [fillPrompt, setFillPrompt] = useState('');
  // P5 route overlay: what the router escalated/repaired per region
  const [routeOn, setRouteOn] = useState(false);
  const [route, setRoute] = useState<RouteReport | null>(null);
  const [routeSel, setRouteSel] = useState<RouteAttempt | null>(null);
  const [routeModel, setRouteModel] = useState('lama_large');
  // brush cosmetics + wand tolerance (Koharu-style selective painting)
  const [brushColor, setBrushColor] = useState('#ff3c3c');
  const [brushSize, setBrushSize] = useState(28);
  const [wandTol, setWandTol] = useState(30);
  // stage-subset runner: re-run only the checked pipeline stages in place
  // (engine edits its own blocks/background artifacts), per page or all pages
  const [stagePanel, setStagePanel] = useState(false);
  // dropdown anchored to the Tahap toolbar button; click outside closes it
  const stageMenuRef = useRef<HTMLDivElement | null>(null);
  const stagePanelRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    if (!stagePanel) return;
    const h = (ev: MouseEvent) => {
      const t = ev.target as Node;
      const inTrigger = stageMenuRef.current?.contains(t);
      const inPanel = stagePanelRef.current?.contains(t);
      if (!inTrigger && !inPanel) setStagePanel(false);
    };
    document.addEventListener('mousedown', h);
    return () => document.removeEventListener('mousedown', h);
  }, [stagePanel]);
  const [stageSel, setStageSel] = useState({ detect: false, ocr: false, translate: false, inpaint: false, render: false });
  // Koharu-style: free stage selection with NO forced chain — the engine
  // always runs in pipeline order (detect → OCR → inpaint → translate),
  // inpaint brings its own detection when the page has no boxes, and pages
  // without text just skip inpaint/translate instead of failing the run.
  const STAGES = ['detect', 'ocr', 'inpaint', 'translate', 'render'] as const;
  function toggleStage(k: (typeof STAGES)[number], on: boolean) {
    setStageSel((s) => ({ ...s, [k]: on }));
  }
  const [stageScope, setStageScope] = useState<'page' | 'all'>('page');
  const [stageBusy, setStageBusy] = useState(false);
  const [stageProg, setStageProg] = useState('');
  // Tahap-panel model picks ('' = keep the job's stored pipeline config)
  const [stageTranslator, setStageTranslator] = useState('');
  const [stageInpaintModel, setStageInpaintModel] = useState('');
  // LLM proofread pass (per-page second translator pass). Off by default:
  // it roughly halves batch throughput; batch runs follow Koharu behavior.
  const [stageProofread, setStageProofread] = useState(false);
  // SFX policy per Tahap run (engine default = auto/romanize).
  const [stageSfxMode, setStageSfxMode] = useState('auto');
  // Target language override per Tahap run ('' = the job's submit-time
  // language). Render also picks translations by this code, so it rides
  // along on every pass once chosen.
  const [stageLang, setStageLang] = useState('');
  // Snapshot inpaint model stored on the project at import time — Tahap's
  // "default job" silently uses THIS, not the Fill panel's model. Show it
  // so a QwenEdit/FLUX snapshot can't masquerade as the fast LaMa path.
  const [jobInpainter, setJobInpainter] = useState<string | null>(null);
  useEffect(() => {
    if (stagePanel && jobInpainter === null) {
      fetch(svcUrl(`/translations/batch/${jobId}`))
        .then((r) => r.json())
        .then((j) => setJobInpainter(String(j?.inpainter ?? j?.inpaintModel ?? '?')))
        .catch(() => setJobInpainter('?'));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [stagePanel, jobId]);
  const [marqueeRect, setMarqueeRect] = useState<{ x: number; y: number; w: number; h: number } | null>(null);
  // region re-OCR tool: engine output lines + popup state
  const [ocrBusy, setOcrBusy] = useState(false);
  const [ocrErr, setOcrErr] = useState('');
  const [ocrLines, setOcrLines] = useState<({ x: number; y: number; w: number; h: number; src: string; trans: string }[]) | null>(null);
  // History entry: blocks snapshot + (only for background-repainting ops)
  // an object URL of the background bitmap taken BEFORE the op. Brush
  // inpaint / generative fill / page retry capture the background so undo
  // can push it back to the server; text edits stay blocks-only.
  const undoStack = useRef<HistorySnap[]>([]);
  const [undoN, setUndoN] = useState(0);
  const redoStack = useRef<HistorySnap[]>([]);
  const [redoN, setRedoN] = useState(0);
  // right-click context menu (the browser/webview menu is suppressed on the
  // canvas; inputs keep their native menu for copy/paste)
  const [ctxMenu, setCtxMenu] = useState<{ x: number; y: number } | null>(null);
  const brushCanvasRef = useRef<HTMLCanvasElement>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement>(null);
  const dragPt = useRef<{ x: number; y: number } | null>(null);
  // --- canvas UX: zoom/pan, layer rail, selection, hide ---
  // zoom is an ABSOLUTE px scale (1 = 100%); 0 = not measured yet (fit-width)
  const [zoom, setZoom] = useState(0);
  const scrollRef = useRef<HTMLDivElement>(null);
  // canvas-area wrapper = the offset parent of the fill panel / tool strip;
  // panel anchoring must be measured against THIS box, not the image
  const canvasAreaRef = useRef<HTMLDivElement>(null);
  // latest page prop — shared instance across page switches, so async work
  // must check whether it still belongs to the visible page
  const livePageRef = useRef(String(page));
  livePageRef.current = String(page);
  const panRef = useRef<{ x: number; y: number; sl: number; st: number } | null>(null);
  // Space held = temporary pan, also left-drag on empty canvas
  const spaceRef = useRef(false);
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (e.code !== 'Space') return;
      const t = e.target as HTMLElement | null;
      if (t && (t.tagName === 'TEXTAREA' || t.tagName === 'INPUT' || t.isContentEditable)) return;
      spaceRef.current = true;
      setSpaceHeld(true);
      e.preventDefault(); // never page-scroll while the editor owns Space
    };
    const up = (e: KeyboardEvent) => {
      if (e.code === 'Space') {
        spaceRef.current = false;
        setSpaceHeld(false);
      }
    };
    window.addEventListener('keydown', down);
    window.addEventListener('keyup', up);
    return () => {
      window.removeEventListener('keydown', down);
      window.removeEventListener('keyup', up);
    };
  }, []);
  const [selected, setSelected] = useState<number | null>(null);
  const [hidden, setHidden] = useState<Set<number>>(new Set());
  // bubble (balloon) layers: pinned highlight from the Layers panel, per-bubble
  // eye toggles, and a global "show all outlines" switch
  const [bubbleHi, setBubbleHi] = useState<number | null>(null);
  const [bubblesOn, setBubblesOn] = useState<Set<number>>(new Set());
  const [showBubbles, setShowBubbles] = useState(false);
  // pan UX: Space-held grab cursor + active-pan grabbing cursor
  const [spaceHeld, setSpaceHeld] = useState(false);
  const [panning, setPanning] = useState(false);
  // live-composite canvas + cached base bitmaps (WYSIWYG editor core)
  const compositeRef = useRef<HTMLCanvasElement>(null);
  const bgBmp = useRef<ImageBitmap | null>(null);
  const transBmp = useRef<ImageBitmap | null>(null);
  const origBmp = useRef<ImageBitmap | null>(null);
  const [bmpV, setBmpV] = useState(0);
  const clampZoom = (z: number) => Math.min(3, Math.max(0.1, z));

  async function loadBmp(url: string): Promise<ImageBitmap | null> {
    try {
      const r = await fetch(url);
      if (!r.ok) return null;
      return await createImageBitmap(await r.blob());
    } catch {
      return null;
    }
  }
  const [opts, setOpts] = useState<Opts>({
    font: initialFont && initialFont !== 'none'
      ? (initialFont === 'Comic Shanns Regular' ? 'Comic Shanns' : initialFont)
      : '', // '' = default; values are exact families registered by the engine
    size: 0, // 0 = auto-fit ke kotak
    fgOn: false,
    fg: '#111111',
    outOn: true,
    out: '#ffffff',
    outW: 0, // 0 = lebar otomatis engine
  });
  const imgWrapRef = useRef<HTMLDivElement>(null);
  const [dispW, setDispW] = useState(0);
  // viewport of the canvas scroller — drives the pan padding below
  const [viewSize, setViewSize] = useState({ w: 0, h: 0 });
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const m = () => setViewSize({ w: el.clientWidth, h: el.clientHeight });
    m();
    const ro = new ResizeObserver(m);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  // canvas measureText only matches the engine once the lettering fonts are
  // actually loaded in the browser; bump a version so previews recompute
  const [fontV, setFontV] = useState(0);
  useEffect(() => {
    if (typeof document === 'undefined' || !document.fonts) return;
    Promise.all([
      // every @font-face family in globals.css (weights vary per family —
      // an unloaded/failed load just falls back, the version bump is the point)
      ...['Anime Ace v05', 'Comic Shanns', 'Anime Ace v3', 'Bangers', 'Passion One',
          'Graduate', 'Comic Neue', 'Patrick Hand', 'Kalam'].flatMap((fam) =>
        [300, 700].map((w) => document.fonts.load(`${w} 24px "${fam}"`))),
    ])
      .then(() => setFontV((v) => v + 1))
      .catch(() => {});
  }, []);

  const apiUrl = svcUrl(`/translations/batch/${jobId}`);

  // keepHistory: page retry reloads the artifacts but must NOT clear the
  // undo history — undoing a retry is exactly restoring the pre-retry
  // background + blocks captured before it was dispatched.
  const load = useCallback(async (keepHistory = false) => {
    setError('');
    if (!keepHistory) {
      dropSnaps(undoStack.current);
      dropSnaps(redoStack.current);
      setUndoN(0);
      setRedoN(0);
    }
    setSelected(null);
    setHidden(new Set());
    // cache:'no-store' + ?v: WebKitGTK otherwise serves this URL from its
    // disk-persistent heuristic cache and the editor keeps showing the
    // PREVIOUS run's blocks (old language) after every stage translate.
    const res = await fetch(`${apiUrl}/blocks/${encodeURIComponent(page)}?v=${Date.now()}`, { cache: 'no-store' });
    blocksVersion.current = res.headers.get('x-blocks-version') || '';
    if (!res.ok) {
      setError('Gagal memuat blocks: ' + res.status);
      setBlocks([]);
      return;
    }
    const data = await res.json();
    setBlocks(Array.isArray(data) ? data : []);
    setRendered([]);
    setDirty(false);
    // pages saved before the engine emitted bubble outlines: ask the engine
    // (cheap, no re-render) to compute them, then reload the blocks once
    const arr: Block[] = Array.isArray(data) ? data : [];
    const key = `${jobId}@${page}`;
    if (
      arr.length > 0 &&
      arr.some((b) => !b.onomatopoeia && !Array.isArray(b.bubble_polygon)) &&
      !bubblesTriedRef.current.has(key)
    ) {
      bubblesTriedRef.current.add(key);
      fetch(`${apiUrl}/bubbles/${encodeURIComponent(page)}`, { method: 'POST' })
        .then((r) => (r.ok ? load() : undefined))
        .catch(() => undefined);
    }
  }, [apiUrl, page, jobId]);

  const bubblesTriedRef = useRef<Set<string>>(new Set());

  useEffect(() => {
    load();
  }, [load]);

  // Ctrl/⌘+wheel zoom anchored at the CURSOR on BOTH axes (native listener:
  // React's onWheel is passive and cannot preventDefault browser zoom).
  // The anchor (image-space point under the cursor) is stored and re-applied
  // in a layout effect for ~250ms — NOT a one-shot rAF: padX/padY/viewSize
  // re-commits (scrollbar appear/displace oscillation) shift the canvas AFTER
  // the first commit, and a single rAF correction then drifts toward a corner.
  const zoomAnchorRef = useRef<{ t0: number; ix: number; iy: number; x: number; y: number } | null>(null);
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      if (!(e.ctrlKey || e.metaKey)) return;
      e.preventDefault();
      const cur = zoom || 1;
      const nz = clampZoom(cur * (e.deltaY < 0 ? 1.12 : 1 / 1.12));
      if (nz === cur) return;
      const wrap = imgWrapRef.current;
      if (!wrap) { setZoom(nz); return; }
      const wr = wrap.getBoundingClientRect();
      // image-space point under the cursor (wrap spans exactly the image)
      const ix = (e.clientX - wr.left) / cur;
      const iy = (e.clientY - wr.top) / cur;
      zoomAnchorRef.current = { t0: performance.now(), ix, iy, x: e.clientX, y: e.clientY };
      setZoom(nz);
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [zoom]);

  useLayoutEffect(() => {
    const a = zoomAnchorRef.current;
    if (!a) return;
    if (performance.now() - a.t0 > 250) {
      zoomAnchorRef.current = null;
      return;
    }
    const el = scrollRef.current;
    const wrap = imgWrapRef.current;
    if (!el || !wrap) return;
    const wr = wrap.getBoundingClientRect();
    const cur = zoom || 1;
    // shift scroll so the anchored image point lands back under the cursor
    el.scrollLeft += wr.left + a.ix * cur - a.x;
    el.scrollTop += wr.top + a.iy * cur - a.y;
  }, [zoom, viewSize, natural]);

  function selectBlock(i: number) {
    setSelected(i);
    const el = scrollRef.current;
    if (el && scale > 0 && boxes[i]) {
      const b = boxes[i];
      el.scrollTo({
        left: (b.x + b.w / 2) * scale - el.clientWidth / 2,
        top: (b.y + b.h / 2) * scale - el.clientHeight / 2,
        behavior: 'smooth',
      });
    }
  }

  function toggleHidden(i: number) {
    setHidden((h) => {
      const n = new Set(h);
      if (n.has(i)) n.delete(i);
      else n.add(i);
      return n;
    });
    setDirty(true);
    setRendered([]);
  }

  function moveLayer(i: number, dir: -1 | 1) {
    const j = i + dir;
    if (j < 0 || j >= blocks.length) return;
    pushUndo();
    setBlocks((bs) => {
      const n = [...bs];
      [n[i], n[j]] = [n[j], n[i]];
      return n;
    });
    setHidden((h) => {
      const n = new Set<number>();
      for (const k of h) n.add(k === i ? j : k === j ? i : k);
      return n;
    });
    setSelected(j);
    setDirty(true);
    setRendered([]);
  }

  // floating style bar: patch one block's style fields
  function patchStyle(i: number, p: Partial<Block>) {
    pushUndo();
    setBlocks((bs) => bs.map((b, k) => (k === i ? { ...b, ...p } : b)));
    setDirty(true);
    setRendered([]);
  }

  function toggleBubbleOn(i: number) {
    setBubblesOn((s) => {
      const n = new Set(s);
      if (n.has(i)) n.delete(i);
      else n.add(i);
      return n;
    });
  }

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

  // Live display width derived SYNCHRONOUSLY from `zoom` (not the ResizeObserver
  // dispW, which lags one commit behind): padX/padY and the canvas column width
  // must land in the SAME render as the new wrap width, or the flex re-centering
  // shifts the image AFTER cursor-anchored zoom adjusted the scroll (the
  // "zoom jumps to a corner" bug).
  const dNow = natural ? (zoom ? Math.round(natural.w * zoom) : dispW) : 0;
  const hNow = natural && dNow ? Math.round(dNow * (natural.h / natural.w)) : 0;

  // When zoomed past the viewport, pad the canvas so panning can go past the
  // image edge (content always reachable to the center) instead of hitting
  // the scroller edge at the image border.
  const contentH = natural && dispW ? dispW * (natural.h / natural.w) : 0;
  const padX = dNow && viewSize.w && dNow + 24 > viewSize.w ? Math.round((dNow - viewSize.w) / 2 + 120) : 12;
  const padY = hNow && viewSize.h && hNow + 24 > viewSize.h ? Math.round((hNow - viewSize.h) / 2 + 120) : 12;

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
    pushUndo(); // a freshly added box must be undoable like every other edit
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

  // History entry: blocks snapshot + optional pre-op background bitmap URL
  type HistorySnap = { blocks: Block[]; bg: string | null };

  function copyBlocks(bs: Block[]) {
    return bs.map((b) => JSON.parse(JSON.stringify(b)) as Block);
  }

  // current server background as an object URL, for history entries that
  // capture the pre-op bitmap (null = no background / fetch failed)
  async function snapshotBg(): Promise<string | null> {
    try {
      const r = await fetch(`${apiUrl}/background/${encodeURIComponent(page)}`);
      return r.ok ? URL.createObjectURL(await r.blob()) : null;
    } catch {
      return null;
    }
  }

  function dropSnaps(stack: HistorySnap[]) {
    for (const s of stack) if (s.bg) URL.revokeObjectURL(s.bg);
    stack.length = 0;
  }

  function pushSnap(snap: HistorySnap) {
    undoStack.current.push(snap);
    if (undoStack.current.length > 30) {
      const old = undoStack.current.shift();
      if (old?.bg) URL.revokeObjectURL(old.bg);
    }
    setUndoN(undoStack.current.length);
    dropSnaps(redoStack.current);
    setRedoN(0);
  }

  function pushUndo() {
    pushSnap({ blocks: copyBlocks(blocks), bg: null });
  }

  // Push a snapshot's background back to the editor-priority copy
  // (translated/backgrounds); the GET chain serves it first, so the very
  // next base reload shows the restored pixels.
  async function restoreBg(url: string): Promise<boolean> {
    try {
      const blob = await (await fetch(url)).blob();
      const res = await fetch(`${apiUrl}/background/${encodeURIComponent(page)}`, {
        method: 'PUT',
        headers: { 'content-type': 'image/png' },
        body: blob,
      });
      if (!res.ok) {
        setError('Undo background gagal: ' + res.status);
        return false;
      }
      setImgV(Date.now());
      await loadBases();
      return true;
    } catch (e) {
      setError('Undo background gagal: ' + String(e));
      return false;
    }
  }

  async function undo() {
    const prev = undoStack.current.pop();
    setUndoN(undoStack.current.length);
    if (!prev) return;
    // the redo entry must be able to repaint the background too when this
    // undo carries one
    const redoBg = prev.bg ? await snapshotBg() : null;
    redoStack.current.push({ blocks: copyBlocks(blocks), bg: redoBg });
    setRedoN(redoStack.current.length);
    if (prev.bg) await restoreBg(prev.bg);
    setBlocks(prev.blocks);
    setDirty(true);
    setRendered([]);
  }

  async function redo() {
    const next = redoStack.current.pop();
    setRedoN(redoStack.current.length);
    if (!next) return;
    const undoBg = next.bg ? await snapshotBg() : null;
    undoStack.current.push({ blocks: copyBlocks(blocks), bg: undoBg });
    setUndoN(undoStack.current.length);
    if (next.bg) await restoreBg(next.bg);
    setBlocks(next.blocks);
    setDirty(true);
    setRendered([]);
  }

  function deleteBlock(i: number) {
    pushUndo();
    setBlocks((bs) => bs.filter((_, j) => j !== i));
    setDirty(true);
    setRendered([]);
    setSelected(null);
  }

  function fitWidth() {
    const el = scrollRef.current;
    if (el && natural) setZoom(clampZoom(Math.min(1, (el.clientWidth - 28) / natural.w)));
  }

  // global editor shortcuts; inert while typing in a text field
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (t && (t.tagName === 'TEXTAREA' || t.tagName === 'INPUT' || t.isContentEditable)) return;
      const mod = e.ctrlKey || e.metaKey;
      if (mod && !e.altKey) {
        const k = e.key.toLowerCase();
        if (k === 'z') { e.preventDefault(); if (e.shiftKey) void redo(); else void undo(); return; }
        if (k === 'y') { e.preventDefault(); void redo(); return; }
        if (k === 's') { e.preventDefault(); if (!busy) void save(); return; }
        return; // leave the rest (Ctrl+wheel zoom etc.) alone
      }
      switch (e.key) {
        case 'Delete':
        case 'Backspace':
          if (selected != null) { e.preventDefault(); deleteBlock(selected); }
          break;
        case 'v': case 'V': setMode('edit'); dragPt.current = null; break;
        case 'b': case 'B': setMode(mode === 'brush' ? 'edit' : 'brush'); dragPt.current = null; break;
        case 'm': case 'M': setMode(mode === 'marquee' ? 'edit' : 'marquee'); dragPt.current = null; break;
        case 'w': case 'W': setMode(mode === 'wand' ? 'edit' : 'wand'); dragPt.current = null; break;
        case 'o': case 'O': {
          const on = mode !== 'ocr';
          setMode(on ? 'ocr' : 'edit');
          dragPt.current = null;
          if (on && !showOrig && origName) setShowOrig(true); // OCR reads the original scan
          break;
        }
        case 'Escape':
          if (ctxMenu) { setCtxMenu(null); }
          else if (ocrLines || ocrErr) { setOcrLines(null); setOcrErr(''); }
          else if (selected != null) setSelected(null);
          else if (mode !== 'edit') setMode('edit');
          break;
        case '+': case '=': setZoom((z) => clampZoom((z || 1) * 1.25)); break;
        case '-': setZoom((z) => clampZoom((z || 1) / 1.25)); break;
        case '0': fitWidth(); break;
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  // context menu closes on any click outside it (capture phase: before the
  // canvas pointerdown handlers run) or on Escape (global keymap above)
  useEffect(() => {
    if (!ctxMenu) return;
    const close = (e: PointerEvent) => {
      const el = e.target as HTMLElement | null;
      if (el && el.closest('[data-ctxmenu]')) return;
      setCtxMenu(null);
    };
    window.addEventListener('pointerdown', close, true);
    return () => window.removeEventListener('pointerdown', close, true);
  }, [ctxMenu]);

  // paint one stroke segment on the visible brush layer AND the export mask
  function strokeTo(x: number, y: number) {
    const from = dragPt.current ?? { x, y };
    for (const [cv, style, alpha] of [
      [brushCanvasRef.current, brushColor, 0.45],
      [maskCanvasRef.current, '#ffffff', 1],
    ] as [HTMLCanvasElement | null, string, number][]) {
      if (!cv) continue;
      const ctx = cv.getContext('2d');
      if (!ctx) continue;
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = style;
      ctx.lineWidth = brushSize;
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
    setFillRects([]);
  }

  // Magic wand: flood-select the same-colored region around the click
  // (Koharu-style). Selection paints the export mask (white) AND the
  // visible tint layer (picked brush color); Shift+klik subtracts.
  function wandSelect(x: number, y: number, subtract: boolean) {
    const base = compositeRef.current;
    const mask = maskCanvasRef.current;
    const vis = brushCanvasRef.current;
    if (!base || !mask || !vis) return;
    const w = base.width, h = base.height;
    const px = Math.round(x), py = Math.round(y);
    if (w === 0 || px < 0 || py < 0 || px >= w || py >= h) return;
    const bctx = base.getContext('2d');
    const mctx = mask.getContext('2d');
    const vctx = vis.getContext('2d');
    if (!bctx || !mctx || !vctx) return;
    const sd = bctx.getImageData(0, 0, w, h).data;
    const si = (py * w + px) * 4;
    const sr = sd[si], sg = sd[si + 1], sb = sd[si + 2];
    const limit = wandTol * 3; // sum of |dr|+|dg|+|db|
    const seen = new Uint8Array(w * h);
    const stack: number[] = [py * w + px];
    seen[py * w + px] = 1;
    while (stack.length) {
      const p = stack.pop() as number;
      const cx = p % w;
      const cy = (p / w) | 0;
      const cand = [
        cx > 0 ? p - 1 : -1,
        cx < w - 1 ? p + 1 : -1,
        cy > 0 ? p - w : -1,
        cy < h - 1 ? p + w : -1,
      ];
      for (const np of cand) {
        if (np < 0 || seen[np]) continue;
        const i = np * 4;
        if (Math.abs(sd[i] - sr) + Math.abs(sd[i + 1] - sg) + Math.abs(sd[i + 2] - sb) > limit) continue;
        seen[np] = 1;
        stack.push(np);
      }
    }
    const mImg = mctx.getImageData(0, 0, w, h);
    const vImg = vctx.getImageData(0, 0, w, h);
    const md = mImg.data, vd = vImg.data;
    const cr = parseInt(brushColor.slice(1, 3), 16) || 255;
    const cg = parseInt(brushColor.slice(3, 5), 16) || 60;
    const cb = parseInt(brushColor.slice(5, 7), 16) || 60;
    let touched = false;
    for (let p = 0; p < seen.length; p++) {
      if (!seen[p]) continue;
      touched = true;
      const i = p * 4;
      if (subtract) {
        md[i + 3] = 0;
        vd[i + 3] = 0;
      } else {
        md[i] = 255; md[i + 1] = 255; md[i + 2] = 255; md[i + 3] = 255;
        vd[i] = cr; vd[i + 1] = cg; vd[i + 2] = cb; vd[i + 3] = 110;
      }
    }
    if (!touched) return;
    mctx.putImageData(mImg, 0, 0);
    vctx.putImageData(vImg, 0, 0);
    setBrushDirty(true);
  }

  // fill-box dragging: body moves, corners resize (L-bracket handles)
  function startRectDrag(
    e: React.PointerEvent,
    ri: number,
    kind: 'move' | 'nw' | 'ne' | 'sw' | 'se',
  ) {
    if (e.button !== 0) return; // right button opens the context menu
    e.stopPropagation();
    rectDrag.current = { ri, kind, sx: e.clientX, sy: e.clientY, orig: { ...fillRects[ri] } };
    (e.target as HTMLElement).setPointerCapture(e.pointerId);
  }
  function moveRectDrag(e: React.PointerEvent) {
    const d = rectDrag.current;
    if (!d || !scale) return;
    const dx = (e.clientX - d.sx) / scale;
    const dy = (e.clientY - d.sy) / scale;
    setFillRects((rs) => rs.map((r, i) => {
      if (i !== d.ri) return r;
      let { x, y, w, h } = d.orig;
      if (d.kind === 'move') {
        x += dx; y += dy;
      } else {
        if (d.kind.includes('w')) { x += dx; w -= dx; }
        if (d.kind.includes('e')) w += dx;
        if (d.kind.includes('n')) { y += dy; h -= dy; }
        if (d.kind.includes('s')) h += dy;
        if (w < 12) { if (d.kind.includes('w')) x = d.orig.x + d.orig.w - 12; w = 12; }
        if (h < 12) { if (d.kind.includes('n')) y = d.orig.y + d.orig.h - 12; h = 12; }
      }
      return { x, y, w, h };
    }));
  }
  function endRectDrag() {
    rectDrag.current = null;
  }

  async function applyBrush() {
    const mask = maskCanvasRef.current;
    if (!mask || !brushDirty) return;
    setBusy(true);
    setError('');
    const t0 = Date.now();
    const gen = mode === 'fill' || mode === 'wand';
    const toastText = gen ? 'Generative fill berjalan…' : 'Inpaint LaMa berjalan…';
    const toastFallback = gen ? 'model generatif — 5–30 detik per window' : 'patch cepat';
    setToast({ text: toastText, sub: toastFallback });
    // First use of a generative model lazy-downloads several GB of weights;
    // the engine mirrors that progress onto the job view, so poll it here —
    // otherwise the user watches a frozen spinner through a ~20 min fetch.
    const stageIv = setInterval(() => {
      void liveStage().then((s) => {
        const dl = s?.stage === 'model_download';
        const el = Math.round((Date.now() - t0) / 1000);
        setToast({
          text: dl ? 'Menyiapkan model…' : toastText,
          sub: s?.stage ? undefined : toastFallback,
          ...liveBar(s, el),
        });
      });
    }, 2500);
    try {
      // undo anchor: pre-op blocks + background (the inpaint repaints the
      // background server-side; undo must be able to push it back)
      const snap: HistorySnap = { blocks: copyBlocks(blocks), bg: await snapshotBg() };
      // fill boxes join the mask only at apply time (they are live
      // drag/resize objects until then; brush strokes stay painted live)
      if (mode === 'fill' && fillRects.length) {
        const mctx = mask.getContext('2d');
        if (mctx) {
          mctx.globalAlpha = 1;
          mctx.fillStyle = '#ffffff';
          for (const r of fillRects) mctx.fillRect(r.x, r.y, r.w, r.h);
        }
      }
      const data = mask.toDataURL('image/png');
      const res = await fetch(`${apiUrl}/inpaint/${encodeURIComponent(page)}`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          mask: data,
          // brush strokes stay the cheap LaMa patch; rectangle selections in
          // fill mode go to the generative model picked in the panel
          model: gen ? fillModel : 'lama',
          ...(fillPrompt.trim() ? { prompt: fillPrompt.trim() } : {}),
        }),
      });
      const body = await res.json().catch(() => null);
      if (!res.ok) {
        setError('Inpaint gagal: ' + (body?.error || res.status));
        return;
      }
      clearBrush();
      pushSnap(snap);
      setToast({
        text: gen ? 'Generative fill diterapkan' : 'Inpaint diterapkan',
        sub: `${Math.round((Date.now() - t0) / 1000)} detik`,
      });
      setTimeout(() => setToast(null), 3000);
      setImgV(Date.now()); // refetch background bitmap (engine repainted it)
      await loadBases();
      // upload the composite over the freshly inpainted background
      await save();
    } finally {
      clearInterval(stageIv);
      setBusy(false);
    }
  }

  // ---------------------------------------------------------------- P5 route overlay
  // The engine persists one RouteReport per page after every stage inpaint
  // (auto AND manual — manual just records the resolved path). The overlay
  // draws what the ROUTER escalated/fallbacked per region; clicking a box
  // opens details + a per-region model re-pick that reuses the existing
  // /inpaint endpoint (manual stroke semantics: exact region mask, no
  // cascade — the user's pick always wins).
  useEffect(() => {
    if (!routeOn) return;
    let dead = false;
    void (async () => {
      try {
        const r = await fetch(`${apiUrl}/routes/${encodeURIComponent(page)}`);
        if (!r.ok) { setRoute(null); return; }
        const j = (await r.json()) as RouteReport;
        if (!dead) setRoute(j);
      } catch {
        if (!dead) setRoute(null);
      }
    })();
    return () => { dead = true; };
  }, [routeOn, page, apiUrl, imgV]);

  const reinpaintRegion = useCallback(async (a: RouteAttempt) => {
    if (!natural || busy) return;
    const t0 = Date.now();
    setBusy(true);
    try {
      const [x0, y0, x1, y1] = a.region;
      const c = document.createElement('canvas');
      c.width = natural.w; c.height = natural.h;
      const cx = c.getContext('2d');
      if (!cx) return;
      cx.fillStyle = '#ffffff';
      cx.fillRect(x0, y0, Math.max(1, x1 - x0), Math.max(1, y1 - y0));
      const res = await fetch(`${apiUrl}/inpaint/${encodeURIComponent(page)}`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ mask: c.toDataURL('image/png'), model: routeModel }),
      });
      const body = await res.json().catch(() => null);
      if (!res.ok) {
        setError('Re-inpaint region gagal: ' + (body?.error || res.status));
        return;
      }
      setToast({
        text: 'Region di-reinpaint (' + routeModel + ')',
        sub: `${Math.round((Date.now() - t0) / 1000)} detik`,
      });
      setTimeout(() => setToast(null), 3000);
      setImgV(Date.now());
      await loadBases();
    } finally {
      setBusy(false);
    }
  }, [apiUrl, busy, natural, page, routeModel]);

  function finishMarquee(x: number, y: number) {
    const start = dragPt.current;
    dragPt.current = null;
    setMarqueeRect(null);
    if (!start) return;
    const bx = Math.min(start.x, x), by = Math.min(start.y, y);
    const bw = Math.abs(x - start.x), bh = Math.abs(y - start.y);
    if (bw < 20 || bh < 15) return;
    if (mode === 'ocr') {
      void runOcrRegion(bx, by, bw, bh);
      return;
    }
    if (mode === 'fill') {
      setFillRects((rs) => [...rs, { x: bx, y: by, w: bw, h: bh }]);
      setBrushDirty(true);
      // Dock the panel next to the newest box unless the user moved it.
      // Must be anchored in CANVAS-AREA coords (the panel's offset parent),
      // derived from the box's on-screen rect — image coords pushed the
      // panel outside the container near page edges, so it read as "menu
      // disappears" after drawing the box first.
      if (!panelPos && scale) {
        const scr = scrollRef.current;
        const host = canvasAreaRef.current;
        const pw = 296, ph = 330;
        if (scr && host) {
          const sr = scr.getBoundingClientRect();
          const hr = host.getBoundingClientRect();
          const bxS = sr.left - hr.left + bx * scale - scr.scrollLeft;
          const byS = sr.top - hr.top + by * scale - scr.scrollTop;
          let px = bxS;
          let py = byS + bh * scale + 8; // below the box
          if (py + ph > hr.height - 4) py = Math.max(4, byS - ph - 8); // no room below -> above
          px = Math.max(4, Math.min(px, hr.width - pw - 4));
          py = Math.max(4, Math.min(py, hr.height - ph - 4));
          setPanelPos({ x: px, y: py });
        } else {
          setPanelPos({ x: 56, y: 24 });
        }
      }
      return;
    }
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

  // Region re-OCR (engine): select area on the original scan -> detector + OCR
  // + translator run on just that crop; lines come back with page coordinates.
  async function runOcrRegion(x: number, y: number, w: number, h: number) {
    setOcrBusy(true);
    setOcrErr('');
    setOcrLines(null);
    try {
      const res = await fetch(`${apiUrl}/ocr/${encodeURIComponent(page)}`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ x, y, w, h }),
      });
      const body = await res.json().catch(() => null);
      if (!res.ok) {
        setOcrErr(body?.error || `OCR gagal (${res.status})`);
        return;
      }
      setOcrLines(Array.isArray(body?.lines) ? body.lines : []);
    } catch (e) {
      setOcrErr('OCR area gagal: ' + e);
    } finally {
      setOcrBusy(false);
    }
  }

  function insertOcrLine(line: { x: number; y: number; w: number; h: number; src: string; trans: string }) {
    pushUndo();
    const bx = Math.round(line.x), by = Math.round(line.y);
    const bw = Math.max(8, Math.round(line.w)), bh = Math.max(8, Math.round(line.h));
    let idx = -1;
    setBlocks((bs) => {
      idx = bs.length;
      return [
        ...bs,
        {
          lines: [[
            { x: bx, y: by }, { x: bx + bw, y: by },
            { x: bx + bw, y: by + bh }, { x: bx, y: by + bh },
          ]],
          text: (line.trans || line.src || '').trim() || 'teks',
          source_text: (line.src || '').trim() || undefined,
          font_size: Math.max(12, Math.min(64, Math.round(bh / 2))),
        },
      ];
    });
    setDirty(true);
    setRendered([]);
    setSelected(idx);
    setOcrLines((ls) => (ls || []).filter((l) => l !== line));
  }

  function overlayPos(e: React.PointerEvent): { x: number; y: number } {
    const rect = (e.target as HTMLElement).getBoundingClientRect();
    return { x: (e.clientX - rect.left) / scale, y: (e.clientY - rect.top) / scale };
  }

  // re-translate THIS page end-to-end by the engine (OCR + inpaint + translate
  // + render). Dispatch is queued; we poll the page file's mtime until the
  // engine rewrites it, then refresh base images + blocks.
  const [retrying, setRetrying] = useState(false);
  // Corner toast with live stage feedback for long editor actions (page
  // retranslate, generative fill, engine render) — a silent busy spinner
  // used to be the only signal during multi-minute GPU runs.
  const [toast, setToast] = useState<null | { text: string; sub?: string; pct?: number; barL?: string; barR?: string }>(null);
  // x-blocks-version of the last blocks load; echoed on every write so the
  // service can reject (409) a save that would clobber newer engine blocks.
  const blocksVersion = useRef('');
  function stageLabel(s?: string): string {
    switch (s) {
      case 'preprocess': return 'persiapan';
      case 'detect': return 'deteksi teks';
      case 'ocr': return 'OCR';
      case 'upscale': return 'upscale';
      case 'translate': return 'terjemahan';
      case 'decensor': return 'decensor';
      case 'inpaint': return 'inpaint';
      case 'render': return 'render';
      case 'model_download': return 'unduh bobot model';
      default: return s || 'berjalan';
    }
  }
  function fmtBytes(n?: number): string {
    if (!n || n <= 0) return '0 MB';
    const gb = n / 1e9;
    if (gb >= 0.1) return gb.toFixed(1).replace(/\.0$/, '') + ' GB';
    return Math.max(1, Math.round(n / 1e6)) + ' MB';
  }
  // Poll the mirrored job view while a long editor op runs: engine stages
  // (and first-use weight downloads with byte progress) land there via the
  // service. Returns null when the record is gone → caller falls back to
  // elapsed seconds. Batch routes 404 on the bare path (kind=="single"
  // gate), so probe batch first and fall through to single.
  async function liveStage(): Promise<{ stage?: string; detail?: string; cur?: number; tot?: number } | null> {
    for (const p of [`/translations/batch/${jobId}`, `/translations/${jobId}`]) {
      try {
        const res = await fetch(svcUrl(p));
        if (!res.ok) continue;
        const d = await res.json().catch(() => null);
        if (!d) continue;
        const j = d.job ?? d;
        if (j.currentStage === undefined && j.currentStep === undefined) continue;
        return {
          stage: j.currentStage ?? undefined,
          detail: j.progressDetail ?? undefined,
          cur: j.currentStep,
          tot: j.currentTotalSteps,
        };
      } catch {
        /* try next shape */
      }
    }
    return null;
  }
  // Koharu-style Activity card data from a liveStage() snapshot: percentage
  // + left/right sub-lines. Model downloads get byte % and a live MB/s rate
  // (measured between polls); pipeline stages get the current stage and,
  // when the mirror carries counters, a step/page fraction.
  const dlSpeed = useRef<{ t: number; c: number; r?: string } | null>(null);
  function liveBar(
    s: Awaited<ReturnType<typeof liveStage>>,
    elapsed: number,
  ): { pct?: number; barL?: string; barR?: string } {
    const right = `berjalan ${elapsed}s`;
    if (!s?.stage) return { barR: right };
    if (s.stage === 'model_download') {
      if (s.cur === undefined || !s.tot) return { barR: right };
      const now = Date.now();
      const p = dlSpeed.current;
      let rate = p?.r;
      if (p && now > p.t && s.cur >= p.c) {
        const bps = ((s.cur - p.c) * 1000) / (now - p.t);
        if (bps > 0) rate = `${fmtBytes(Math.round(bps))}/s`;
      }
      dlSpeed.current = { t: now, c: s.cur, r: rate };
      return {
        pct: Math.min(99, Math.max(1, Math.round((s.cur / s.tot) * 100))),
        barL: `${fmtBytes(s.cur)} dari ${fmtBytes(s.tot)}${s.detail ? ` · ${s.detail}` : ''}`,
        barR: rate ? `${rate} · ${elapsed}s` : right,
      };
    }
    const lbl = `tahap: ${stageLabel(s.stage)}`;
    if (s.cur && s.tot)
      return {
        pct: Math.min(99, Math.max(1, Math.round((s.cur / s.tot) * 100))),
        barL: `${lbl} · ${s.cur}/${s.tot}`,
        barR: right,
      };
    return { barL: lbl, barR: right };
  }
  // Resolve the CURRENT result image name for this page instead of trusting
  // the static prop. Single jobs rewrite the flat root <stem>.png on retry and
  // create translated/<page>.png on WYSIWYG save, all while the original
  // translated.png goes stale; batch jobs keep translated/<page>.png. Watch
  // every same-stem candidate (never backgrounds/blocks/originals) and take
  // the newest — so retry, render, and save all repaint the canvas correctly.
  async function resolveResultName(): Promise<string> {
    try {
      const res = await fetch(`${apiUrl}/pages`);
      const d = await res.json().catch(() => null);
      const stem = page.replace(/\.[^.]+$/, '');
      let best: { name: string; t: number } | null = null;
      for (const p of d?.pages || []) {
        const n: string = p.name;
        if (/(^|\/)(backgrounds|blocks|originals)\//.test(n)) continue;
        const parts = n.split('/');
        let s: string;
        if (parts.length === 2 && parts[0] === 'translated') {
          s = parts[1].replace(/\.[^.]+$/, '');
        } else if (parts.length === 1) {
          const bn = parts[0].replace(/\.[^.]+$/, '');
          // flat single root: translated.png / input.png belong to the page
          s = bn === 'translated' || bn === 'input' ? stem : bn;
        } else {
          continue;
        }
        if (s !== stem) continue;
        if (!best || (p.modifiedAt ?? 0) > best.t) best = { name: n, t: p.modifiedAt ?? 0 };
      }
      return best?.name ?? resultPath;
    } catch {
      return resultPath;
    }
  }


  // run ONLY the checked pipeline stages, in place: the engine edits its
  // own artifacts (blocks JSON / background PNG) and nothing else is
  // redone — detection redo without a full retry, re-OCR after box edits,
  // re-translate edited source text, re-inpaint every text box. Scope can
  // be this page or every page (sequenced one page at a time).
  async function runStages() {
    const stages = STAGES.filter((s) => stageSel[s]);
    if (!stages.length || stageBusy || busy || retrying) return;
    // Model-pass batching (Koharu-style residency): run each stage group
    // over ALL pages before moving on, so the heavy model for a pass loads
    // ONCE for the whole project instead of thrashing llama<->TRT per page
    // (each swap alone costs ~15-20 s on 8 GB cards). Engine order is
    // detect → ocr → inpaint → translate; detect+ocr share TRT sessions.
    const passes: (typeof STAGES)[number][][] = [];
    for (const group of [['detect', 'ocr'] as const, ['inpaint'] as const, ['translate'] as const, ['render'] as const]) {
      const sel = group.filter((s) => stageSel[s]);
      if (sel.length) passes.push([...sel]);
    }
    const targets =
      stageScope === 'all' && pageList && pageList.length > 1
        ? pageList.map((p) => p.key)
        : [page];
    setStageBusy(true);
    setError('');
    let failed = '';
    let stagePoll: ReturnType<typeof setInterval> | null = null;
    const t0 = Date.now();
    let stepDone = 0;
    const totalSteps = passes.length * targets.length;
    const stepPct = () =>
      totalSteps > 1 ? { pct: Math.min(99, Math.round((stepDone / totalSteps) * 100)) } : {};
    try {
      for (const pass of passes) {
        for (let i = 0; i < targets.length; i++) {
          const base = `${pass.map(stageLabel).join(' → ')} · ${i + 1}/${targets.length}`;
          setStageProg(base);
          setToast({
            text: `${pass.map(stageLabel).join(' → ')}`,
            barL: `halaman ${i + 1}/${targets.length}`,
            ...stepPct(),
          });
          if (stagePoll) clearInterval(stagePoll);
          // live stage mirror: the engine's model_download bytes + current
          // stage land on the job view (same chain the fill toast uses)
          stagePoll = setInterval(() => {
            fetch(apiUrl, { cache: 'no-store' })
              .then((r) => r.json())
              .then((j) => {
                const st: string = j?.currentStage || '';
                const el = Math.round((Date.now() - t0) / 1000);
                if (st === 'model_download') {
                  const mb = (n: unknown) => Math.round((Number(n) || 0) / 1048576);
                  const frac = j.currentTotalSteps ? ` ${mb(j.currentStep)}/${mb(j.currentTotalSteps)} MB` : '';
                  setStageProg(`${base} · unduh model${frac}${j.progressDetail ? ` (${String(j.progressDetail).slice(0, 42)})` : ''}`);
                  setToast({
                    text: 'Menyiapkan model…',
                    ...liveBar(
                      { stage: st, detail: j.progressDetail, cur: j.currentStep, tot: j.currentTotalSteps },
                      el,
                    ),
                  });
                } else if (st) {
                  setStageProg(`${base} · ${st}`);
                  setToast({
                    text: `${pass.map(stageLabel).join(' → ')}`,
                    barL: `${stageLabel(st)} · halaman ${i + 1}/${targets.length}`,
                    barR: `berjalan ${el}s`,
                    ...stepPct(),
                  });
                }
              })
              .catch(() => {});
          }, 4000);
          const isCurrent = targets[i] === page;
          // undo anchor for the CURRENT page only (a snapshot of another
          // page's state would not restore correctly from this canvas)
          const snap: HistorySnap | null = isCurrent
            ? { blocks: copyBlocks(blocks), bg: await snapshotBg() }
            : null;
          const body: Record<string, unknown> = { stages: pass };
          if (stageTranslator && pass.includes('translate')) body.translator = stageTranslator;
          if (pass.includes('translate')) body.proofread = stageProofread;
          if (pass.includes('translate')) body.sfxMode = stageSfxMode;
          if (stageLang) body.targetLang = stageLang;
          if (pass.includes('inpaint')) {
            // explicit Tahap picker wins; empty = the job's stored inpainter.
            // The fill panel's model must NOT hijack stage runs (a Tahap
            // inpaint silently downloading FLUX is a support ticket).
            if (stageInpaintModel) body.inpaintModel = stageInpaintModel;
            if (fillPrompt.trim()) body.prompt = fillPrompt.trim();
          }
          try {
            const res = await fetch(`${apiUrl}/stage/${encodeURIComponent(targets[i])}`, {
              method: 'POST',
              headers: { 'content-type': 'application/json' },
              body: JSON.stringify(body),
            });
            const data = await res.json().catch(() => null);
            if (!res.ok) {
              const msg = data?.error || res.status;
              failed = typeof msg === 'string' && msg.includes('aborted')
                ? 'dihentikan user'
                : `${targets[i]}: ${msg}`;
              if (snap?.bg) URL.revokeObjectURL(snap.bg);
              break;
            }
          } catch {
            failed = `${targets[i]}: jaringan terputus`;
            if (snap?.bg) URL.revokeObjectURL(snap.bg);
            break;
          }
          stepDone++;
          if (snap) pushSnap(snap);
          if (isCurrent) {
            await loadBases();
            setImgV(Date.now());
          }
        }
        if (failed) break;
      }
    } finally {
      if (stagePoll) clearInterval(stagePoll);
      setStageBusy(false);
      setStageProg('');
      await load(true);
      onSaved();
    }
    if (failed) {
      setError('Tahap gagal di halaman ' + failed);
    } else {
      setToast({
        text: 'Tahap selesai',
        sub: `${stages.map(stageLabel).join(' → ')} · ${targets.length} halaman`,
      });
      setTimeout(() => setToast(null), 6000);
    }
  }

  // engine-quality render (cosmic-text shaping, balanced wrap): secondary path
  async function saveEngine() {
    setBusy(true);
    const options: Record<string, unknown> = {};
    if (opts.font) {
      // Browser CSS family names differ from the family inside the shipped
      // TTFs; the engine matches the TTF name (e.g. "Comic Shanns Regular").
      const ENGINE_FAMILY: Record<string, string> = { 'Comic Shanns': 'Comic Shanns Regular' };
      options.font_family = ENGINE_FAMILY[opts.font] ?? opts.font;
    }
    if (opts.size > 0) options.font_size = opts.size;
    if (opts.fgOn) options.fg_color = opts.fg;
    if (opts.outOn) {
      options.outline_color = opts.out;
      if (opts.outW > 0) options.outline_width = opts.outW;
    }
    const visibleBlocks = blocks.filter((_, i) => !hidden.has(i));
    const payload: Record<string, unknown> =
      Object.keys(options).length > 0 ? { blocks: visibleBlocks, options } : { blocks: visibleBlocks };
    if (blocksVersion.current) payload.base_version = Number(blocksVersion.current);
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
      if (res.status === 409) {
        await loadBases();
        await load();
        setToast({
          text: 'Blocks di server sudah baru',
          sub: 'render dibatalkan — muat ulang halaman, lalu render lagi',
        });
        setTimeout(() => setToast(null), 6000);
        return;
      }
      if (!res.ok) {
        setError('Render gagal: ' + (data?.error || res.status));
        return;
      }
      // the engine rewrites blocks/background artifacts on render — anchor
      // undo before the rewrite lands so Ctrl+Z puts the editor state back
      pushUndo();
      setRendered(Array.isArray(data?.renderedRects) ? data.renderedRects : []);
      setImgV(Date.now());
      await loadBases();
      setDirty(false);
      onSaved();
      // the engine may have rewritten the blocks file during render — re-arm
      // the version token so the next save isn't falsely rejected
      const vres = await fetch(`${apiUrl}/blocks/${encodeURIComponent(page)}?v=${Date.now()}`, { cache: 'no-store' });
      blocksVersion.current = vres.headers.get('x-blocks-version') || '';
    } finally {
      setBusy(false);
    }
  }

  // --- WYSIWYG live composite -------------------------------------------
  // The visible page IS a canvas: inpainted background (or original scan for
  // the compare toggle) + every visible text block painted with the same
  // metrics as the preview cards. Edits repaint within ~120ms; Save just
  // uploads this exact bitmap — what you see is literally what ships.
  function paintBlock(ctx: CanvasRenderingContext2D, b: Block, dx: number, dy: number) {
    const box = bboxOf(b);
    const fs = engineFsForBlock(b, opts, box);
    const fontStr = fontStrOf(fs, b, opts);
    const ls = lsOf(b);
    (ctx as CanvasRenderingContext2D & { letterSpacing: string }).letterSpacing = ls ? `${ls}px` : '0px';
    const inset = insetOf(box);
    const innerW = Math.max(box.w - 2 * inset, 8);
    const lines = wrapLines(b.text ?? '', fontStr, innerW, ls);
    const lh = fs * lhOf(b);
    const totalH = lines.length * lh;
    const align = alignOf(b);
    const x =
      align === 'left' ? box.x + inset - dx
      : align === 'right' ? box.x + box.w - inset - dx
      : box.x + box.w / 2 - dx;
    const cy = box.y + box.h / 2 - dy;
    ctx.font = fontStr;
    ctx.textAlign = align;
    ctx.textBaseline = 'alphabetic';
    const fill = fillOf(b, opts);
    const outW = opts.outW > 0 ? opts.outW : Math.max(2, fs / 9);
    // block.angle rotates the lettering around the box center, mirroring the
    // engine renderer and the rotated inline textarea preview
    const angC = Number(b.angle) || 0;
    ctx.save();
    if (angC) {
      const ccx = box.x + box.w / 2 - dx;
      ctx.translate(ccx, cy);
      ctx.rotate((angC * Math.PI) / 180);
      ctx.translate(-ccx, -cy);
    }
    lines.forEach((ln, i) => {
      if (!ln) return;
      const y = cy - totalH / 2 + i * lh + lh * 0.78;
      if (opts.outOn) {
        ctx.strokeStyle = opts.out;
        ctx.lineWidth = outW * 2;
        ctx.lineJoin = 'round';
        ctx.miterLimit = 2;
        ctx.strokeText(ln, x, y);
      }
      ctx.fillStyle = fill;
      ctx.fillText(ln, x, y);
    });
    ctx.restore();
  }

  function paintBlocks(ctx: CanvasRenderingContext2D, skip = -1) {
    for (const [bi, b] of blocks.entries()) {
      if (hidden.has(bi) || bi === skip) continue;
      paintBlock(ctx, b, 0, 0);
    }
  }

  // layered PSD export: background + one real layer per text
  // block + flattened composite; opens in Photoshop/GIMP/Krita/Photopea
  async function exportPsd() {
    if (!natural) return;
    setBusy(true);
    setError('');
    try {
      const { buildPsd } = await import('@/lib/psd');
      const base = bgBmp.current ?? transBmp.current;
      if (!base) {
        setError('Background belum termuat untuk export');
        return;
      }
      const layers: { name: string; left: number; top: number; canvas: HTMLCanvasElement }[] = [];
      const bgCv = document.createElement('canvas');
      bgCv.width = base.width;
      bgCv.height = base.height;
      bgCv.getContext('2d')!.drawImage(base, 0, 0);
      layers.push({ name: 'background', left: 0, top: 0, canvas: bgCv });
      for (const [bi, b] of blocks.entries()) {
        if (hidden.has(bi)) continue;
        const box = bboxOf(b);
        const pad = 8;
        const l = Math.max(0, Math.floor(box.x - pad));
        const t = Math.max(0, Math.floor(box.y - pad));
        const r = Math.min(natural.w, Math.ceil(box.x + box.w + pad));
        const bo = Math.min(natural.h, Math.ceil(box.y + box.h + pad));
        if (r - l < 2 || bo - t < 2) continue;
        const cv = document.createElement('canvas');
        cv.width = r - l;
        cv.height = bo - t;
        paintBlock(cv.getContext('2d')!, b, l, t);
        const name = (b.text ?? '').replace(/\s+/g, ' ').trim().slice(0, 40) || `block ${bi + 1}`;
        layers.push({ name, left: l, top: t, canvas: cv });
      }
      const flat = document.createElement('canvas');
      flat.width = natural.w;
      flat.height = natural.h;
      const fctx = flat.getContext('2d')!;
      fctx.drawImage(base, 0, 0);
      paintBlocks(fctx);
      const blob = await buildPsd(natural.w, natural.h, layers, flat);
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `suiren_${jobId.slice(0, 8)}_p${page}.psd`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 30_000);
    } catch (e) {
      setError('Export PSD gagal: ' + String(e));
    } finally {
      setBusy(false);
    }
  }

  function paintComposite(skip = -1) {
    const cv = compositeRef.current;
    if (!cv) return;
    const orig = showOrig ? origBmp.current : null;
    const base = orig ?? bgBmp.current ?? transBmp.current;
    if (!base) return;
    if (cv.width !== base.width || cv.height !== base.height) {
      cv.width = base.width;
      cv.height = base.height;
      setNatural({ w: base.width, h: base.height });
    }
    const ctx = cv.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.drawImage(base, 0, 0);
    if (!orig) paintBlocks(ctx, skip); // original-scan view shows raw art only
  }

  // debounced repaint after any edit (no deps array: every render re-arms it).
  // The selected block is skipped on the DISPLAY canvas only — its text is
  // edited directly in a textarea sitting on the bracket (inline WYSIWYG edit).
  useEffect(() => {
    const t = setTimeout(() => paintComposite(selected ?? -1), 120);
    return () => clearTimeout(t);
  });

  async function loadBases() {
    const liveName = await resolveResultName();
    const t = await loadBmp(`${apiUrl}/pages/${encodeURI(liveName)}?v=${imgV}`);
    if (t) transBmp.current = t;
    const bg = await loadBmp(`${apiUrl}/background/${encodeURIComponent(page)}?v=${imgV}`);
    bgBmp.current = bg;
    const o = origName ? await loadBmp(`${apiUrl}/originals/${encodeURI(origName)}`) : null;
    origBmp.current = o;
    paintComposite();
  }

  useEffect(() => {
    let alive = true;
    (async () => {
      await loadBases();
      if (alive) setBmpV((v) => v + 1);
    })();
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [apiUrl, page, resultPath, imgV, origName]);

  // first measurement after base loads: fit-width, never upscale
  useEffect(() => {
    if (!natural || zoom) return;
    const el = scrollRef.current;
    if (el) setZoom(clampZoom(Math.min(1, (el.clientWidth - 28) / natural.w)));
  }, [natural, zoom]);

  // Save = upload the live composite (WYSIWYG by construction)
  async function save(): Promise<boolean> {
    setBusy(true);
    setError('');
    // Snapshot page/blocks/version-token NOW: a page switch kicks this off and
    // then swaps the editor view, and the incoming page's load() overwrites
    // blocksVersion.current before our fetches go out — without this the
    // leaving page's PUT carries the NEW page's token and is guaranteed 409.
    const pageSnap = String(page);
    const blocksSnap = blocks;
    const tokSnap = blocksVersion.current;
    try {
      paintComposite();
      const cv = compositeRef.current;
      if (!cv || !cv.width) {
        setError('Kanvas belum siap — muat ulang halaman');
        return false;
      }
      const out = await new Promise<Blob | null>((res) => cv.toBlob(res, 'image/png'));
      if (!out) {
        setError('Gagal membuat PNG dari kanvas');
        return false;
      }
      // Write blocks FIRST with the version token we loaded. If the engine
      // replaced this page's blocks while the editor was open (translate /
      // retranslate finished server-side), the service answers 409 and we
      // reload instead of resurrecting the stale text over the fresh page.
      const bres = await fetch(`${apiUrl}/blocks/${encodeURIComponent(pageSnap)}`, {
        method: 'PUT',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(
          tokSnap ? { blocks: blocksSnap, base_version: Number(tokSnap) } : blocksSnap,
        ),
      });
      if (bres.status === 409) {
        // server holds newer blocks for that page; only reload when the user
        // is STILL on it — after a switch the view already shows another page
        if (livePageRef.current === pageSnap) {
          await loadBases();
          await load();
          setToast({
            text: 'Blocks di server sudah baru',
            sub: 'hasil translate/retry terbaru dimuat ulang — ulangi editan bila perlu',
          });
          setTimeout(() => setToast(null), 6000);
        }
        return false;
      }
      if (!bres.ok) {
        const data = await bres.json().catch(() => null);
        setError('Blocks gagal: ' + (data?.error || bres.status));
        failedFor(jobId).set(pageSnap, blocksSnap);
        return false;
      }
      const bdata = await bres.json().catch(() => null);
      if (bdata?.version && livePageRef.current === pageSnap) blocksVersion.current = String(bdata.version);
      const res = await fetch(`${apiUrl}/translated/${encodeURIComponent(pageSnap)}`, {
        method: 'PUT',
        headers: { 'content-type': 'image/png' },
        body: out,
      });
      if (!res.ok) {
        const data = await res.json().catch(() => null);
        setError('Simpan gagal: ' + (data?.error || res.status));
        return false;
      }
      if (livePageRef.current === pageSnap) {
        transBmp.current = await createImageBitmap(out);
        setRendered([]);
        setDirty(false);
      }
      failedFor(jobId).delete(pageSnap);
      onSaved();
      return true;
    } catch (e) {
      setError('Simpan gagal: ' + String(e));
      failedFor(jobId).set(pageSnap, blocksSnap);
      return false;
    } finally {
      setBusy(false);
    }
  }

  // Simpan = save ALL edited pages: the active one now, plus pages whose
  // auto-save on page-switch failed (successful switches already cleared
  // themselves from the registry).
  async function saveAll() {
    if (busy) return;
    const failed = failedFor(jobId);
    if (!dirty && failed.size === 0) {
      setToast({ text: 'Tidak ada perubahan', sub: 'semua halaman sudah tersimpan' });
      setTimeout(() => setToast(null), 3000);
      return;
    }
    let ok = 0;
    const savedNow = dirty ? await save() : false;
    if (savedNow) ok++;
    for (const [pg, bs] of [...failed]) {
      if (pg === String(page)) continue; // just attempted above (skip stale current-page dup)
      try {
        const res = await fetch(`${apiUrl}/blocks/${encodeURIComponent(pg)}`, {
          method: 'PUT',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ blocks: bs }),
        });
        if (res.ok) {
          failed.delete(pg);
          ok++;
        }
      } catch {
        /* stays in the registry; Simpan again retries */
      }
    }
    const left = failed.size + (dirty && !savedNow ? 1 : 0);
    if (left > 0) {
      setToast({ text: `${left} halaman gagal tersimpan`, sub: 'coba Simpan lagi' });
    } else {
      setToast({ text: `Selesai — ${Math.max(ok, 1)} halaman tersimpan` });
    }
    setTimeout(() => setToast(null), 5000);
  }

  // Switching pages remounts the editor — flush unsaved layer edits (blocks
  // + composite) to the page being left, otherwise coming back shows the
  // pre-edit state and the work is silently lost.
  function switchPage(item: { key: string; name: string }) {
    if (dirty && !busy && blocks.length) void save().catch(() => undefined);
    onSwitch?.(item);
  }

  const boxes = useMemo(() => blocks.map(bboxOf), [blocks]);

  return (
    <div
      className="flex-1 min-h-0 flex flex-col bg-background"
      onContextMenu={(e) => {
        // keep the native menu on text inputs (copy/paste); everywhere else
        // the editor owns right-click
        const el = e.target as HTMLElement | null;
        if (el && el.closest('input, textarea, select, [contenteditable="true"], button')) return;
        e.preventDefault();
        setCtxMenu({ x: e.clientX, y: e.clientY });
      }}
    >
        {/* editor toolbar, same shell as the rest of the app */}
        <div className="min-h-12 shrink-0 py-1.5 border-b bg-card/50 px-3 flex items-center gap-2 flex-wrap">
          <Button size="icon-sm" variant="ghost" aria-label="Kembali" title="kembali ke daftar job" onClick={onClose}>
            <ArrowLeft className="size-4" />
          </Button>
          <div className="text-sm font-medium truncate">Editor — halaman {page}</div>
          {/* zoom readout + slider (% + fit) */}
          <div className="shrink-0 hidden sm:flex items-center gap-1.5 text-xs text-neutral-700 dark:text-neutral-200">
            <button
              type="button"
              className="px-1.5 py-0.5 border rounded hover:bg-neutral-100 dark:hover:bg-neutral-800"
              onClick={() => setZoom((z) => clampZoom((z || 1) / 1.25))}
              title="perkecil (Ctrl+scroll juga bisa)"
            >
              −
            </button>
            <input
              type="range"
              min={10}
              max={300}
              step={5}
              value={Math.round((zoom || 1) * 100)}
              onChange={(e) => setZoom(Number(e.target.value) / 100)}
              className="w-24 accent-sky-600"
            />
            <button
              type="button"
              className="px-1.5 py-0.5 border rounded hover:bg-neutral-100 dark:hover:bg-neutral-800"
              onClick={() => setZoom((z) => clampZoom((z || 1) * 1.25))}
            >
              +
            </button>
            <span className="tabular-nums w-11">{Math.round((zoom || 1) * 100)}%</span>
            <button
              type="button"
              className="ml-1 px-1.5 py-0.5 border rounded hover:bg-neutral-100 dark:hover:bg-neutral-800"
              onClick={fitWidth}
              title="sesuaikan lebar (0)"
            >
              fit
            </button>
          </div>
          {/* one tidy action cluster on the right: [edit] · [engine ops] ·
              [download] · [save] — icon-only where the icon is unambiguous
              (ZIP/CBZ/PNG stay text: no icon distinguishes them) */}
          <div className="ml-auto flex items-center gap-1.5 flex-wrap">
            <Button size="icon-sm" variant="outline" onClick={addBlock} title="tambah kotak teks baru">
              <Plus className="size-3.5" />
            </Button>
            <Button size="icon-sm" variant="outline" onClick={undo} disabled={undoN === 0} title="undo (Ctrl+Z)">
              <Undo2 className="size-3.5" />
            </Button>
            <Button size="icon-sm" variant="outline" onClick={redo} disabled={redoN === 0} title="redo (Ctrl+Shift+Z)">
              <Redo2 className="size-3.5" />
            </Button>
            <span className="w-px h-5 bg-neutral-200 dark:bg-neutral-800" />
            <Button
              size="icon-sm"
              variant="outline"
              title="buang perubahan belum disimpan & muat ulang halaman dari server"
              onClick={() => {
                setRendered([]);
                setDirty(false);
                setImgV(Date.now()); // bust the base-bitmap cache: reload result+background fresh
                void load();
              }}
            >
              <RotateCcw className="size-3.5" />
            </Button>
            <Button
              size="icon-sm"
              variant="secondary"
              onClick={saveEngine}
              disabled={busy}
              title="render presisi oleh engine (shaping + balanced wrap) — hasil bisa sedikit beda dari preview"
            >
              <Wand2 className="size-3.5" />
            </Button>
            <div className="relative" ref={stageMenuRef}>
              {/* run button lives OUTSIDE the popover: the checkbox/model
                  selections persist, so repeat runs never reopen the submenu */}
              <Button
                size="icon-sm"
                variant="outline"
                className="ml-1"
                onClick={() => void runStages()}
                disabled={stageBusy || busy || retrying || !(stageSel.detect || stageSel.ocr || stageSel.translate || stageSel.inpaint)}
                title={"Jalankan tahap terpilih: " + (STAGES.filter((s) => stageSel[s]).map(stageLabel).join(' → ') || 'centang tahap di menu Tahap')}
              >
                <Play className={`size-3.5 ${stageBusy ? 'animate-pulse' : ''}`} />
              </Button>
              <Button
                size="icon-sm"
                variant="outline"
                className="ml-1"
                onClick={() => setStagePanel((v) => !v)}
                disabled={busy || retrying || stageBusy}
                title="pengaturan tahap (deteksi/OCR/terjemah/inpaint), per halaman atau semua halaman"
              >
                <ListChecks className="size-3.5" />
              </Button>
              {stageBusy && (
                <Button
                  size="icon-sm"
                  variant="outline"
                  className="ml-1 border-red-300 text-red-600 hover:text-red-700 dark:border-red-900 dark:text-red-400"
                  onClick={() => {
                    void fetch(`${apiUrl}/abort`, { method: 'POST' }).catch(() => {});
                  }}
                  title="hentikan run tahap: halaman berjalan diputus, halaman berikutnya dilewati"
                >
                  <Square className="size-3.5" />
                </Button>
              )}
              {stagePanel && createPortal(
                <div ref={stagePanelRef} className="fixed z-[90] w-[360px] max-h-[calc(100dvh-64px)] overflow-y-auto overscroll-contain rounded-lg border bg-popover text-popover-foreground shadow-xl p-3 pr-2.5 text-xs space-y-2.5"
                  style={{
                    left: stageMenuRef.current ? Math.max(8, Math.min(stageMenuRef.current.getBoundingClientRect().right - 360, window.innerWidth - 368)) : 8,
                    top: stageMenuRef.current ? Math.min(stageMenuRef.current.getBoundingClientRect().bottom + 6, window.innerHeight - 68) : 8,
                  }}>
                  <div className="font-semibold text-[11px] uppercase tracking-wide text-muted-foreground">
                    Jalankan tahap saja
                  </div>
                  {(
                    [
                      ['detect', 'Deteksi teks', 'kotak teks dari scan asli'],
                      ['ocr', 'OCR', 'baca teks dari scan asli'],
                      ['inpaint', 'Inpaint (hapus teks)', 'auto-deteksi kalau belum ada kotak; halaman tanpa teks dilewati'],
                      ['translate', 'Terjemahkan', 'perlu OCR; halaman tanpa teks dilewati'],
                      ['render', 'Render hasil (gambar)', 'cetak balon ke gambar hasil — wajib untuk ZIP/CBZ; perlu terjemahan'],
                    ] as const
                  ).map(([k, lbl, hint]) => (
                    <label key={k} className="flex items-center gap-2 cursor-pointer py-0.5" title={hint}>
                      <input
                        type="checkbox"
                        checked={stageSel[k]}
                        disabled={stageBusy}
                        onChange={(e) => toggleStage(k, e.target.checked)}
                      />
                      <span>{lbl}</span>
                    </label>
                  ))}
                  <div className="border-t border-border pt-2 flex items-center gap-3">
                    <label className="flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="radio"
                        name="stage-scope"
                        checked={stageScope === 'page'}
                        disabled={stageBusy}
                        onChange={() => setStageScope('page')}
                      />
                      halaman ini
                    </label>
                    <label className="flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="radio"
                        name="stage-scope"
                        checked={stageScope === 'all'}
                        disabled={stageBusy || !pageList || pageList.length < 2}
                        onChange={() => setStageScope('all')}
                      />
                      semua halaman ({pageList?.length || 1})
                    </label>
                  </div>
                  {stageSel.translate && (
                    <label className="flex flex-col gap-1">
                      <span className="text-muted-foreground">Model translate:</span>
                      <select
                        value={stageTranslator}
                        disabled={stageBusy}
                        onChange={(e) => setStageTranslator(e.target.value)}
                        className="rounded-md border border-border bg-transparent px-2 py-1 text-[11px] text-foreground"
                      >
                        <option value="">default job</option>
                        <option value="local_llama">Hy-MT3 (in-engine)</option>
                        <option value="custom_openai">Hy-MT3 (llama-server)</option>
                        <option value="offline">Offline (model lama)</option>
                      </select>
                    </label>
                  )}
                  {stageSel.translate && (
                    <label className="flex flex-col gap-1">
                      <span className="text-muted-foreground">Bahasa target:</span>
                      <select
                        value={stageLang}
                        disabled={stageBusy}
                        onChange={(e) => setStageLang(e.target.value)}
                        className="rounded-md border border-border bg-transparent px-2 py-1 text-[11px] text-foreground"
                      >
                        <option value="">default job</option>
                        <option value="id">Indonesia</option>
                        <option value="en">Inggris</option>
                        <option value="ja">Jepang</option>
                      </select>
                    </label>
                  )}
                  {stageSel.translate && (
                    <label className="flex items-center gap-2 text-muted-foreground">
                      <input
                        type="checkbox"
                        checked={stageProofread}
                        disabled={stageBusy}
                        onChange={(e) => setStageProofread(e.target.checked)}
                      />
                      <span>Koreksi otomatis (proofread) — ±2x lebih lambat</span>
                    </label>
                  )}
                  {stageSel.translate && (
                    <label className="flex flex-col gap-1">
                      <span className="text-muted-foreground">Kebijakan SFX:</span>
                      <select
                        value={stageSfxMode}
                        disabled={stageBusy}
                        onChange={(e) => setStageSfxMode(e.target.value)}
                        className="rounded-md border border-border bg-transparent px-2 py-1 text-[11px] text-foreground"
                      >
                        <option value="auto">Auto — jadi romaji bila tak diterjemah</option>
                        <option value="keep">Pertahankan teks Jepang (font stylized)</option>
                        <option value="off">Mentah — apa adanya model</option>
                      </select>
                    </label>
                  )}
                  {stageSel.inpaint && (
                    <div className="flex flex-col gap-1">
                      <label className="flex flex-col gap-1">
                        <span className="text-muted-foreground">Model inpaint:</span>
                        <select
                          value={stageInpaintModel}
                          disabled={stageBusy}
                          onChange={(e) => setStageInpaintModel(e.target.value)}
                          className="rounded-md border border-border bg-transparent px-2 py-1 text-[11px] text-foreground"
                        >
                          <option value="">default job</option>
                          <option value="lama">LaMa (cepat)</option>
                          <option value="lama_large">LaMa Large</option>
                          <option value="qwen_edit">Qwen Edit</option>
                          <option value="qwen_edit_uncensored">Qwen Edit Uncensored</option>
                          <option value="flux2_klein">FLUX.2-klein (terbaik, ~1 mnt)</option>
                          <option value="flux3_klein">FLUX.3-klein (edit model, belum di-A/B)</option>
                        </select>
                      </label>
                      {stageInpaintModel === '' && (
                        <span
                          className={
                            /qwen|flux|diffusion/i.test(jobInpainter || '')
                              ? 'text-[10px] font-medium text-red-600 dark:text-red-400'
                              : 'text-[10px] text-muted-foreground'
                          }
                          title="Model inpaint yang tersimpan di project (snapshot saat impor), dipakai kalau pilih 'default job'. Ganti permanen: Settings → inpaint → impor ulang project, atau pilih model eksplisit di sini."
                        >
                          run Tahap ⇒ {jobInpainter ?? '…'}
                          {/qwen|flux|diffusion/i.test(jobInpainter || '')
                            ? ' — LAMBAT (±1 mnt/hal), pilih LaMa di sini!'
                            : ''}
                        </span>
                      )}
                      {fillPrompt.trim() && (
                        <span className="text-muted-foreground">· prompt: "{fillPrompt.trim().slice(0, 40)}"</span>
                      )}
                    </div>
                  )}
                  <div className="text-[10px] text-muted-foreground border-t border-border pt-2">
                    Tekan tombol ▶ di toolbar (di luar menu ini) untuk menjalankan pilihan di atas.
                  </div>
                </div>, document.body
              )}
            </div>
            <span className="w-px h-5 bg-neutral-200 dark:bg-neutral-800" />
            <Button
              size="icon-sm"
              variant="outline"
              onClick={exportPsd}
              disabled={busy}
              title="unduh PSD berlapis: background + 1 layer per teks + composite"
            >
              <Download className="size-3.5" />
            </Button>
            {onDownload && kind === 'batch' && (
              <>
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => onDownload(`/translations/batch/${jobId}/result`, `translated-${jobId.slice(0, 8)}.zip`)}
                  title="unduh semua halaman hasil (ZIP)"
                >
                  ZIP
                </Button>
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => onDownload(`/translations/batch/${jobId}/result.cbz`, `translated-${jobId.slice(0, 8)}.cbz`)}
                  title="unduh semua halaman hasil (CBZ)"
                >
                  CBZ
                </Button>
              </>
            )}
            {onDownload && kind === 'single' && (
              <Button
                size="sm"
                variant="outline"
                onClick={async () => {
                  // same newest-candidate resolution the canvas uses — the
                  // static prop pins the pre-edit pipeline artifact while
                  // WYSIWYG saves land in translated/<page>.png
                  const name = await resolveResultName();
                  onDownload(
                    `/translations/batch/${jobId}/pages/${encodeURIComponent(name)}`,
                    `${page}-translated.png`,
                  );
                }}
                title="unduh halaman hasil (PNG)"
              >
                PNG
              </Button>
            )}
            <span className="w-px h-5 bg-neutral-200 dark:bg-neutral-800" />
            <Button
              size="icon-sm"
              onClick={saveAll}
              disabled={busy}
              title={busy ? 'menyimpan…' : 'simpan SEMUA halaman yang diedit — halaman yang ditinggalkan juga tersimpan otomatis saat pindah'}
            >
              <Save className={`size-3.5 ${busy ? 'animate-pulse' : ''}`} />
            </Button>
          </div>
        </div>

        <div className="flex-1 min-h-0 flex">
        {/* page rail (thumbnails + active accent) */}
        {pageList && pageList.length > 1 && onSwitch && (
          <div className="w-24 shrink-0 border-r overflow-y-auto p-1.5 flex flex-col gap-1.5 bg-neutral-50 dark:bg-neutral-950">
            {pageList.map((p) => (
              <button
                key={p.key}
                type="button"
                onClick={() => switchPage(p)}
                title={p.name}
                className={`text-left rounded border p-1 ${
                  p.key === page
                    ? 'border-rose-500 bg-rose-500/10'
                    : 'border-transparent hover:border-neutral-300 dark:hover:border-neutral-700'
                }`}
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={`${apiUrl}/pages/${encodeURI(p.name)}`}
                  alt={p.key}
                  loading="lazy"
                  draggable={false}
                  className="w-full rounded pointer-events-none"
                />
                <div className="text-[9px] text-center text-neutral-500 truncate">{p.key}</div>
              </button>
            ))}
          </div>
        )}
        {/* canvas area: scrollbars/middle-drag pan, Ctrl+wheel zoom */}
        <div className="flex-1 min-h-0 relative" ref={canvasAreaRef}>
        <div
          ref={scrollRef}
          className="absolute inset-0 overflow-auto"
          style={{ cursor: panning ? 'grabbing' : spaceHeld ? 'grab' : undefined }}
          onPointerDown={(e) => {
            // pan: middle button always; left button when Space is held or in
            // edit mode (brackets stopPropagation, so a left-drag that reaches
            // here started on empty canvas)
            if (!(e.button === 1 || (e.button === 0 && (spaceRef.current || mode === 'edit')))) return;
            // empty-canvas click = unselect (a click that turns into a pan still
            // unselects, same as most editors)
            if (mode === 'edit') setSelected(null);
            e.preventDefault();
            const el = scrollRef.current;
            if (!el) return;
            panRef.current = { x: e.clientX, y: e.clientY, sl: el.scrollLeft, st: el.scrollTop };
            setPanning(true);
            el.setPointerCapture(e.pointerId);
          }}
          onPointerMove={(e) => {
            const p = panRef.current;
            const el = scrollRef.current;
            if (!p || !el) return;
            el.scrollLeft = p.sl - (e.clientX - p.x);
            el.scrollTop = p.st - (e.clientY - p.y);
          }}
          onPointerUp={() => { panRef.current = null; setPanning(false); }}
        >
        <div className="flex flex-col items-center gap-2 min-h-full" style={{
          width: dNow ? Math.max(dNow + 2 * padX, viewSize.w || 0) : undefined,
          paddingLeft: dispW ? undefined : 12, paddingRight: dispW ? undefined : 12,
          paddingTop: padY, paddingBottom: padY,
        }}>
        {error && <p className="text-sm text-red-500">{error}</p>}
        {toast && createPortal(
          <div className="fixed bottom-5 right-5 z-[90] w-[300px] rounded-xl border bg-popover/95 text-popover-foreground shadow-2xl px-4 py-3 pointer-events-none backdrop-blur">
            <div className="flex items-center justify-between">
              <span className="text-[10px] font-bold uppercase tracking-wider text-muted-foreground">Aktivitas</span>
              {toast.pct !== undefined && <span className="text-[11px] font-medium text-foreground/80">{toast.pct}%</span>}
            </div>
            <div className="mt-1.5 flex items-center gap-2">
              <span className="inline-block size-2.5 shrink-0 rounded-full bg-primary animate-pulse" />
              <span className="text-sm font-medium leading-snug">{toast.text}</span>
            </div>
            {toast.pct !== undefined && (
              <div className="mt-2 h-1 w-full overflow-hidden rounded bg-muted">
                <div className="h-full rounded bg-primary transition-[width] duration-700" style={{ width: `${toast.pct}%` }} />
              </div>
            )}
            {(toast.barL || toast.barR) && (
              <div className="mt-1 flex items-center justify-between gap-2 text-[11px] text-muted-foreground">
                <span className="min-w-0 truncate">{toast.barL}</span>
                <span className="shrink-0">{toast.barR}</span>
              </div>
            )}
            {toast.sub && <div className="mt-1 text-xs text-muted-foreground">{toast.sub}</div>}
            {toast.pct === undefined && (
              <div className="mt-2 h-1 w-full overflow-hidden rounded bg-muted">
                <div className="h-full rounded bg-primary transition-[width] duration-700" style={{ width: `${toast.pct}%` }} />
              </div>
            )}
          </div>, document.body
        )}
        {routeOn && routeSel && createPortal(
          <div className="fixed bottom-5 left-1/2 -translate-x-1/2 z-[95] w-[360px] rounded-xl border bg-popover/97 text-popover-foreground shadow-2xl px-4 py-3 backdrop-blur">
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-[10px] font-bold uppercase tracking-wider text-muted-foreground">
                Keputusan routing — {routeSel.action}
              </span>
              <button type="button" onClick={() => setRouteSel(null)} aria-label="tutup"><X className="size-3.5" /></button>
            </div>
            <p className="text-xs leading-snug">
              wilayah [{routeSel.region.join(', ')}] · {routeSel.area}px · hasil:{' '}
              <b className={routeSel.result === 'unresolved' ? 'text-red-500' : 'text-emerald-500'}>{routeSel.result}</b>
              {typeof routeSel.ms === 'number' && ` · ${routeSel.ms} ms`}
            </p>
            {typeof routeSel.edge_ratio === 'number' && (
              <p className="text-[11px] text-muted-foreground mt-1">
                residu edge {routeSel.edge_mean?.toFixed?.(0)}×{routeSel.edge_ratio?.toFixed?.(1)} · dev {routeSel.dev_mean?.toFixed?.(0)}×{routeSel.dev_ratio?.toFixed?.(1)}
                {routeSel.post && (
                  <> → setelah: edge {routeSel.post.edge_mean?.toFixed?.(0)} (r {routeSel.post.edge_r?.toFixed?.(1)}) · dev {routeSel.post.dev_mean?.toFixed?.(0)} (r {routeSel.post.dev_r?.toFixed?.(1)})</>
                )}
              </p>
            )}
            <div className="mt-2 flex items-center gap-2">
              <select
                value={routeModel}
                onChange={(e) => setRouteModel(e.target.value)}
                className="h-8 rounded-md border bg-background text-xs px-2"
              >
                <option value="lama_large">LaMa Large</option>
                <option value="auto">Auto (router)</option>
                <option value="lama">LaMa (cepat)</option>
                <option value="lama_mpe">LaMa MPE</option>
                <option value="qwen_edit">Qwen Edit</option>
                <option value="flux2_klein">FLUX.2 klein</option>
              </select>
              <Button size="sm" disabled={busy} onClick={() => void reinpaintRegion(routeSel)}>
                {busy ? 'memproses…' : 'Re-inpaint region'}
              </Button>
            </div>
            <p className="text-[10px] text-muted-foreground mt-1.5">
              mask = persis kotak region (tanpa pelebaran); pilihan manual selalu menang atas router
            </p>
          </div>, document.body
        )}
        {dirty && !busy && (
          <p className="text-xs text-amber-600">ada perubahan belum dirender</p>
        )}
        {/* right-click menu: the browser/webview menu is suppressed on the
            canvas, so every canvas-relevant action lives here too */}
        {ctxMenu && createPortal(
          <div
            data-ctxmenu
            className="fixed z-[95] min-w-[230px] rounded-md border bg-card shadow-2xl py-1 text-sm select-none"
            style={{
              left: Math.min(ctxMenu.x, window.innerWidth - 246),
              top: Math.min(ctxMenu.y, window.innerHeight - 380),
            }}
          >
            {[
              { label: 'Urungkan', key: 'Ctrl+Z', dis: undoN === 0, fn: () => { void undo(); } },
              { label: 'Ulangi', key: 'Ctrl+Shift+Z', dis: redoN === 0, fn: () => { void redo(); } },
              { label: 'Jalankan sebagian tahap…', key: '', fn: () => setStagePanel(true) },
            ].map((it) => (
              <button
                key={it.label}
                type="button"
                disabled={it.dis}
                onClick={() => { it.fn(); setCtxMenu(null); }}
                className="w-full flex items-center justify-between gap-4 px-3 py-1.5 text-left hover:bg-neutral-100 dark:hover:bg-neutral-800 disabled:opacity-40"
              >
                {it.label}
                <span className="text-[10px] text-neutral-400">{it.key}</span>
              </button>
            ))}
            <div className="my-1 border-t" />
            {brushDirty && (
              <button
                type="button"
                onClick={() => { setCtxMenu(null); void applyBrush(); }}
                className="w-full flex items-center gap-2 px-3 py-1.5 text-left hover:bg-neutral-100 dark:hover:bg-neutral-800"
              >
                <Wand2 className="size-3.5 text-violet-500" />
                Terapkan inpaint / generative fill
              </button>
            )}
            {brushDirty && (
              <button
                type="button"
                onClick={() => { clearBrush(); setCtxMenu(null); }}
                className="w-full flex items-center gap-2 px-3 py-1.5 text-left hover:bg-neutral-100 dark:hover:bg-neutral-800"
              >
                <CircleOff className="size-3.5 text-neutral-400" />
                Hapus coretan / kotak
              </button>
            )}
            <div className="my-1 border-t" />
            {[
              { label: 'Mode edit teks', key: 'V', fn: () => setMode('edit') },
              { label: 'Coretan inpaint', key: 'B', fn: () => setMode('brush') },
              { label: 'Sihir seleksi warna', key: 'W', fn: () => setMode('wand') },
              { label: 'Kotak generative fill', key: '', fn: () => setMode('fill') },
              { label: 'Kotak teks baru', key: 'M', fn: () => setMode('marquee') },
              { label: 'Re-OCR region', key: 'O', dis: !origName, fn: () => { if (origName) { setMode('ocr'); setShowOrig(true); } } },
            ].map((it) => (
              <button
                key={it.label}
                type="button"
                disabled={!!it.dis}
                onClick={() => { it.fn(); setCtxMenu(null); }}
                className={`w-full flex items-center justify-between gap-4 px-3 py-1.5 text-left hover:bg-neutral-100 dark:hover:bg-neutral-800 disabled:opacity-40 ${mode === (it.label.startsWith('Mode edit') ? 'edit' : it.label.startsWith('Coretan') ? 'brush' : it.label.startsWith('Kotak generative') ? 'fill' : it.label.startsWith('Kotak teks') ? 'marquee' : 'ocr') ? 'text-sky-600' : ''}`}
              >
                {it.label}
                {it.key && <span className="text-[10px] text-neutral-400">{it.key}</span>}
              </button>
            ))}
            <div className="my-1 border-t" />
            {origName && (
              <button
                type="button"
                onClick={() => { setShowOrig((v) => !v); setCtxMenu(null); }}
                className="w-full flex items-center gap-2 px-3 py-1.5 text-left hover:bg-neutral-100 dark:hover:bg-neutral-800"
              >
                {showOrig ? <EyeOff className="size-3.5" /> : <Eye className="size-3.5" />}
                {showOrig ? 'Sembunyikan scan asli' : 'Tampilkan scan asli'}
              </button>
            )}
            <button
              type="button"
              onClick={() => { fitWidth(); setCtxMenu(null); }}
              className="w-full flex items-center justify-between gap-4 px-3 py-1.5 text-left hover:bg-neutral-100 dark:hover:bg-neutral-800"
            >
              Pas lebar
              <span className="text-[10px] text-neutral-400">0</span>
            </button>
            <div className="my-1 border-t" />
            <button
              type="button"
              onClick={() => { setCtxMenu(null); void saveAll(); }}
              className="w-full flex items-center justify-between gap-4 px-3 py-1.5 text-left hover:bg-neutral-100 dark:hover:bg-neutral-800"
            >
              Simpan
              <span className="text-[10px] text-neutral-400">Ctrl+S</span>
            </button>
          </div>, document.body
        )}
        <div
          ref={imgWrapRef}
          data-fontv={fontV}
          className="relative select-none touch-none"
          style={
            natural
              ? { width: `${Math.round(natural.w * (zoom || 1))}px` }
              : { width: '100%' }
          }
        >
          {/* live WYSIWYG composite: background/inpainted base + text blocks;
              the displayed bitmap IS what Save uploads */}
          <canvas
            ref={compositeRef}
            data-bmpv={bmpV}
            className="w-full rounded border block bg-neutral-200 dark:bg-neutral-800"
            title={`${natural ? natural.w + ' × ' + natural.h + ' px' : ''}`}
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
                if (e.button !== 0) return; // right button = context menu, never paint
                const pt = overlayPos(e);
                dragPt.current = pt;
                (e.target as HTMLElement).setPointerCapture(e.pointerId);
                if (mode === 'brush') strokeTo(pt.x, pt.y);
                else if (mode === 'wand') { dragPt.current = null; wandSelect(pt.x, pt.y, e.shiftKey); }
                else if (mode === 'marquee' || mode === 'ocr' || mode === 'fill') setMarqueeRect({ x: pt.x, y: pt.y, w: 0, h: 0 });
              }}
              onPointerMove={(e) => {
                if (!dragPt.current) return;
                const pt = overlayPos(e);
                if (mode === 'brush') strokeTo(pt.x, pt.y);
                else if (mode === 'marquee' || mode === 'ocr' || mode === 'fill') {
                  const s = dragPt.current;
                  setMarqueeRect({
                    x: Math.min(s.x, pt.x), y: Math.min(s.y, pt.y),
                    w: Math.abs(pt.x - s.x), h: Math.abs(pt.y - s.y),
                  });
                }
              }}
              onPointerUp={(e) => {
                const pt = overlayPos(e);
                if (mode === 'brush' || mode === 'wand') dragPt.current = null;
                else if (mode === 'marquee') finishMarquee(pt.x, pt.y);
                else if (mode === 'ocr') finishMarquee(pt.x, pt.y);
                else if (mode === 'fill') finishMarquee(pt.x, pt.y);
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
              className={`absolute border-2 border-dashed pointer-events-none ${mode === 'ocr' ? 'border-emerald-400 bg-emerald-400/20' : mode === 'fill' ? 'border-violet-400 bg-violet-400/20' : 'border-sky-500 bg-sky-400/20'}`}
              style={{
                left: marqueeRect.x * scale, top: marqueeRect.y * scale,
                width: marqueeRect.w * scale, height: marqueeRect.h * scale,
                zIndex: 45,
              }}
            />
          )}
          {/* live generative-fill boxes: drag body to move, L-brackets to
              resize, × to drop one; they join the mask only on Apply */}
          {mode === 'fill' && natural && fillRects.map((r, ri) => (
            <div
              key={ri}
              className="absolute border border-violet-400 bg-violet-400/15"
              style={{
                left: r.x * scale, top: r.y * scale,
                width: r.w * scale, height: r.h * scale,
                zIndex: 46, cursor: 'move', touchAction: 'none',
              }}
              onPointerDown={(e) => startRectDrag(e, ri, 'move')}
              onPointerMove={moveRectDrag}
              onPointerUp={endRectDrag}
            >
              {(['nw', 'ne', 'sw', 'se'] as const).map((c) => (
                <span
                  key={c}
                  onPointerDown={(e) => startRectDrag(e, ri, c)}
                  onPointerMove={moveRectDrag}
                  onPointerUp={endRectDrag}
                  title="tarik untuk ubah ukuran kotak"
                  className={`absolute size-3.5 border-violet-500 ${
                    c === 'nw' ? 'top-[-3px] left-[-3px] border-t-2 border-l-2 cursor-nw-resize'
                    : c === 'ne' ? 'top-[-3px] right-[-3px] border-t-2 border-r-2 cursor-ne-resize'
                    : c === 'sw' ? 'bottom-[-3px] left-[-3px] border-b-2 border-l-2 cursor-sw-resize'
                    : 'bottom-[-3px] right-[-3px] border-b-2 border-r-2 cursor-se-resize'
                  }`}
                />
              ))}
              <button
                type="button"
                onPointerDown={(e) => e.stopPropagation()}
                onClick={(e) => { e.stopPropagation(); setFillRects((rs) => rs.filter((_, j) => j !== ri)); }}
                title="hapus kotak ini"
                className="absolute -top-6 right-0 rounded bg-violet-600 text-white p-0.5"
              >
                <X className="size-3" />
              </button>
            </div>
          ))}
          {(ocrBusy || ocrErr || ocrLines) && (
            <div
              className="absolute right-3 top-3 w-80 max-h-[70%] overflow-y-auto rounded-lg border border-neutral-700 bg-neutral-900/95 text-neutral-100 shadow-xl"
              style={{ zIndex: 60 }}
            >
              <div className="flex items-center justify-between px-3 py-2 border-b border-neutral-700 sticky top-0 bg-neutral-900">
                <span className="text-xs font-semibold flex items-center gap-1.5">
                  <ScanText className="size-3.5" /> OCR area {ocrBusy ? '— memproses…' : ocrLines ? `— ${ocrLines.length} baris` : ''}
                </span>
                <button
                  type="button"
                  className="text-neutral-400 hover:text-white"
                  title="tutup kartu OCR"
                  onClick={() => { setOcrLines(null); setOcrErr(''); }}
                >
                  <X className="size-3.5" />
                </button>
              </div>
              {ocrErr && <div className="px-3 py-2 text-xs text-rose-400">{ocrErr}</div>}
              {ocrBusy && (
                <div className="px-3 py-3 text-xs text-neutral-400">
                  Engine membaca area (deteksi + OCR + translate)…
                </div>
              )}
              {ocrLines && !ocrBusy && ocrLines.length === 0 && (
                <div className="px-3 py-3 text-xs text-neutral-400">
                  Tidak ada teks terdeteksi di area itu. Coba seleksi lebih pas mengikuti balon/teksnya.
                </div>
              )}
              {ocrLines && ocrLines.map((l, i) => (
                <div key={i} className="px-3 py-2 border-b border-neutral-800 last:border-0">
                  <div className="text-[11px] text-neutral-400 break-words">{l.src || '(tanpa teks asli)'}</div>
                  <div className="text-sm mt-0.5 break-words">{l.trans || '(tidak diterjemahkan)'}</div>
                  <div className="mt-1.5 flex gap-2">
                    <button
                      type="button"
                      onClick={() => insertOcrLine(l)}
                      className="text-[11px] px-2 py-0.5 rounded bg-emerald-600 hover:bg-emerald-500 text-white"
                    >
                      <span className="flex items-center gap-1"><Plus className="size-3.5" /> jadikan layer</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => setOcrLines((ls) => (ls || []).filter((_, j) => j !== i))}
                      className="text-[11px] px-2 py-0.5 rounded text-neutral-400 hover:text-white"
                    >
                      lewat
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
          {scale > 0 && mode !== 'ocr' &&
            blocks.map((b, i) =>
              hidden.has(i) ? null : (
                <BlockBox
                  key={i}
                  block={b}
                  box={boxes[i]}
                  scale={scale}
                  opts={opts}
                  spaceRef={spaceRef}
                  selected={selected === i}
                  onSelect={() => setSelected(i)}
                  onStyle={(p) => patchStyle(i, p)}
                  onChange={(next) => patch(i, next)}
                  onEditStart={() => pushUndo()}
                  onDelete={() => deleteBlock(i)}
                />
              )
            )}
          {scale > 0 && natural && (() => {
            /* bubble outlines (engine-computed polygons): active highlight
               for the selected/pinned bubble, thin solid when pinned-on via
               the Layers panel or the global show-all switch */
            const polys: { i: number; pts: string; active: boolean }[] = [];
            blocks.forEach((b, i) => {
              if (b.onomatopoeia) return; // SFX lettering has no balloon; an outline here traces bodies/panels
              const poly = b.bubble_polygon;
              if (!Array.isArray(poly) || poly.length < 3) return;
              const active = selected === i || bubbleHi === i;
              const passive = showBubbles || bubblesOn.has(i);
              if (!active && !passive) return;
              polys.push({ i, pts: poly.map((p) => `${p[0]},${p[1]}`).join(' '), active });
            });
            if (!polys.length) return null;
            return (
              <svg
                className="absolute inset-0 w-full h-full pointer-events-none"
                style={{ zIndex: 38 }}
                viewBox={`0 0 ${natural.w} ${natural.h}`}
                preserveAspectRatio="none"
              >
                {polys.map(({ i, pts, active }) => (
                  <polygon
                    key={i}
                    points={pts}
                    fill={active ? 'rgba(244,63,94,0.06)' : 'none'}
                    stroke={active ? '#f43f5e' : '#38bdf8'}
                    strokeWidth={active ? Math.max(1.5, natural.w / 700) : Math.max(1, natural.w / 1100)}
                    strokeDasharray={active ? '10 7' : undefined}
                  />
                ))}
              </svg>
            );
          })()}
          {scale > 0 &&
            rendered.map((r, i) => (
              <div
                key={'r' + i}
                className="absolute border border-dashed border-amber-500 pointer-events-none"
                style={{ left: r.x * scale, top: r.y * scale, width: r.w * scale, height: r.h * scale }}
                title="area yang benar-benar dirender engine"
              />
            ))}
          {/* P5 route overlay: per-region escalation records from the engine's
              routes/<page>.json. amber = model retry (dilated context),
              orange = Telea local fill, red dashed = still failing. Click =
              details + per-region model re-pick. */}
          {routeOn && route?.evaluation?.attempts?.map((a, i) => {
            const [x0, y0, x1, y1] = a.region;
            const bad = a.result === 'unresolved';
            const telea = a.action === 'telea';
            return (
              <div
                key={'rt' + i}
                className={`absolute cursor-pointer ${bad ? 'border-2 border-dashed border-red-500' : telea ? 'border-2 border-orange-400' : 'border-2 border-amber-300'}`}
                style={{
                  left: x0 * scale, top: y0 * scale,
                  width: Math.max(1, (x1 - x0) * scale), height: Math.max(1, (y1 - y0) * scale),
                  zIndex: 47, background: bad ? 'rgba(239,68,68,.12)' : 'rgba(251,191,36,.10)',
                }}
                title={`${a.action} → ${a.result}`}
                onClick={() => setRouteSel(a)}
              >
                <span className="absolute -top-4 left-0 text-[10px] leading-none px-1 py-0.5 rounded bg-neutral-900/90 text-neutral-200 whitespace-nowrap">
                  {a.action}
                </span>
              </div>
            );
          })}
          {routeOn && route && scale > 0 && (
            <div className="absolute right-2 top-2 z-40 max-w-[280px] rounded-md bg-neutral-900/92 px-2.5 py-2 text-[11px] leading-snug text-neutral-200 shadow-xl">
              <div className="font-medium mb-1">
                Routing: {route.requested} → {route.model}
                <span className="text-neutral-400"> · {route.path}</span>
              </div>
              {route.tiered && (
                <div className="text-neutral-400">
                  model-free: {route.tiered.filled} region terisi, {route.tiered.left} ke model
                </div>
              )}
              {route.evaluation ? (
                <div className="text-neutral-400">
                  evaluasi: {route.evaluation.checked} diperiksa, {route.evaluation.failed} residu → {route.evaluation.resolved} beres
                  {route.evaluation.telea_filled > 0 && `, ${route.evaluation.telea_filled} Telea`}
                </div>
              ) : (
                <div className="text-neutral-500">jalur manual — evaluasi residu hanya di mode auto</div>
              )}
              {!route.evaluation?.attempts?.length && (
                <div className="text-neutral-500 mt-1">tidak ada wilayah yang di-escalate</div>
              )}
            </div>
          )}
        </div>
        </div>
        </div>
        {/* floating tool strip (palette, active tool = pill) */}
        <div className="absolute left-2 top-1/2 -translate-y-1/2 z-40 flex flex-col gap-1 bg-neutral-900/90 rounded-lg p-1.5 shadow-xl">
          <button
            type="button"
            onClick={() => { setMode('edit'); dragPt.current = null; }}
            className={`w-8 h-8 rounded-md flex items-center justify-center ${mode === 'edit' ? 'bg-sky-600 text-white' : 'text-neutral-200 hover:bg-neutral-700'}`}
            title="mode pilih/geser teks (V)"
          >
            <MousePointer2 className="size-4" />
          </button>
          <button
            type="button"
            onClick={() => { setMode(mode === 'brush' ? 'edit' : 'brush'); dragPt.current = null; }}
            className={`w-8 h-8 rounded-md flex items-center justify-center ${mode === 'brush' ? 'bg-rose-600 text-white' : 'text-neutral-200 hover:bg-neutral-700'}`}
            title="lukis coretan untuk tambal cepat (LaMa)"
          >
            <Paintbrush className="size-4" />
          </button>
          <button
            type="button"
            onClick={() => { setMode(mode === 'fill' ? 'edit' : 'fill'); dragPt.current = null; }}
            className={`w-8 h-8 rounded-md flex items-center justify-center ${mode === 'fill' ? 'bg-violet-600 text-white' : 'text-neutral-200 hover:bg-neutral-700'}`}
            title="generative fill: tarik kotak pada area yang mau digambar ulang model"
          >
            <Wand2 className="size-4" />
          </button>
          <button
            type="button"
            onClick={() => { setMode(mode === 'marquee' ? 'edit' : 'marquee'); dragPt.current = null; }}
            className={`w-8 h-8 rounded-md flex items-center justify-center ${mode === 'marquee' ? 'bg-sky-600 text-white' : 'text-neutral-200 hover:bg-neutral-700'}`}
            title="tarik kotak untuk membuat kotak teks baru (M)"
          >
            <SquareDashed className="size-4" />
          </button>
          <button
            type="button"
            onClick={() => {
              const on = mode !== 'ocr';
              setMode(on ? 'ocr' : 'edit');
              dragPt.current = null;
              if (!on) { setOcrLines(null); setOcrErr(''); }
              else if (!showOrig && origName) setShowOrig(true); // OCR reads the ORIGINAL scan
            }}
            className={`w-8 h-8 rounded-md flex items-center justify-center ${mode === 'ocr' ? 'bg-emerald-600 text-white' : 'text-neutral-200 hover:bg-neutral-700'}`}
            title="seleksi area di scan asli → deteksi + terjemahkan area itu saja (O)"
          >
            <ScanText className="size-4" />
          </button>
          <div className="h-px bg-neutral-700 my-0.5" />
          <button
            type="button"
            onClick={() => { setRouteOn((v) => !v); setRouteSel(null); }}
            className={`w-8 h-8 rounded-md flex items-center justify-center ${routeOn ? 'bg-amber-600 text-white' : 'text-neutral-200 hover:bg-neutral-700'}`}
            title="tampilkan overlay keputusan routing inpaint (wilayah yang di-escalate/diperbaiki router)"
          >
            <RouteIcon className="size-4" />
          </button>
          <button
            type="button"
            onClick={undo}
            disabled={undoN === 0}
            className="w-8 h-8 rounded-md flex items-center justify-center text-neutral-200 hover:bg-neutral-700 disabled:opacity-30"
            title="undo"
          >
            <Undo2 className="size-4" />
          </button>
          <button
            type="button"
            onClick={() => setShowOrig((v) => !v)}
            disabled={!origName}
            className={`w-8 h-8 rounded-md flex items-center justify-center disabled:opacity-30 ${showOrig ? 'bg-amber-500 text-white' : 'text-neutral-200 hover:bg-neutral-700'}`}
            title="bandingkan dengan scan asli (tanpa inpaint/teks)"
          >
            <Eye className="size-4" />
          </button>
          {(mode === 'brush' || mode === 'fill' || mode === 'wand') && (
            <>
              <div className="h-px bg-neutral-700 my-0.5" />
              <button
                type="button"
                onClick={applyBrush}
                disabled={!brushDirty || busy}
                className="w-8 h-8 rounded-md flex items-center justify-center bg-emerald-600 text-white disabled:opacity-30"
                title="terapkan isian (LaMa untuk coretan kuas; model generatif untuk kotak/area wand)"
              >
                {busy ? '…' : <Check className="size-4" />}
              </button>
              <button
                type="button"
                onClick={clearBrush}
                disabled={!brushDirty}
                className="w-8 h-8 rounded-md flex items-center justify-center text-neutral-200 hover:bg-neutral-700 disabled:opacity-30"
                title="bersihkan coretan/kotak"
              >
                <X className="size-4" />
              </button>
            </>
          )}
        </div>
        {(mode === 'fill' || mode === 'wand') && (
          <div
            className="absolute z-40 w-72 rounded-lg border bg-white/95 dark:bg-neutral-900/95 shadow-xl text-[11px] flex flex-col gap-2 p-3"
            style={panelPos ? { left: panelPos.x, top: panelPos.y } : { left: 56, bottom: 12 }}
          >
            <div
              className="flex items-baseline justify-between cursor-move select-none"
              title="tarik untuk memindah panel"
              onPointerDown={(e) => {
                if (e.button !== 0) return;
                const ox = panelPos?.x ?? 56;
                const oy = panelPos?.y ?? Math.max(12, (e.currentTarget.closest('div[class*="relative"]')?.clientHeight ?? 600) - 320);
                setPanelPos({ x: ox, y: oy });
                panelDrag.current = { sx: e.clientX, sy: e.clientY, ox, oy };
                (e.target as HTMLElement).setPointerCapture(e.pointerId);
              }}
              onPointerMove={(e) => {
                const d = panelDrag.current;
                if (!d) return;
                const host = canvasAreaRef.current;
                const mw = (host?.clientWidth ?? 800) - 80, mh = (host?.clientHeight ?? 600) - 48;
                setPanelPos({
                  x: Math.max(0, Math.min(d.ox + (e.clientX - d.sx), mw)),
                  y: Math.max(0, Math.min(d.oy + (e.clientY - d.sy), mh)),
                });
              }}
              onPointerUp={() => { panelDrag.current = null; }}
            >
              <span className="font-semibold text-[12px]">Generative fill</span>
              <span className={(mode === 'wand' ? brushDirty : fillRects.length) ? 'text-violet-600 dark:text-violet-400' : 'text-neutral-500'}>
                {mode === 'wand' ? (brushDirty ? 'area terpilih' : 'belum ada area') : `${fillRects.length} kotak dipilih`}
              </span>
            </div>
            <span className="text-neutral-500">
              {mode === 'wand'
                ? 'Klik area untuk menyeleksi warna serupa (Shift+klik mengurangi). Area tersimpan sampai kamu menekan Terapkan fill.'
                : 'Tarik kotak pada area yang mau digambar ulang. Kotak bisa digeser, dipoles lewat siku di tiap sudut, atau dihapus satu-satu. Boleh beberapa sekaligus.'}
            </span>
            {mode === 'wand' && (
              <label className="flex items-center gap-2">
                <span className="text-neutral-500 shrink-0">Toleransi {wandTol}</span>
                <input
                  type="range" min={5} max={90} value={wandTol}
                  onChange={(e) => setWandTol(Number(e.target.value))}
                  className="w-full accent-violet-600"
                />
              </label>
            )}
            <label className="flex flex-col gap-1">
              <span className="text-neutral-500">Model</span>
              <select
                value={fillModel}
                onChange={(e) => setFillModel(e.target.value)}
                className="border rounded px-1.5 py-1 bg-white text-neutral-900 text-[11px]"
              >
                <option value="flux2_klein">FLUX.2-klein (terbaik, ~1 mnt)</option>
                <option value="flux3_klein">FLUX.3-klein (edit model, belum di-A/B)</option>
                <option value="qwen_edit_uncensored">Qwen Edit Uncensored</option>
                <option value="qwen_edit">Qwen Edit</option>
                <option value="lama">LaMa (cepat)</option>
                <option value="lama_large">LaMa Large (lebih rapi, masih cepat)</option>
                <option value="lama_mpe">LaMa MPE</option>
              </select>
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-neutral-500">Prompt (opsional)</span>
              <textarea
                value={fillPrompt}
                onChange={(e) => setFillPrompt(e.target.value)}
                rows={2}
                placeholder="kosong = default: hapus sensor, isi background"
                className="border rounded px-1.5 py-1 bg-white text-neutral-900 placeholder:text-neutral-500 text-[11px] resize-none"
              />
            </label>
            <div className="flex gap-1.5 pt-0.5">
              <button
                type="button"
                onClick={applyBrush}
                disabled={!brushDirty || busy}
                className="flex-1 rounded-md bg-emerald-600 text-white px-2 py-1.5 font-medium disabled:opacity-30"
              >
                {busy ? 'Memproses…' : 'Terapkan fill'}
              </button>
              <button
                type="button"
                onClick={clearBrush}
                disabled={!brushDirty}
                className="rounded-md border px-2 py-1.5 disabled:opacity-30"
              >
                Bersihkan
              </button>
            </div>
          </div>
        )}
        {mode === 'brush' && (
          <div className="absolute left-14 bottom-3 z-40 text-[11px] bg-white/90 dark:bg-neutral-900/90 border rounded-md p-2 w-64 shadow text-neutral-500 flex flex-col gap-2">
            <span>Lukis coreng pada area yang mau ditambal cepat (LaMa), lalu tombol centang hijau di strip kiri.</span>
            <div className="flex items-center gap-1">
              {['#ff3c3c', '#ff9f1c', '#ffd93b', '#4ade80', '#38bdf8', '#a78bfa', '#f472b6', '#ffffff'].map((c) => (
                <button
                  key={c}
                  type="button"
                  onClick={() => setBrushColor(c)}
                  title={c}
                  className={`size-5 rounded border ${brushColor === c ? 'ring-2 ring-violet-500' : 'border-neutral-400'}`}
                  style={{ background: c }}
                />
              ))}
              <input
                type="color"
                value={brushColor}
                onChange={(e) => setBrushColor(e.target.value)}
                title="warna bebas"
                className="size-6 p-0 border border-neutral-400 rounded cursor-pointer"
              />
            </div>
            <label className="flex items-center gap-2">
              <span className="shrink-0">Ukuran {brushSize}px</span>
              <input
                type="range" min={6} max={80} value={brushSize}
                onChange={(e) => setBrushSize(Number(e.target.value))}
                className="w-full accent-violet-600"
              />
            </label>
          </div>
        )}
        </div>
        {/* right panel: render options + Layers + activity */}
        <div className="w-72 shrink-0 border-l flex flex-col bg-neutral-50/70 dark:bg-neutral-950/70">
          <div className="p-2.5 border-b text-xs flex flex-col gap-1.5">
            <div className="flex items-center gap-1.5 font-semibold text-[11px] text-neutral-500 uppercase tracking-wide">
              Gaya teks global
            </div>
            <label className="flex items-center gap-2">
              <span className="w-16 shrink-0 text-neutral-500">Font</span>
              <select
                value={opts.font}
                onChange={(e) => updateOpts({ ...opts, font: e.target.value })}
                className="flex-1 min-w-0 border rounded px-1 py-0.5 bg-white"
              >
                <option value="">Default</option>
                <option value="Anime Ace v05">Manga (Anime Ace)</option>
                <option value="Comic Shanns">Barat (Comic Shanns)</option>
                {EXTRA_FONTS.map((f) => (
                  <option key={f.code} value={f.code}>{f.label ?? f.code}</option>
                ))}
              </select>
            </label>
            <div className="flex items-center gap-2">
              <label className="flex items-center gap-1 flex-1 min-w-0">
                <span className="w-16 shrink-0 text-neutral-500">Ukuran</span>
                <input
                  type="number" min={0} max={200} placeholder="auto"
                  value={opts.size || ''}
                  onChange={(e) => updateOpts({ ...opts, size: Number(e.target.value) || 0 })}
                  className="w-full min-w-0 border rounded px-1 py-0.5 bg-white"
                  title="ukuran font px global (kosong = auto-fit; bisa di-override per box)"
                />
              </label>
              <label className="flex items-center gap-1 shrink-0">
                <input
                  type="checkbox" checked={opts.fgOn}
                  onChange={(e) => updateOpts({ ...opts, fgOn: e.target.checked })}
                />
                <span className="text-neutral-500">Warna</span>
                <input
                  type="color" value={opts.fg}
                  onChange={(e) => updateOpts({ ...opts, fg: e.target.value })}
                  className="w-7 h-6 border rounded"
                />
              </label>
            </div>
            <label className="flex items-center gap-1">
              <span className="w-16 shrink-0 text-neutral-500 flex items-center gap-1">
                <input
                  type="checkbox" checked={opts.outOn}
                  onChange={(e) => updateOpts({ ...opts, outOn: e.target.checked })}
                />
                Outline
              </span>
              <input
                type="color" value={opts.out}
                onChange={(e) => updateOpts({ ...opts, out: e.target.value })}
                className="w-7 h-6 border rounded"
              />
              <input
                type="number" min={0} max={20} placeholder="auto"
                value={opts.outW || ''}
                onChange={(e) => updateOpts({ ...opts, outW: Number(e.target.value) || 0 })}
                className="w-14 border rounded px-1 py-0.5 bg-white"
                title="lebar outline px (kosong = otomatis)"
              />
            </label>
          </div>
          {selected != null && selected < blocks.length && (() => {
            const b = blocks[selected];
            const st = (p: Partial<Block>) => {
              pushUndo();
              setBlocks((bs) => bs.map((x, i) => (i === selected ? { ...x, ...p } : x)));
              setDirty(true);
              setRendered([]);
            };
            return (
              <div className="p-2.5 border-b text-xs flex flex-col gap-2 bg-rose-500/5">
                <div className="font-semibold text-rose-600 flex items-center justify-between">
                  <span>Style blok #{selected + 1}</span>
                  <button
                    type="button"
                    className="text-[10px] underline text-neutral-500 hover:text-neutral-800"
                    onClick={() =>
                      st({ family: null, italic: null, weight: null, letter_spacing: null, line_height: null, align: null, fg_color: null })
                    }
                    title="hapus semua override per-blok; kembali ikut opsi global"
                  >
                    reset
                  </button>
                </div>
                <label className="flex items-center gap-2">
                  <span className="w-16 shrink-0 text-neutral-500">Font</span>
                  <select
                    value={typeof b.family === 'string' ? b.family : ''}
                    onChange={(e) => st({ family: e.target.value || null })}
                    className="flex-1 border rounded px-1 py-0.5 bg-white"
                  >
                    <option value="">Ikut global</option>
                    <option value="Anime Ace v05">Manga (Anime Ace)</option>
                    <option value="Comic Shanns">Barat (Comic Shanns)</option>
                    {EXTRA_FONTS.map((f) => (
                      <option key={f.code} value={f.code}>{f.label ?? f.code}</option>
                    ))}
                  </select>
                </label>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => st({ weight: boldOf(b) ? null : 700 })}
                    className={`w-7 h-6 border rounded text-[11px] font-bold ${boldOf(b) ? 'bg-neutral-900 text-white dark:bg-neutral-100 dark:text-neutral-900' : 'bg-white dark:bg-neutral-900'}`}
                    title="bold"
                  >
                    B
                  </button>
                  <button
                    type="button"
                    onClick={() => st({ italic: b.italic ? null : true })}
                    className={`w-7 h-6 border rounded text-[11px] italic ${b.italic ? 'bg-neutral-900 text-white dark:bg-neutral-100 dark:text-neutral-900' : 'bg-white dark:bg-neutral-900'}`}
                    title="italic"
                  >
                    I
                  </button>
                  <select
                    value={alignOf(b)}
                    onChange={(e) => st({ align: e.target.value })}
                    className="border rounded px-1 py-0.5 bg-white"
                    title="perataan baris teks"
                  >
                    <option value="left">Kiri</option>
                    <option value="center">Tengah</option>
                    <option value="right">Kanan</option>
                  </select>
                  <span className="ml-auto text-neutral-500">Warna</span>
                  <input
                    type="color"
                    value={Array.isArray(b.fg_color) ? '#' + (b.fg_color as [number, number, number]).map((v) => v.toString(16).padStart(2, '0')).join('') : (opts.fgOn ? opts.fg : '#111111')}
                    onChange={(e) => {
                      const h = e.target.value;
                      const rgb: [number, number, number] = [
                        parseInt(h.slice(1, 3), 16),
                        parseInt(h.slice(3, 5), 16),
                        parseInt(h.slice(5, 7), 16),
                      ];
                      st({ fg_color: rgb });
                    }}
                    className="w-7 h-6 border rounded"
                    title="warna teks blok ini"
                  />
                </div>
                <div className="flex items-center gap-2 text-[11px]">
                  <span className="text-neutral-500">Ukuran</span>
                  <input
                    type="number" min={0} max={200} placeholder="auto"
                    value={b.fixed_size ?? ''}
                    onChange={(e) => { const v = Number(e.target.value); st({ fixed_size: v > 0 ? v : null }); }}
                    className="w-12 border rounded px-1 py-0.5 bg-white"
                    title="ukuran px tetap untuk blok ini (kosong = auto-fit)"
                  />
                  <span className="text-neutral-500">Regang</span>
                  <input
                    type="number" step={0.5} placeholder="0"
                    value={typeof b.letter_spacing === 'number' ? b.letter_spacing : ''}
                    onChange={(e) => { const v = Number(e.target.value); st({ letter_spacing: Number.isFinite(v) && v !== 0 ? v : null }); }}
                    className="w-11 border rounded px-1 py-0.5 bg-white"
                    title="jarak antar huruf (px)"
                  />
                  <span className="text-neutral-500">Baris</span>
                  <input
                    type="number" step={0.05} min={0} placeholder="1.2"
                    value={typeof b.line_height === 'number' ? b.line_height : ''}
                    onChange={(e) => { const v = Number(e.target.value); st({ line_height: v > 0 ? v : null }); }}
                    className="w-11 border rounded px-1 py-0.5 bg-white"
                    title="tinggi baris (rasio thd ukuran font)"
                  />
                </div>
                <div className="flex items-center gap-1.5 text-[11px]">
                  <span className="text-neutral-500">Putar</span>
                  <input
                    type="range" min={-60} max={60} step={1}
                    value={Math.round(Number(b.angle) || 0)}
                    onChange={(e) => st({ angle: Number(e.target.value) })}
                    className="flex-1 min-w-0"
                    title="rotasi teks (mengikuti kemiringan aslinya; geser untuk koreksi manual)"
                  />
                  <span className="w-8 text-right tabular-nums">{Math.round(Number(b.angle) || 0)}°</span>
                  <span className="text-neutral-500">Miring</span>
                  <input
                    type="range" min={-35} max={35} step={1}
                    value={Math.round(Number(b.skew_x) || 0)}
                    onChange={(e) => { const v = Number(e.target.value); st({ skew_x: v !== 0 ? v : null }); }}
                    className="flex-1 min-w-0"
                    title="shear horizontal — penambah efek miring/morph pada teks"
                  />
                  <button
                    type="button"
                    onClick={() => st({ angle: 0, skew_x: null })}
                    className="text-[10px] underline text-neutral-500 hover:text-neutral-800"
                    title="reset rotasi & miring"
                  >
                    0°
                  </button>
                </div>
              </div>
            );
          })()}
          <div className="flex-1 min-h-0 overflow-y-auto p-2">
            <div className="flex items-center gap-1.5 text-xs font-semibold mb-1.5">
              Layers
              <span className="px-1.5 rounded-full bg-neutral-200 dark:bg-neutral-800 text-[10px] tabular-nums">
                {blocks.length}
              </span>
            </div>
            {blocks.length === 0 && (
              <p className="text-xs text-neutral-400 text-center mt-8">
                Tidak ada layer di halaman ini.
                <br />
                pakai tool "kotak teks" (kotak putus-putus) di palet kiri untuk menambah kotak teks.
              </p>
            )}
            <div className="flex flex-col gap-1">
              {blocks.map((b, i) => (
                <div
                  key={i}
                  onClick={() => selectBlock(i)}
                  className={`flex items-center gap-1 text-[11px] rounded border px-1.5 py-1 cursor-pointer ${
                    selected === i
                      ? 'border-sky-500 bg-sky-500/10'
                      : 'border-neutral-200 dark:border-neutral-800 hover:border-neutral-400'
                  } ${hidden.has(i) ? 'opacity-40' : ''}`}
                >
                  <span className="w-4 shrink-0 text-neutral-400 tabular-nums">{i + 1}</span>
                  <span className="flex-1 min-w-0">
                    <input
                      value={b.text ?? ''}
                      onFocus={() => { selectBlock(i); pushUndo(); }}
                      onChange={(e) => {
                        const v = e.target.value;
                        setBlocks((bs) => bs.map((x, j) => (j === i ? { ...x, text: v } : x)));
                        setDirty(true);
                        setRendered([]);
                      }}
                      onClick={(e) => e.stopPropagation()}
                      placeholder="(kosong)"
                      title="edit teks langsung dari Layers"
                      className={`w-full min-h-8 rounded-md border border-transparent bg-neutral-100 dark:bg-neutral-900 px-1.5 py-1 text-[13px] leading-snug outline-none ${
                        hidden.has(i)
                          ? 'text-neutral-400 dark:text-neutral-600'
                          : 'text-neutral-800 dark:text-neutral-100'
                      } placeholder:text-neutral-400 dark:placeholder:text-neutral-600 focus:border-sky-400 dark:focus:border-sky-500`}
                    />
                    {typeof b.source_text === 'string' && b.source_text.trim()
                      && b.source_text.replace(/\s+/g, ' ').trim() !== (b.text ?? '').replace(/\s+/g, ' ').trim() && (
                      <span
                        className="block truncate text-[10px] text-neutral-400"
                        title={'teks asli hasil OCR scan:\n' + b.source_text}
                      >
                        asli: {b.source_text.replace(/\s+/g, ' ').trim()}
                      </span>
                    )}
                  </span>
                  <button
                    type="button"
                    onClick={(e) => { e.stopPropagation(); toggleHidden(i); }}
                    title={hidden.has(i) ? 'tampilkan layer' : 'sembunyikan layer'}
                    className="shrink-0 hover:text-sky-600"
                  >
                    {hidden.has(i) ? <EyeOff className="size-3.5" /> : <Eye className="size-3.5" />}
                  </button>
                  <button
                    type="button"
                    onClick={(e) => { e.stopPropagation(); moveLayer(i, -1); }}
                    disabled={i === 0}
                    title="naik (urutan render)"
                    className="shrink-0 hover:text-sky-600 disabled:opacity-30"
                  >
                    <ChevronUp className="size-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={(e) => { e.stopPropagation(); moveLayer(i, 1); }}
                    disabled={i === blocks.length - 1}
                    title="turun"
                    className="shrink-0 hover:text-sky-600 disabled:opacity-30"
                  >
                    <ChevronDown className="size-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      pushUndo();
                      setBlocks((bs) => bs.filter((_, j) => j !== i));
                      setDirty(true);
                      setRendered([]);
                    }}
                    title="hapus layer"
                    className="shrink-0 hover:text-red-500"
                  >
                    <Trash2 className="size-3.5" />
                  </button>
                </div>
              ))}
            </div>
            {blocks.some((b) => !b.onomatopoeia && Array.isArray(b.bubble_polygon) && (b.bubble_polygon as unknown[]).length >= 3) && (
              <>
                <div className="flex items-center gap-1.5 text-xs font-semibold mt-3 mb-1.5">
                  Balon
                  <span className="px-1.5 rounded-full bg-neutral-200 dark:bg-neutral-800 text-[10px] tabular-nums">
                    {blocks.filter((b) => !b.onomatopoeia && Array.isArray(b.bubble_polygon) && (b.bubble_polygon as unknown[]).length >= 3).length}
                  </span>
                  <button
                    type="button"
                    onClick={() => setShowBubbles((v) => !v)}
                    title="tampilkan semua outline balon di kanvas"
                    className={`ml-auto text-[10px] rounded border px-1.5 py-0.5 flex items-center gap-1 ${
                      showBubbles ? 'border-sky-500 bg-sky-500/10 text-sky-600' : 'border-neutral-300 dark:border-neutral-700'
                    }`}
                  >
                    {showBubbles ? <><Eye className="size-3" /> semua</> : 'outline'}
                  </button>
                </div>
                <div className="flex flex-col gap-1">
                  {blocks.map((b, i) => {
                    if (b.onomatopoeia) return null; // SFX is lettering, not a balloon
                    const poly = b.bubble_polygon;
                    if (!Array.isArray(poly) || poly.length < 3) return null;
                    return (
                      <div
                        key={`b${i}`}
                        onClick={() => setBubbleHi(bubbleHi === i ? null : i)}
                        className={`flex items-center gap-1 text-[11px] rounded border px-1.5 py-1 cursor-pointer ${
                          bubbleHi === i
                            ? 'border-rose-500 bg-rose-500/10'
                            : 'border-neutral-200 dark:border-neutral-800 hover:border-neutral-400'
                        }`}
                      >
                        <span className="w-4 shrink-0 text-neutral-400 tabular-nums">{i + 1}</span>
                        <span className="flex-1 truncate text-neutral-500">
                          Balon — {(b.text ?? '').replace(/\s+/g, ' ').trim() || '(kosong)'}
                        </span>
                        <button
                          type="button"
                          onClick={(e) => { e.stopPropagation(); toggleBubbleOn(i); }}
                          title={bubblesOn.has(i) ? 'sembunyikan outline' : 'pin outline di kanvas'}
                          className={`shrink-0 hover:text-sky-600 ${bubblesOn.has(i) ? 'text-sky-600' : ''}`}
                        >
                          {bubblesOn.has(i) ? <Eye className="size-3" /> : <CircleOff className="size-3" />}
                        </button>
                      </div>
                    );
                  })}
                </div>
              </>
            )}
          </div>
          <div className="p-2 border-t text-[11px] flex flex-col gap-1.5">
            <div className="flex items-center gap-1.5">
              <span
                className={`size-2 rounded-full shrink-0 ${
                  busy ? 'bg-amber-500 animate-pulse' : error ? 'bg-red-500' : dirty ? 'bg-yellow-500' : 'bg-emerald-500'
                }`}
              />
              <span className="text-neutral-500">
                {busy ? 'Memproses…' : error ? error : dirty ? 'perubahan belum dirender' : 'siap'}
              </span>
            </div>
            <details className="text-[11px] text-neutral-500">
              <summary className="cursor-pointer select-none">ⓘ cara pakai Text Placement</summary>
              <p className="mt-1">
                Kotak garis putus-putus = area penempatan teks; klik untuk memilih, kurung biru +
                8 handle resize muncul hanya saat blok terpilih (tarik bar kecil di atas untuk
                memindah). Teks bisa langsung diedit di tempatnya, bar kecil melayang di atas teks
                membuka font/bold/warna per blok (panel &quot;Style blok&quot; di kanan juga lengkap),
                dan outline balon aslinya ikut di-highlight — blok SFX/onomatope memang tidak
                punya balon, jadi outline-nya dilewati. Panel <b>Balon</b> di Layers menampilkan
                tiap balon sebagai layer — klik barisnya untuk pin highlight, ikon mata untuk pin outline.
                Ctrl+scroll = zoom; drag tombol tengah atau Space+drag = geser kanvas (di mode
                edit, drag di area kosong juga menggeser; kursor jadi tangan saat pan). Pintasan:
                Ctrl+Z undo, Ctrl+Shift+Z redo, Ctrl+S simpan, Delete hapus layer terpilih, V/B/M/O
                ganti tool, + / − / 0 zoom, Esc tutup kartu OCR / batal pilih.
              </p>
            </details>
          </div>
        </div>
        </div>
      </div>
  );
}

function BlockBox({
  block,
  box,
  scale,
  opts,
  spaceRef,
  selected,
  onSelect,
  onStyle,
  onChange,
  onEditStart,
  onDelete,
}: {
  block: Block;
  box: Box;
  scale: number;
  opts: Opts;
  spaceRef: React.MutableRefObject<boolean>;
  selected: boolean;
  onSelect: () => void;
  onStyle: (p: Partial<Block>) => void;
  onChange: (b: Block) => void;
  onEditStart: () => void; // push ONE undo snapshot before a gesture/typing burst
  onDelete: () => void;
}) {
  const left = box.x * scale;
  const top = box.y * scale;
  const width = Math.max(24, box.w * scale);
  const height = Math.max(24, box.h * scale);

  const [active, setActive] = useState(false);

  // inline editor mirrors the engine + composite canvas exactly: same
  // auto-fit / pinned size, inner box padding, line-height and font —
  // the textarea simply REPLACES the canvas-painted text for this block
  const fsImg = engineFsForBlock(block, opts, box);
  const fontPx = Math.max(6, fsImg * scale);
  const insetPx = insetOf(box) * scale;
  const ls = lsOf(block);
  const fontCssStr = fontStrOf(fontPx, block, opts);
  const metrics = wrappedMetrics(
    block.text ?? '',
    fontCssStr,
    Math.max(10, width - 2 * insetPx),
    ls,
  );
  const linesH = (metrics ? metrics.lines : 1) * fontPx * lhOf(block);

  const drag = useRef<{
    mode: string;
    x: number;
    y: number;
    box: Box;
    block: Block;
    snapped?: boolean;
    // rot mode only: block center on screen, start angle of block + pointer
    cx?: number;
    cy?: number;
    a0?: number;
    t0?: number;
  } | null>(null);

  // undo snapshot ONCE per gesture burst (first real move/keystroke), so a
  // drag = one Ctrl+Z step and typing = one step per focus — not per pixel
  const snapText = useRef(true);
  const snapSize = useRef(true);
  // textarea/number inputs STAY MOUNTED across re-selection (ref survives),
  // so arm a fresh snapshot every time this block becomes selected; autoFocus
  // alone is unreliable for firing React's onFocus on mount
  useEffect(() => {
    if (selected) { snapText.current = false; snapSize.current = false; }
  }, [selected]);

  // while the inline editor holds focus but NO text changed yet (the common
  // case right after selecting/dragging a block), route Ctrl+Z/Y to the
  // editor undo stack instead of the textarea's empty native text-undo
  const routeUndoRedo = (changed: React.MutableRefObject<boolean>) => (e: React.KeyboardEvent) => {
    const mod = e.ctrlKey || e.metaKey;
    if (!mod || changed.current) return; // after typing, keep native text undo
    const k = e.key.toLowerCase();
    if (k === 'z' || k === 'y') {
      e.preventDefault();
      window.dispatchEvent(new KeyboardEvent('keydown', { key: k, ctrlKey: true, shiftKey: e.shiftKey }));
    }
  };

  const onPointerDown = (mode: string) => (e: React.PointerEvent) => {
    if (spaceRef.current) return; // Space = pan passthrough, never bracket drag
    if (e.button !== 0) return; // right button = context menu
    e.preventDefault();
    e.stopPropagation();
    (e.target as Element).setPointerCapture(e.pointerId);
    setActive(true);
    onSelect();
    const d: NonNullable<typeof drag.current> = { mode, x: e.clientX, y: e.clientY, box, block };
    if (mode === 'rot') {
      // rotate around the bracket's screen center; remember pointer bearing
      const pr = (e.currentTarget.parentElement ?? e.currentTarget).getBoundingClientRect();
      d.cx = pr.left + pr.width / 2;
      d.cy = pr.top + pr.height / 2;
      d.a0 = Number(block.angle) || 0;
      d.t0 = (Math.atan2(e.clientY - d.cy, e.clientX - d.cx) * 180) / Math.PI;
    }
    drag.current = d;
  };

  const onPointerMove = (e: React.PointerEvent) => {
    if (!drag.current) return;
    const d = drag.current;
    const mvx = (e.clientX - d.x) / scale;
    const mvy = (e.clientY - d.y) / scale;
    if (!d.snapped && (mvx !== 0 || mvy !== 0)) {
      d.snapped = true;
      onEditStart(); // snapshot BEFORE the first applied move
    }
    // always map from the snapshot taken at pointerdown — the `block` prop
    // is already moved by earlier moves and would cancel them out
    if (d.mode === 'rot') {
      if (!d.snapped) {
        d.snapped = true;
        onEditStart();
      }
      const ang = (Math.atan2(e.clientY - (d.cy ?? 0), e.clientX - (d.cx ?? 0)) * 180) / Math.PI;
      let v = (d.a0 ?? 0) + (ang - (d.t0 ?? 0));
      if (e.shiftKey) v = Math.round(v / 15) * 15; // Shift = 15° snap
      else if (Math.abs(((v + 180) % 360) - 180) < 2) v = 0; // magnetic 0°
      onStyle({ angle: Math.round(v) });
      return;
    }
    if (d.mode === 'movebr') {
      onChange(withBox(d.block, { x: d.box.x + mvx, y: d.box.y + mvy, w: d.box.w, h: d.box.h }));
      return;
    }
    // 8-direction resize: edge chars n/s/e/w anchor the opposite side.
    // Screen pointer deltas are rotated into the box's LOCAL axes first, so
    // a handle drag still pushes its own edge when the block is rotated.
    let { x, y, w, h } = d.box;
    let lx = mvx, ly = mvy;
    const angRad = ((Number(block.angle) || 0) * Math.PI) / 180;
    if (angRad) {
      const ca = Math.cos(angRad), sa = Math.sin(angRad);
      lx = mvx * ca + mvy * sa;
      ly = -mvx * sa + mvy * ca;
    }
    if (d.mode.includes('e')) w = Math.max(30, d.box.w + lx);
    if (d.mode.includes('w')) {
      w = Math.max(30, d.box.w - lx);
      x = d.box.x + d.box.w - w;
    }
    if (d.mode.includes('s')) h = Math.max(24, d.box.h + ly);
    if (d.mode.includes('n')) {
      h = Math.max(24, d.box.h - ly);
      y = d.box.y + d.box.h - h;
    }
    onChange(withBox(d.block, { x, y, w, h }));
  };

  const onPointerUp = () => {
    drag.current = null;
  };

  // the inline textarea's style mirrors how the block is painted on the
  // composite canvas (font, padding, centering, outline via text-shadow)
  const editStyle: React.CSSProperties = {
    fontSize: fontPx,
    textAlign: alignOf(block),
    lineHeight: lhOf(block),
    paddingLeft: insetPx,
    paddingRight: insetPx,
    paddingTop: Math.max(0, (height - linesH) / 2),
    caretColor: '#0ea5e9',
  };
  const famCss = famOf(block, opts);
  if (famCss) editStyle.fontFamily = `"${famCss}"`;
  if (boldOf(block)) editStyle.fontWeight = 700;
  if (block.italic) editStyle.fontStyle = 'italic';
  if (ls) editStyle.letterSpacing = `${ls * scale}px`;
  {
    // rotation lives on the bracket wrappers (ring, corners, band, handles,
    // knob all rotate with the block); the textarea only keeps the text-level
    // skew so the angle is never applied twice
    const sk = Number(block.skew_x) || 0;
    if (sk) editStyle.transform = `skewX(${sk}deg)`;
  }
  const brAng = Number(block.angle) || 0;
  const brTransform: React.CSSProperties | undefined = brAng
    ? { transform: `rotate(${brAng}deg)` }
    : undefined;
  editStyle.color = fillOf(block, opts);
  if (opts.outOn) {
    const o = Math.max(1, (opts.outW || 2) * scale);
    editStyle.textShadow = [
      `${o}px 0 ${opts.out}`,
      `-${o}px 0 ${opts.out}`,
      `0 ${o}px ${opts.out}`,
      `0 -${o}px ${opts.out}`,
    ].join(', ');
  }

  return (
    <>
      {/* placement bracket: the ACTUAL render target (block geometry) */}
      <div className="absolute pointer-events-none group/br" style={{ left, top, width, height }}>
        {/* bracket visuals + inline editor + handles rotate with block.angle;
            split into two wrappers so the floating type bar (rendered
            between them) stays upright */}
        <div className="absolute inset-0" style={brTransform}>
        {/* selection ring (Layers panel <-> canvas sync) */}
        {selected && (
          <div className="absolute -inset-[2px] outline outline-2 outline-offset-1 outline-rose-500/80 pointer-events-none" />
        )}
        {/* L corners + grab bar: selection-only, canvas stays clean until a
            block is picked (the dashed band below remains the click target) */}
        {selected && (
          <>
            <div className="absolute -top-[3px] -left-[3px] w-5 h-5 border-t-[3px] border-l-[3px] border-sky-400" />
            <div className="absolute -top-[3px] -right-[3px] w-5 h-5 border-t-[3px] border-r-[3px] border-sky-400" />
            <div className="absolute -bottom-[3px] -left-[3px] w-5 h-5 border-b-[3px] border-l-[3px] border-sky-400" />
            <div className="absolute -bottom-[3px] -right-[3px] w-5 h-5 border-b-[3px] border-r-[3px] border-sky-400" />
            <div
              className="absolute -top-[10px] left-1/4 right-1/4 h-[12px] bg-sky-400/80 rounded-full cursor-move pointer-events-auto"
              onPointerDown={onPointerDown('movebr')}
              onPointerMove={onPointerMove}
              onPointerUp={onPointerUp}
              title="geser area penempatan teks"
            />
          </>
        )}
        </div>
        {/* floating type bar: hovers right above the
            clicked text; flips below the block when there is no room on top */}
        {selected && (
          <div
            className="absolute flex items-center gap-1 px-1.5 py-1 rounded-md border border-rose-400 bg-white/95 shadow-lg text-[10px] text-neutral-900 whitespace-nowrap pointer-events-auto"
            style={top > 44 ? { bottom: '100%', marginBottom: 10, left: 0, zIndex: 6 } : { top: '100%', marginTop: 34, left: 0, zIndex: 6 }}
            onPointerDown={(e) => e.stopPropagation()}
          >
            <select
              value={typeof block.family === 'string' ? block.family : ''}
              onChange={(e) => onStyle({ family: e.target.value || null })}
              className="h-5 w-auto min-w-[92px] max-w-[180px] rounded border border-neutral-300 bg-white text-[10px] px-0.5"
              title="font blok ini"
            >
              <option value="">Ikut global</option>
              <option value="Anime Ace v05">Manga</option>
              <option value="Comic Shanns">Barat</option>
              {EXTRA_FONTS.map((f) => (
                <option key={f.code} value={f.code}>{f.label ?? f.code}</option>
              ))}
            </select>
            <button
              type="button"
              onClick={() => onStyle({ weight: boldOf(block) ? null : 700 })}
              className={`w-5 h-5 border rounded text-[10px] font-bold ${boldOf(block) ? 'bg-neutral-900 text-white' : 'bg-white'}`}
              title="bold"
            >
              B
            </button>
            <button
              type="button"
              onClick={() => onStyle({ italic: block.italic ? null : true })}
              className={`w-5 h-5 border rounded text-[10px] italic ${block.italic ? 'bg-neutral-900 text-white' : 'bg-white'}`}
              title="italic"
            >
              I
            </button>
            <select
              value={alignOf(block)}
              onChange={(e) => onStyle({ align: e.target.value })}
              className="h-5 rounded border border-neutral-300 bg-white text-[10px] px-0.5"
              title="perataan baris"
            >
              <option value="left">◀</option>
              <option value="center">☰</option>
              <option value="right">▶</option>
            </select>
            <input
              type="color"
              value={Array.isArray(block.fg_color) ? '#' + (block.fg_color as [number, number, number]).map((v) => v.toString(16).padStart(2, '0')).join('') : (opts.fgOn ? opts.fg : '#111111')}
              onChange={(e) => {
                const h = e.target.value;
                onStyle({ fg_color: [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)] });
              }}
              className="w-5 h-5 border rounded p-0"
              title="warna teks blok ini"
            />
            <input
              type="number"
              min={0}
              max={200}
              placeholder="px"
              className="w-10 h-5 text-[10px] rounded bg-white border border-neutral-300 text-neutral-900 px-0.5"
              value={block.fixed_size ?? ''}
              onFocus={() => { snapSize.current = false; }}
              onKeyDown={routeUndoRedo(snapSize)}
              onChange={(e) => {
                if (!snapSize.current) { snapSize.current = true; onEditStart(); }
                const v = Number(e.target.value);
                onChange({ ...block, fixed_size: v > 0 ? v : null });
              }}
              title="ukuran font px untuk blok ini (kosong = auto / ikut Ukuran global)"
            />
            <button
              type="button"
              onClick={onDelete}
              className="h-5 w-5 flex items-center justify-center rounded border border-neutral-300 bg-white text-red-600 hover:bg-red-50"
              title="hapus blok"
            >
              <Trash2 className="size-3" />
            </button>
            <button
              type="button"
              onClick={() => onStyle({ family: null, italic: null, weight: null, letter_spacing: null, line_height: null, align: null, fg_color: null })}
              className="w-5 h-5 border rounded text-[10px] bg-white hover:text-rose-600"
              title="reset override ke opsi global"
            >
              ↺
            </button>
          </div>
        )}
        <div className="absolute inset-0" style={brTransform}>
        {/* safe text band (engine inset padding); click to select+edit inline */}
        <div
          className={
            'absolute border border-dashed border-sky-400/70 ' +
            (selected ? '' : 'pointer-events-auto cursor-text')
          }
          style={{ left: insetPx, top: insetPx, right: insetPx, bottom: insetPx }}
          title="area teks aman (inset engine) — klik untuk edit langsung di tempat"
          onPointerDown={selected ? undefined : (e) => { e.stopPropagation(); onSelect(); }}
        />
        {/* inline text editor — sits exactly on the bracket and REPLACES the
            canvas-painted text for the selected block (skip in paintComposite) */}
        {selected && (
          <textarea
            autoFocus
            value={block.text ?? ''}
            onFocus={() => { snapText.current = false; }}
            onKeyDown={routeUndoRedo(snapText)}
            onChange={(e) => {
              if (!snapText.current) { snapText.current = true; onEditStart(); }
              onChange({ ...block, text: e.target.value });
            }}
            className="absolute inset-0 w-full h-full bg-transparent border-0 outline-none resize-none"
            style={{ ...editStyle, pointerEvents: 'auto', zIndex: 3 }}
            title="edit teks langsung — canvas WYSIWYG ikut ter-update"
          />
        )}
        {active && (
          <span className="absolute -bottom-5 left-0 text-[9px] leading-none px-1 py-0.5 rounded bg-sky-600/90 text-white whitespace-nowrap">
            area penempatan teks
          </span>
        )}
        {/* rotate knob under the block (same `angle` field as the style-panel
            slider): drag to rotate the lettering; Shift snaps 15°, near-0 snaps */}
        {selected && (
          <>
            <div className="absolute left-1/2 top-full h-3 w-px bg-rose-400 pointer-events-none" />
            <div
              className="absolute left-1/2 w-3.5 h-3.5 rounded-full border-2 border-rose-500 bg-white hover:bg-rose-200 pointer-events-auto"
              style={{ top: 'calc(100% + 12px)', transform: 'translateX(-50%)', cursor: 'grab', zIndex: 4 }}
              title="putar teks blok (Shift = snap 15°)"
              onPointerDown={onPointerDown('rot')}
              onPointerMove={onPointerMove}
              onPointerUp={onPointerUp}
            />
          </>
        )}
        {/* 8 resize handles on the bracket - selected block only */}
        {selected && (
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
              'absolute w-2 h-2 rounded-[2px] border border-sky-500 pointer-events-auto ' +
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
        {/* per-block controls now live INSIDE the floating type bar below —
            a separate row here used to sit exactly where the rotate knob is */}
      </div>
    </>
  );
}
