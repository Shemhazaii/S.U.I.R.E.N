// Shared selection system — the single source of truth for the active
// selection, independent from any editing operation.
//
// Core principle: the selection defines WHERE an operation applies; the tool
// / action invoked by the user defines WHAT happens. Every selection tool
// (rect/ellipse marquee, lasso, polygon, magic wand, quick selection, text
// selection, brush scribble) writes here via boolean ops (replace/add/sub/
// intersect). Every consumer (copy/cut/paste, delete, color fill, generative
// fill / inpaint, mask export, ...) reads the SAME mask. Nothing in this
// module knows about inpaint models, prompts or tools — it is pure mask math.
//
// The mask lives in IMAGE coordinates on a full-page canvas, so it stays
// consistent under any zoom / pan / display scaling. Pixels: white (opaque)
// = selected; transparent = not selected.

export type SelOp = 'replace' | 'add' | 'sub' | 'int';

export type SelBox = { x: number; y: number; w: number; h: number };

export type PtLike = { x: number; y: number };

export class SelectionManager {
  private mask: HTMLCanvasElement;

  constructor(mask: HTMLCanvasElement) {
    this.mask = mask;
  }

  /** re-bind when the canvas element identity changes (page reload etc.) */
  attach(mask: HTMLCanvasElement) {
    this.mask = mask;
    // force the CPU-backed context from the first touch: the selection
    // mask is read back constantly (wand, bbox, edgeBand) and per-read
    // GPU sync stalls show up as editor jank in WebViewGTK
    if (mask.width) mask.getContext('2d', { willReadFrequently: true });
  }

  get canvas(): HTMLCanvasElement {
    return this.mask;
  }

  private mctx(): CanvasRenderingContext2D | null {
    if (!this.mask || !this.mask.width) return null;
    return this.mask.getContext('2d', { willReadFrequently: true });
  }

  isReady(): boolean {
    return !!this.mask && this.mask.width > 0;
  }

  /** blank full-page shape canvas, white fill preset (tools draw shapes here) */
  newShape(): [HTMLCanvasElement, CanvasRenderingContext2D] | null {
    if (!this.isReady()) return null;
    const sh = document.createElement('canvas');
    sh.width = this.mask.width;
    sh.height = this.mask.height;
    const sctx = sh.getContext('2d');
    if (!sctx) return null;
    sctx.fillStyle = '#ffffff';
    return [sh, sctx];
  }

  /** boolean-combine a white shape canvas into the mask */
  applyShape(sh: HTMLCanvasElement, op: SelOp): void {
    const mctx = this.mctx();
    if (!mctx) return;
    if (op === 'replace') {
      mctx.clearRect(0, 0, this.mask.width, this.mask.height);
      mctx.drawImage(sh, 0, 0);
    } else if (op === 'add') {
      mctx.drawImage(sh, 0, 0);
    } else if (op === 'sub') {
      mctx.save();
      mctx.globalCompositeOperation = 'destination-out';
      mctx.drawImage(sh, 0, 0);
      mctx.restore();
    } else {
      // intersect: shape ∩ mask, then that becomes the new mask
      const sctx = sh.getContext('2d');
      if (!sctx) return;
      sctx.save();
      sctx.globalCompositeOperation = 'destination-in';
      sctx.drawImage(this.mask, 0, 0);
      sctx.restore();
      mctx.clearRect(0, 0, this.mask.width, this.mask.height);
      mctx.drawImage(sh, 0, 0);
    }
  }

  /** rectangular marquee selection */
  selectRect(x: number, y: number, w: number, h: number, op: SelOp): boolean {
    const sc = this.newShape();
    if (!sc) return false;
    const [, sctx] = sc;
    sctx.fillRect(x, y, w, h);
    this.applyShape(sc[0], op);
    return true;
  }

  /** elliptical marquee selection (x,y,w,h bounding box) */
  selectEllipse(x: number, y: number, w: number, h: number, op: SelOp): boolean {
    const sc = this.newShape();
    if (!sc) return false;
    const [, sctx] = sc;
    sctx.beginPath();
    sctx.ellipse(x + w / 2, y + h / 2, Math.abs(w / 2), Math.abs(h / 2), 0, 0, Math.PI * 2);
    sctx.closePath();
    sctx.fill();
    this.applyShape(sc[0], op);
    return true;
  }

  /** free-form / polygon selection from a point list */
  selectPolygon(pts: PtLike[], op: SelOp): boolean {
    if (pts.length < 3) return false;
    const sc = this.newShape();
    if (!sc) return false;
    const [, sctx] = sc;
    sctx.beginPath();
    sctx.moveTo(pts[0].x, pts[0].y);
    for (const p of pts.slice(1)) sctx.lineTo(p.x, p.y);
    sctx.closePath();
    sctx.fill();
    this.applyShape(sc[0], op);
    return true;
  }

  /** paint one scribble segment into the mask (quick-fix brush semantics) */
  strokeSegment(x0: number, y0: number, x1: number, y1: number, width: number): void {
    const mctx = this.mctx();
    if (!mctx) return;
    mctx.save();
    mctx.globalAlpha = 1;
    mctx.strokeStyle = '#ffffff';
    mctx.lineWidth = width;
    mctx.lineCap = 'round';
    mctx.beginPath();
    mctx.moveTo(x0, y0);
    mctx.lineTo(x1, y1);
    mctx.stroke();
    mctx.restore();
  }

  /** invert: transparent <-> selected across the whole page */
  invert(): void {
    const mctx = this.mctx();
    if (!mctx) return;
    const w = this.mask.width;
    const h = this.mask.height;
    const d = mctx.getImageData(0, 0, w, h).data;
    const inv = mctx.createImageData(w, h);
    const od = inv.data;
    for (let i = 0; i < d.length; i += 4) {
      if (d[i + 3] === 0) {
        od[i] = 255;
        od[i + 1] = 255;
        od[i + 2] = 255;
        od[i + 3] = 255;
      }
    }
    mctx.clearRect(0, 0, w, h);
    mctx.putImageData(inv, 0, 0);
  }

  /** select everything (whole page) */
  selectAll(): void {
    const mctx = this.mctx();
    if (!mctx) return;
    mctx.save();
    mctx.fillStyle = '#ffffff';
    mctx.fillRect(0, 0, this.mask.width, this.mask.height);
    mctx.restore();
  }

  clear(): void {
    const mctx = this.mctx();
    if (!mctx) return;
    mctx.clearRect(0, 0, this.mask.width, this.mask.height);
  }

  hasContent(): boolean {
    if (!this.isReady()) return false;
    const ctx = this.mask.getContext('2d');
    if (!ctx) return false;
    const d = ctx.getImageData(0, 0, this.mask.width, this.mask.height).data;
    for (let i = 3; i < d.length; i += 4) if (d[i] > 0) return true;
    return false;
  }

  /** bounding box of the selected pixels (image coords), null = no selection */
  bbox(): SelBox | null {
    if (!this.isReady()) return null;
    const ctx = this.mask.getContext('2d');
    if (!ctx) return null;
    const w = this.mask.width;
    const h = this.mask.height;
    const d = ctx.getImageData(0, 0, w, h).data;
    let x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        if (d[(row + x) * 4 + 3] === 0) continue;
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
    if (x1 < 0) return null;
    return { x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1 };
  }

  /** PNG dataURL of the current mask ('' = empty). Undo history carriers. */
  snapshot(): string {
    if (!this.isReady()) return '';
    const ctx = this.mask.getContext('2d');
    if (!ctx) return '';
    const d = ctx.getImageData(0, 0, this.mask.width, this.mask.height).data;
    for (let i = 3; i < d.length; i += 4) if (d[i] > 0) return this.mask.toDataURL('image/png');
    return '';
  }

  /** restore a snapshot taken by snapshot() ('' = clear) */
  async restore(snap: string): Promise<void> {
    const mctx = this.mctx();
    if (!mctx) return;
    mctx.clearRect(0, 0, this.mask.width, this.mask.height);
    if (snap) {
      try {
        const img = await new Promise<HTMLImageElement>((res, rej) => {
          const i = new Image();
          i.onload = () => res(i);
          i.onerror = rej;
          i.src = snap;
        });
        mctx.drawImage(img, 0, 0);
      } catch {
        /* corrupt snapshot — leave the mask empty */
      }
    }
  }

  /**
   * Export the mask for the inpaint engine with growth/feather baked in.
   * The engine thresholds LUMA > 127 and ignores alpha, so the output is
   * white-on-opaque-black; feathering therefore lands in luminance (blur
   * over the black base) instead of alpha.
   */
  bake(grow: number, feather: number): string | null {
    if (!this.isReady()) return null;
    const w = this.mask.width;
    const h = this.mask.height;
    let src: HTMLCanvasElement = this.mask;
    const n = Math.round(grow);
    if (n !== 0) {
      // separable square-structuring-element morphology via offset draws
      const steps = Math.abs(n);
      let cur: HTMLCanvasElement = this.mask;
      const erode = grow < 0;
      if (erode) {
        // erode = complement -> dilate -> complement
        const c = document.createElement('canvas');
        c.width = w;
        c.height = h;
        const cc = c.getContext('2d');
        if (cc) {
          cc.fillStyle = '#ffffff';
          cc.fillRect(0, 0, w, h);
          cc.globalCompositeOperation = 'destination-out';
          cc.drawImage(this.mask, 0, 0);
          cur = c;
        }
      }
      let out = cur;
      for (let axis = 0; axis < 2; axis++) {
        const t = document.createElement('canvas');
        t.width = w;
        t.height = h;
        const tc = t.getContext('2d');
        if (!tc) break;
        for (let d = -steps; d <= steps; d++) tc.drawImage(out, axis === 0 ? d : 0, axis === 0 ? 0 : d);
        out = t;
      }
      if (erode) {
        const c2 = document.createElement('canvas');
        c2.width = w;
        c2.height = h;
        const c2c = c2.getContext('2d');
        if (c2c) {
          c2c.fillStyle = '#ffffff';
          c2c.fillRect(0, 0, w, h);
          c2c.globalCompositeOperation = 'destination-out';
          c2c.drawImage(out, 0, 0);
          out = c2;
        }
      }
      src = out;
    }
    const outc = document.createElement('canvas');
    outc.width = w;
    outc.height = h;
    const octx = outc.getContext('2d');
    if (!octx) return null;
    octx.fillStyle = '#000000';
    octx.fillRect(0, 0, w, h);
    const f = Math.round(feather);
    if (f > 0) {
      octx.filter = `blur(${f}px)`;
      if (octx.filter.includes('blur')) {
        octx.drawImage(src, 0, 0);
        octx.filter = 'none';
      } else {
        octx.drawImage(src, 0, 0); // canvas filter unsupported — hard edge stays
      }
    } else {
      octx.drawImage(src, 0, 0);
    }
    return outc.toDataURL('image/png');
  }

  /**
   * 1:1 boundary band of the current selection, tinted white — the base the
   * marching-ants overlay animates on. Recomputed only when the mask changes.
   */
  edgeBand(): HTMLCanvasElement | null {
    if (!this.isReady()) return null;
    const w = this.mask.width;
    const h = this.mask.height;
    const mk = (): [HTMLCanvasElement, CanvasRenderingContext2D] => {
      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      return [c, c.getContext('2d') as CanvasRenderingContext2D];
    };
    // edges = mask XOR (mask shifted by 1px), for both axes
    const [ex, exc] = mk();
    exc.drawImage(this.mask, 0, 0);
    exc.globalCompositeOperation = 'xor';
    exc.drawImage(this.mask, 1, 0);
    const [ey, exc2] = mk();
    exc2.drawImage(this.mask, 0, 0);
    exc2.globalCompositeOperation = 'xor';
    exc2.drawImage(this.mask, 0, 1);
    const [band, bc] = mk();
    bc.drawImage(ex, 0, 0);
    bc.drawImage(ey, 0, 0);
    // dilate ~1px so the ants stay visible at small zoom
    const [thick, tc] = mk();
    for (const [dx, dy] of [[-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]] as const) {
      tc.drawImage(band, dx, dy);
    }
    // tint white (source-in over the white preset)
    tc.globalCompositeOperation = 'source-in';
    tc.fillStyle = '#ffffff';
    tc.fillRect(0, 0, w, h);
    return thick;
  }
}
