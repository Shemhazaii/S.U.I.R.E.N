#!/usr/bin/env python3
"""Generate seamless PNG tiles / wallpapers for Suiren theme backgrounds so
WebKitGTK's software path blits bitmaps instead of evaluating CSS gradients
per scroll frame (root cause of the 19fps editor scroll jank)."""
import base64, math, struct, zlib

def png_bytes(w, h, rgba_rows):
    raw = b''.join(b'\x00' + row for row in rgba_rows)
    def chunk(t, d):
        c = t + d
        return struct.pack('>I', len(d)) + c + struct.pack('>I', zlib.crc32(c))
    return (b'\x89PNG\r\n\x1a\n'
            + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw, 9))
            + chunk(b'IEND', b''))

def b64png(w, h, px):
    rows = [bytes(bytearray(p)) for y in range(h) for p in px[y * w:(y + 1) * w]]
    return base64.b64encode(png_bytes(w, h, rows)).decode()

def dot_tile(T, dot_r, fade, col):
    """centered soft dot on T x T transparent tile. col=(r,g,b,a0*255)."""
    w = h = T
    cx = cy = T / 2
    r0, r1 = dot_r, dot_r + fade
    px = []
    for y in range(h):
        for x in range(w):
            d = math.hypot(x + 0.5 - cx, y + 0.5 - cy)
            a = 0.0
            if d < r0:
                a = 1.0
            elif d < r1:
                a = (r1 - d) / (r1 - r0)
            px.append((col[0], col[1], col[2], int(col[3] * a)))
    return w, h, px

def night_tile():
    """dots (white 5%, 14px grid) + -45deg speedlines (white 1.2%) on a
    308x308 seamless tile (308 = 14*22; lines every 44px along x)."""
    T = 308
    px = []
    for y in range(T):
        for x in range(T):
            da = 0.0
            # dots on 14px grid: nearest grid intersection
            gx = (x + 0.5) % 14 - 7
            gy = (y + 0.5) % 14 - 7
            d = math.hypot(gx, gy)
            if d < 1: da = 1.0
            elif d < 1.5: da = (1.5 - d) / 0.5
            a = 0.05 * da
            # speedlines -45deg: lines where (x+y) mod 44 within 1px band
            s = (x + y) % 44
            la = 0.012 * (1.0 if s < 1 else 0.0)
            if a <= 0 and la <= 0:
                px.append((0, 0, 0, 0))
            else:
                a2 = min(1.0, a + la)
                px.append((255, 255, 255, int(255 * a2)))
    return T, T, px

def line26_tile():
    """synth: horizontal white 2% line every 26px (1px wide), tile 1x26."""
    px = [(255, 255, 255, 5 if y == 0 else 0) for y in range(26)]
    return 1, 26, px

def wallpaper(W, H, layers):
    """layers: list of radial layers (cxpx,cypx,rx,ry,r,g,b,a0, stop_frac)
    composited CSS-order (first = top)."""
    out = [[0, 0, 0, 0] for _ in range(W * H)]
    # composite bottom-up (last layer first)
    for (cx, cy, rx, ry, col, a0, stop) in reversed(layers):
        cx *= W; cy *= H; rx *= W; ry *= H
        for y in range(H):
            for x in range(W):
                d = math.hypot((x + 0.5 - cx) / rx, (y + 0.5 - cy) / ry)
                a = 0.0 if d >= stop else a0 * (1.0 - d / stop)
                if a <= 0:
                    continue
                i = y * W + x
                # source-over onto out
                oa = out[i][3] / 255
                na = a + oa * (1 - a)
                if na <= 0:
                    continue
                for k in range(3):
                    out[i][k] = int((col[k] * a + out[i][k] * oa * (1 - a)) / na)
                out[i][3] = int(255 * na)
    px = [tuple(p) for p in out]
    return W, H, px

def css_url(w, h, px):
    return "url(\"data:image/png;base64,%s\")" % b64png(w, h, px)

blocks = []

# night: dots + speedlines (white)
w, h, px = night_tile()
blocks.append(('night', f"""html[data-theme="night"] body {{
  /* perf: baked halftone tile — CSS gradient re-raster per scroll frame
     was 35ms/frame in the WebViewGTK software path (19fps editor scroll) */
  background-image: {css_url(w, h, px)};
  background-size: 308px 308px;
}}"""))

# day: dots (black 6%) + speedlines (black 1.2%) — one 308px tile like night
def day_tile():
    T = 308
    px = []
    for y in range(T):
        for x in range(T):
            gx = (x + 0.5) % 14 - 7
            gy = (y + 0.5) % 14 - 7
            d = math.hypot(gx, gy)
            da = 1.0 if d < 1 else ((1.5 - d) / 0.5 if d < 1.5 else 0.0)
            a = 0.06 * da
            s = (x + y) % 44
            la = 0.012 * (1.0 if s < 1 else 0.0)
            a2 = min(1.0, a + la)
            px.append((0, 0, 0, int(255 * a2)))
    return T, T, px
w, h, px = day_tile()
blocks.append(('day', f"""html[data-theme="day"] body {{
  background-image: {css_url(w, h, px)};
  background-size: 308px 308px;
}}"""))

# cute: dots (pinkish 8%, 16px grid)
w, h, px = dot_tile(16, 1, 0.5, (214, 96, 152, int(255 * 0.08)))
blocks.append(('cute', f"""html[data-theme="cute"] body {{
  background-image: {css_url(w, h, px)};
  background-size: 16px 16px;
}}"""))

# synth: scanlines tile + magenta top glow baked 960x540 (stretched)
lt = css_url(*line26_tile())
W = H = None
w2, h2, px2 = wallpaper(960, 540, [(0.5, 0.0, 900/1920, 500/1080, (222, 74, 178), 0.20, 0.60)])
blocks.append(('synth', f"""html[data-theme="synth"] body {{
  background-image: {lt}, {css_url(w2, h2, px2)};
  background-size: auto, 100% 100%;
}}"""))

# glassy: three big radial glows baked 960x540
w2, h2, px2 = wallpaper(960, 540, [
    (0.15, 0.05, 700/1920, 500/1080, (0, 165, 205), 0.50, 0.65),
    (0.85, 0.95, 650/1920, 480/1080, (150, 70, 225), 0.42, 0.60),
    (0.70, 0.25, 500/1920, 380/1080, (0, 195, 175), 0.28, 0.60),
])
blocks.append(('glassy', f"""html[data-theme="glassy"] {{
  background-image: {css_url(w2, h2, px2)};
  background-size: 100% 100%;
  background-attachment: fixed;
}}"""))

open('/home/shemhazai/.hermes/cache/scratch/webkitprof/theme-tiles.css', 'w').write(
    '\n\n'.join(b[1] for b in blocks) + '\n')
print('written; sizes:', {b[0]: len(b[1]) for b in blocks})
