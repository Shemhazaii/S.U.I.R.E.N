// P4 texture-tier spike: reconstructors for condemned regions that sit on
// REPETITIVE structure (hatching, screentone, gradients-with-line-art) where
// LaMa smears and Telea flattens. Compiled in always, but the opencv xphoto
// backends only exist when simple-runtime is built with `texture-spike`
// (enables opencv/xphoto — contrib; CI pin watch, docs §8 risk row). The tier
// never runs unless a nonzero texture_mode is selected, and nothing selects
// one by default: this is evaluation code, not a shipped path.
//
// Spike A: opencv xphoto inpaint — INPAINT_SHIFTMAP (dominant patch
// transformations; expects intensity-first colorspace) and FSR (frequency
// selective reconstruction; BGR native). NOTE xphoto mask convention is
// INVERTED vs photo::inpaint: nonzero = VALID, zero = to be inpainted.
// Spike B: in-house ring-annulus PatchMatch-lite: coarse-to-fine exhaustive
// nearest-neighbor 8px patch copy from the hole's own context (no NNF
// propagation — the population is single components, brute force wins on
// simplicity and determinism.
//
// SPIKE VERDICT (2026-12-23, corpus runs p4_shiftmap/fsr_best/patch vs run9):
// FAILED the "beat LaMa windows at equal or lower cost" gate. shiftmap
// aborts in C++ on small holes (guard added below); fsr_best smears like
// Telea and costs up to 18 s on one 147x114 region; patch-fill is ~free
// (<1 ms) and passes the numeric evaluator on every condemned region
// (manhattan ghost dark-pixels 607->134) but VISUALLY fails 4/7 sampled
// regions: staircase edges on flat/gradient areas, streaky smudge on the
// chibi face, color-bleed lines, sawtooth bite on high-contrast outlines.
// NOTE for the evaluator: tex fills score low dev_r / high edge_r — it
// cannot see patch-synthesis artifacts; visual grading remains the gate.
// Decision per plan: classifier kept (P3), reconstructors NOT promoted.
// This module stays compiled-out of shipped builds (cargo feature
// `texture-spike`) and unreachable without SUIREN_TEXTURE. Do not enable.

use interface_image::RawImage;

pub(crate) const TEX_SHIFTMAP: u8 = 1;
pub(crate) const TEX_FSR_BEST: u8 = 2;
pub(crate) const TEX_FSR_FAST: u8 = 3;
pub(crate) const TEX_PATCH: u8 = 4;

/// Fill the crop's hole (cmask>127) by texture synthesis. Returns the filled
/// crop at the SAME size, or None if the algorithm failed. The caller still
/// composites strictly under the original component mask; nothing outside the
/// hole is relied upon here, but implementations also keep it byte-identical.
pub(crate) fn fill_crop(crop: &RawImage, cmask: &[u8], mode: u8) -> Option<RawImage> {
    match mode {
        TEX_SHIFTMAP | TEX_FSR_BEST | TEX_FSR_FAST => xphoto_fill(crop, cmask, mode),
        TEX_PATCH => patch_fill(crop, cmask).map(|data| RawImage {
            data,
            width: crop.width,
            height: crop.height,
            channels: 3,
        }),
        _ => None,
    }
}

fn crop_to_mat(crop: &RawImage) -> Option<(opencv::core::Mat, usize, usize)> {
    use opencv::prelude::*;
    let cw = crop.width as usize;
    let ch = crop.height as usize;
    let mut src = opencv::core::Mat::zeros(ch as i32, cw as i32, opencv::core::CV_8UC3)
        .and_then(|e| e.to_mat())
        .ok()?;
    unsafe {
        std::ptr::copy_nonoverlapping(crop.data.as_ptr(), src.data_mut(), crop.data.len());
    }
    Some((src, cw, ch))
}

#[cfg(feature = "texture-spike")]
fn xphoto_fill(crop: &RawImage, cmask: &[u8], mode: u8) -> Option<RawImage> {
    use opencv::prelude::*;
    let (mut src, cw, ch) = crop_to_mat(crop)?;
    // xphoto: 255 = keep, 0 = inpaint (INVERTED vs photo::inpaint)
    let mut xmask = opencv::core::Mat::zeros(ch as i32, cw as i32, opencv::core::CV_8UC1)
        .and_then(|e| e.to_mat())
        .ok()?;
    let inv: Vec<u8> = cmask.iter().map(|&v| if v > 127 { 0 } else { 255 }).collect();
    unsafe {
        std::ptr::copy_nonoverlapping(inv.as_ptr(), xmask.data_mut(), inv.len());
    }
    let mut dst = opencv::core::Mat::default();
    if mode == TEX_SHIFTMAP {
        // xphoto SHIFTMAP aborts (C++ vector index assert) on small holes:
        // measured on the P4 corpus (manhattan 43x60 ghost) — it needs large
        // regions to estimate a shift map. Refuse small holes instead of
        // crashing the process; caller falls back to the ladder's final rung.
        let (mut ax, mut ay, mut bx, mut by) = (usize::MAX, usize::MAX, 0usize, 0usize);
        let mut area = 0usize;
        for y in 0..ch {
            for x in 0..cw {
                if cmask[y * cw + x] > 127 {
                    area += 1;
                    ax = ax.min(x);
                    ay = ay.min(y);
                    bx = bx.max(x);
                    by = by.max(y);
                }
            }
        }
        if bx.saturating_sub(ax) < 96 || by.saturating_sub(ay) < 96 || area < 4000 {
            return None;
        }
    }
    let mut res = if mode == TEX_SHIFTMAP {
        // shift-map wants intensity-first: work in Lab, convert back
        let mut lab = opencv::core::Mat::default();
        opencv::imgproc::cvt_color(
            &src,
            &mut lab,
            opencv::imgproc::ColorConversionCodes::COLOR_BGR2Lab as i32,
            0,
            opencv::core::AlgorithmHint::ALGO_HINT_DEFAULT,
        )
        .ok()?;
        opencv::xphoto::inpaint(&lab, &xmask, &mut dst, 0).ok()?;
        let mut bgr = opencv::core::Mat::default();
        opencv::imgproc::cvt_color(
            &dst,
            &mut bgr,
            opencv::imgproc::ColorConversionCodes::COLOR_Lab2BGR as i32,
            0,
            opencv::core::AlgorithmHint::ALGO_HINT_DEFAULT,
        )
        .ok()?;
        bgr
    } else {
        let algo = if mode == TEX_FSR_BEST { 1 } else { 2 };
        opencv::xphoto::inpaint(&src, &xmask, &mut dst, algo).ok()?;
        dst
    };
    if res.rows() != ch as i32 || res.cols() != cw as i32 || res.channels() != 3 {
        return None;
    }
    let dd = base_util::opencv_utils::as_slice::<u8>(&mut res);
    if dd.len() < cw * ch * 3 {
        return None;
    }
    let mut out = crop.data.clone();
    for y in 0..ch {
        for x in 0..cw {
            if cmask[y * cw + x] > 127 {
                let d = (y * cw + x) * 3;
                out[d..d + 3].copy_from_slice(&dd[d..d + 3]);
            }
        }
    }
    let _ = src;
    Some(RawImage {
        data: out,
        width: crop.width,
        height: crop.height,
        channels: 3,
    })
}

#[cfg(not(feature = "texture-spike"))]
fn xphoto_fill(_crop: &RawImage, _cmask: &[u8], _mode: u8) -> Option<RawImage> {
    // xphoto bindings not compiled in (feature `texture-spike` off)
    None
}

/// Spike B: guided two-resolution patch synthesis from the hole's own ring.
/// For each hole patch (stride 4): the candidate SEARCH runs on a 1/4-scale
/// copy (coarse ring = several texture periods wide → phase-robust choice),
/// then the choice is refined by full-res SSD against known full-res ring
/// pixels within ±8px of the coarse best, and the COPY is full-res. The
/// coarse copy is updated with each chosen patch so fills propagate.
/// Exhaustive coarse scan is affordable here (crops are a few hundred px).
pub(crate) fn patch_fill(crop: &RawImage, cmask: &[u8]) -> Option<Vec<u8>> {
    let cw = crop.width as usize;
    let ch = crop.height as usize;
    if cw < 16 || ch < 16 {
        return None;
    }
    let mut img = crop.data.clone();
    let mut mask = cmask.to_vec();

    const S: usize = 4;
    let (dw, dh) = (cw / S, ch / S);
    if dw < 6 || dh < 6 {
        // small crop: plain full-res pass, wide search
        synth_patches(&mut img, &mut mask, cw, ch, 8, 4, 24);
        return Some(img);
    }
    let mut dimg = vec![0u8; dw * dh * 3];
    let mut dmask = vec![0u8; dw * dh];
    for y in 0..dh {
        for x in 0..dw {
            let (mut r, mut g, mut b, mut cnt, mut holes) = (0u32, 0u32, 0u32, 0u32, 0u32);
            for dy in 0..S {
                for dx in 0..S {
                    let mi = (y * S + dy) * cw + x * S + dx;
                    if cmask[mi] > 127 {
                        holes += 1;
                    } else {
                        let p = mi * 3;
                        r += img[p] as u32;
                        g += img[p + 1] as u32;
                        b += img[p + 2] as u32;
                        cnt += 1;
                    }
                }
            }
            let q = (y * dw + x) * 3;
            if cnt > 0 {
                dimg[q] = (r / cnt) as u8;
                dimg[q + 1] = (g / cnt) as u8;
                dimg[q + 2] = (b / cnt) as u8;
            }
            dmask[y * dw + x] = if holes * 2 > (S * S) as u32 { 255 } else { 0 };
        }
    }

    const P: usize = 8; // full-res patch (coarse patch = same 8 coarse px = 32 full px)
    let ring: Vec<(i32, i32)> = {
        let mut r = Vec::new();
        for dy in -1..=(P as i32) {
            for dx in -1..=(P as i32) {
                if dy < 0 || dy >= P as i32 || dx < 0 || dx >= P as i32 {
                    r.push((dx, dy));
                }
            }
        }
        r
    };

    let mut ty = 0usize;
    while ty < ch {
        let mut tx = 0usize;
        while tx < cw {
            if mask[ty * cw + tx] > 127 {
                // full-res known ring
                let mut known: Vec<(i32, i32, [u8; 3])> = Vec::new();
                for &(dx, dy) in &ring {
                    let (px, py) = (tx as i32 + dx, ty as i32 + dy);
                    if px < 0 || py < 0 || px >= cw as i32 || py >= ch as i32 {
                        continue;
                    }
                    let q = py as usize * cw + px as usize;
                    if mask[q] == 0 {
                        let s = q * 3;
                        known.push((dx, dy, [img[s], img[s + 1], img[s + 2]]));
                    }
                }
                let ctx = if known.is_empty() { None } else { Some(known) };
                let cty = ty / S;
                let ctx0 = tx / S;
                let mut best: Option<(u64, i32, i32)> = None;
                // 1) coarse exhaustive search (coarse ring SSD)
                let cknown: Vec<(i32, i32, [u8; 3])> = {
                    let mut v = Vec::new();
                    for &(dx, dy) in &ring {
                        let (px, py) = (ctx0 as i32 + dx, cty as i32 + dy);
                        if px < 0 || py < 0 || px >= dw as i32 || py >= dh as i32 {
                            continue;
                        }
                        let q = py as usize * dw + px as usize;
                        if dmask[q] == 0 {
                            let s = q * 3;
                            v.push((dx, dy, [dimg[s], dimg[s + 1], dimg[s + 2]]));
                        }
                    }
                    v
                };
                if !cknown.is_empty() {
                    // ring extends 1px beyond the candidate patch: keep it in bounds
                    let mut cy = 1usize;
                    while cy + P + 1 <= dh {
                        let mut cx = 1usize;
                        while cx + P + 1 <= dw {
                            if patch_fully_open(&dmask, dw, P, cx, cy) {
                                let mut ssd = 0u64;
                                for &(dx, dy, val) in &cknown {
                                    let q = ((cy as i32 + dy) as usize * dw + (cx as i32 + dx) as usize) * 3;
                                    for c in 0..3 {
                                        let d = dimg[q + c] as i32 - val[c] as i32;
                                        ssd += (d * d) as u64;
                                    }
                                    if best.map_or(false, |(b, _, _)| ssd >= b) {
                                        break;
                                    }
                                }
                                if best.map_or(true, |(b, _, _)| ssd < b) {
                                    best = Some((ssd, cx as i32, cy as i32));
                                }
                            }
                            cx += 4;
                        }
                        cy += 4;
                    }
                }
                // 2) fine refine near the coarse best (or full exhaustive
                // fallback when there is no usable coarse match)
                let (fx0, fx1, fy0, fy1) = match best {
                    Some((_, cx, cy)) => (
                        (cx * S as i32 - 8).max(1),
                        (cx * S as i32 + 8).min(cw as i32 - P as i32 - 1),
                        (cy * S as i32 - 8).max(1),
                        (cy * S as i32 + 8).min(ch as i32 - P as i32 - 1),
                    ),
                    None => (1i32, cw as i32 - P as i32 - 1, 1i32, ch as i32 - P as i32 - 1),
                };
                if let Some(ctxv) = &ctx {
                    let mut fbest: Option<(u64, i32, i32)> = None;
                    let mut fy = fy0;
                    while fy < fy1 {
                        let mut fx = fx0;
                        while fx < fx1 {
                            if patch_fully_open_i(&mask, cw, P, fx, fy) {
                                let mut ssd = 0u64;
                                for &(dx, dy, val) in ctxv {
                                    let q = ((fy + dy) as usize * cw + (fx + dx) as usize) * 3;
                                    for c in 0..3 {
                                        let d = img[q + c] as i32 - val[c] as i32;
                                        ssd += (d * d) as u64;
                                    }
                                    if fbest.map_or(false, |(b, _, _)| ssd >= b) {
                                        break;
                                    }
                                }
                                if fbest.map_or(true, |(b, _, _)| ssd < b) {
                                    fbest = Some((ssd, fx, fy));
                                    if ssd == 0 {
                                        break;
                                    }
                                }
                            }
                            fx += 2;
                        }
                        fy += 2;
                    }
                    if let Some((_, fx, fy)) = fbest {
                        for dy in 0..P {
                            for dx in 0..P {
                                let q = (ty + dy) * cw + tx + dx;
                                if mask[q] > 127 {
                                    let d = q * 3;
                                    let s = ((fy as usize + dy) * cw + fx as usize + dx) * 3;
                                    let t = [img[s], img[s + 1], img[s + 2]];
                                    img[d] = t[0];
                                    img[d + 1] = t[1];
                                    img[d + 2] = t[2];
                                    mask[q] = 0;
                                }
                            }
                        }
                        // propagate: coarse cells take the copied patch's mean
                        let (mut r, mut g, mut b) = (0u32, 0u32, 0u32);
                        for dy in 0..P {
                            for dx in 0..P {
                                let s = ((fy as usize + dy) * cw + fx as usize + dx) * 3;
                                r += img[s] as u32;
                                g += img[s + 1] as u32;
                                b += img[s + 2] as u32;
                            }
                        }
                        let n = (P * P) as u32;
                        let (py0, py1) = (ty / S, ((ty + P + S - 1) / S).min(dh));
                        let (px0, px1) = (tx / S, ((tx + P + S - 1) / S).min(dw));
                        for y in py0..py1 {
                            for x in px0..px1 {
                                if dmask[y * dw + x] > 127 {
                                    let q = (y * dw + x) * 3;
                                    dimg[q] = (r / n) as u8;
                                    dimg[q + 1] = (g / n) as u8;
                                    dimg[q + 2] = (b / n) as u8;
                                    dmask[y * dw + x] = 0;
                                }
                            }
                        }
                    }
                }
            }
            tx += 4;
        }
        ty += 4;
    }
    Some(img)
}

/// True iff a p x p patch at (tx,ty) contains no hole pixel (usize coords).
fn patch_fully_open(mask: &[u8], w: usize, p: usize, tx: usize, ty: usize) -> bool {
    for y in ty..ty + p {
        if mask[y * w + tx..y * w + tx + p].iter().any(|&v| v > 127) {
            return false;
        }
    }
    true
}

/// Same with signed coords (bounds-checked).
fn patch_fully_open_i(mask: &[u8], w: usize, p: usize, tx: i32, ty: i32) -> bool {
    if tx < 0 || ty < 0 || tx as usize + p > mask.len() / w || ty as usize + p > mask.len() / w {
        return false;
    }
    patch_fully_open(mask, w, p, tx as usize, ty as usize)
}

/// One patch-synthesis pass on `img` (w*h*3) with hole mask (w*h). Patch size
/// `p`, stride `stride`; candidates searched within `search` px (usize::MAX =
/// anywhere in the crop). Candidates must be fully outside the hole mask.
fn synth_patches(
    img: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    w: usize,
    h: usize,
    p: usize,
    stride: usize,
    search: usize,
) {
    let filled = mask.clone();
    // candidate map: top-left valid iff p x p fully non-hole (using original)
    // AND its 1px ring stays in-bounds
    let cand_ok = |tx: usize, ty: usize| -> bool {
        if tx < 1 || ty < 1 || tx + p + 1 > w || ty + p + 1 > h {
            return false;
        }
        for y in ty..ty + p {
            let row = &filled[y * w + tx..y * w + tx + p];
            if row.iter().any(|&v| v > 127) {
                return false;
            }
        }
        true
    };
    // ring offsets around a p x p patch (1px collar, 8-connectivity band)
    let ring: Vec<(i32, i32)> = {
        let mut r = Vec::new();
        for dy in -1..=(p as i32) {
            for dx in -1..=(p as i32) {
                let edge = dy < 0 || dy >= p as i32 || dx < 0 || dx >= p as i32;
                if edge {
                    r.push((dx, dy));
                }
            }
        }
        r
    };
    let mut ty = 0usize;
    while ty < h {
        let mut tx = 0usize;
        while tx < w {
            if mask[ty * w + tx] > 127 {
                // hole patch target at (tx,ty): known ring pixels
                let mut known: Vec<(i32, i32, [u8; 3])> = Vec::new();
                for &(dx, dy) in &ring {
                    let (px, py) = (tx as i32 + dx, ty as i32 + dy);
                    if px < 0 || py < 0 || px >= w as i32 || py >= h as i32 {
                        continue;
                    }
                    let q = (py as usize * w + px as usize);
                    if mask[q] == 0 {
                        let s = q * 3;
                        known.push((dx, dy, [img[s], img[s + 1], img[s + 2]]));
                    }
                }
                if known.is_empty() {
                    tx += stride;
                    continue;
                }
                let (sx0, sx1) = if search == usize::MAX {
                    (0i32, w as i32)
                } else {
                    (tx as i32 - search as i32, (tx + search + p).min(w) as i32)
                };
                let (sy0, sy1) = if search == usize::MAX {
                    (0i32, h as i32)
                } else {
                    (ty as i32 - search as i32, (ty + search + p).min(h) as i32)
                };
                let mut best: Option<(u64, i32, i32)> = None;
                let mut cy = sy0;
                while cy < sy1 {
                    let mut cx = sx0;
                    while cx < sx1 {
                        if (cx, cy) != (tx as i32, ty as i32) && cand_ok(cx as usize, cy as usize) {
                            let mut ssd = 0u64;
                            for &(dx, dy, v) in &known {
                                let q = ((cy + dy) as usize * w + (cx + dx) as usize) * 3;
                                for c in 0..3 {
                                    let d = img[q + c] as i32 - v[c] as i32;
                                    ssd += (d * d) as u64;
                                }
                                if best.map_or(false, |(b, _, _)| ssd >= b) {
                                    break;
                                }
                            }
                            if best.map_or(true, |(b, _, _)| ssd < b) {
                                best = Some((ssd, cx, cy));
                                if ssd == 0 {
                                    break;
                                }
                            }
                        }
                        cx += stride as i32;
                    }
                    cy += stride as i32;
                }
                if let Some((_, cx, cy)) = best {
                    for dy in 0..p {
                        for dx in 0..p {
                            let q = (ty + dy) * w + tx + dx;
                            if mask[q] > 127 {
                                let d = q * 3;
                                let s = ((cy as usize + dy) * w + cx as usize + dx) * 3;
                                let t = [img[s], img[s + 1], img[s + 2]];
                                img[d] = t[0];
                                img[d + 1] = t[1];
                                img[d + 2] = t[2];
                                mask[q] = 0;
                            }
                        }
                    }
                }
            }
            tx += stride;
        }
        ty += stride;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checker(w: usize, h: usize, cell: usize, hole: (usize, usize, usize, usize)) -> (RawImage, Vec<u8>, Vec<u8>) {
        let mut data = vec![0u8; w * h * 3];
        let mut cmask = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let v = if ((x / cell) + (y / cell)) % 2 == 0 { 230 } else { 40 };
                let p = (y * w + x) * 3;
                for c in 0..3 {
                    data[p + c] = v;
                }
                let (hx0, hy0, hx1, hy1) = hole;
                if x >= hx0 && x < hx1 && y >= hy0 && y < hy1 {
                    cmask[y * w + x] = 255;
                }
            }
        }
        (
            RawImage {
                data: data.clone(),
                width: w as u16,
                height: h as u16,
                channels: 3,
            },
            cmask.clone(),
            data,
        )
    }

    fn err_vs_truth(img: &RawImage, truth: &[u8], cmask: &[u8]) -> f64 {
        let mut s = 0.0;
        let mut n = 0;
        for i in 0..cmask.len() {
            if cmask[i] > 127 {
                for c in 0..3 {
                    s += (img.data[i * 3 + c] as f64 - truth[i * 3 + c] as f64).abs();
                }
                n += 1;
            }
        }
        s / (n as f64 * 3.0)
    }

    #[test]
    fn patch_fill_reproduces_checker_phase() {
        let (crop, cmask, truth) = checker(96, 96, 8, (38, 38, 62, 62)); // 24x24 hole
        let out = fill_crop(&crop, &cmask, TEX_PATCH).expect("patch fill");
        let e = err_vs_truth(&out, &truth, &cmask);
        assert!(e < 40.0, "patch fill should lock the 8px checker phase, err={e}");
        // untouched outside
        for i in 0..cmask.len() {
            if cmask[i] == 0 {
                assert_eq!(&out.data[i * 3..i * 3 + 3], &truth[i * 3..i * 3 + 3]);
            }
        }
    }

    #[cfg(feature = "texture-spike")]
    #[test]
    fn xphoto_backend_fills_and_preserves_context() {
        let (crop, cmask, truth) = checker(96, 96, 8, (38, 38, 62, 62));
        // small hole: shiftmap must refuse (C++ abort guard), FSR must fill
        assert!(fill_crop(&crop, &cmask, TEX_SHIFTMAP).is_none());
        for mode in [TEX_FSR_BEST, TEX_FSR_FAST] {
            let out = fill_crop(&crop, &cmask, mode).expect("xphoto fill");
            assert!(err_vs_truth(&out, &truth, &cmask) < 60.0, "mode {mode} err");
            for i in 0..cmask.len() {
                if cmask[i] == 0 {
                    assert_eq!(&out.data[i * 3..i * 3 + 3], &truth[i * 3..i * 3 + 3]);
                }
            }
        }
    }
}
