use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use interface_image::RawImage;
use log::info;

use crate::{
    execute::ImageProcessor,
    settings::{ColorizationSettings, Detector, DetectorSettings},
    setup::Models,
};

// A page is compared at a coarse grid: JPEG color noise averages out, and it
// costs next to nothing. Channel spread above which a pixel has color:
// above tinted paper and scanner casts.
const COLOR_SPREAD: i16 = 48;
// Share of sampled pixels with color above which the page is a color page.
const COLOR_SHARE: f64 = 0.05;

/// Whether the page already has color — such pages are left alone.
pub fn is_colored(image: &RawImage) -> bool {
    let (w, h) = (image.width as usize, image.height as usize);
    if image.channels < 3 || w == 0 || h == 0 {
        return false;
    }
    let step_x = (w / 128).max(1);
    let step_y = (h / 128).max(1);
    let (mut colored, mut samples) = (0usize, 0usize);
    for y in (0..h).step_by(step_y) {
        for x in (0..w).step_by(step_x) {
            let i = (y * w + x) * image.channels as usize;
            let (r, g, b) = (image.data[i] as i16, image.data[i + 1] as i16, image.data[i + 2] as i16);
            let spread = r.max(g).max(b) - r.min(g).min(b);
            if spread > COLOR_SPREAD {
                colored += 1;
            }
            samples += 1;
        }
    }
    samples > 0 && (colored as f64 / samples as f64) > COLOR_SHARE
}

// ------------------------------------------------------------- reference match
//
// A page colorized from scratch picks its own palette, which drifts from page
// to page — the same character wears different clothes across a chapter. When
// the job already contains colored pages (a colored cover, a hand-tinted
// scan), their palette is the ground truth: transfer their ab-channel
// statistics (Reinhard) onto the generated colors, chroma-gated so ink and
// paper stay untouched.

// Lab chroma under which a pixel counts as ink/paper and is left alone.
const GRAY_CHROMA: f64 = 10.0;
// Cluster matching: pull a generated color cluster onto its matched
// reference cluster (swap), or toward the nearest reference color when no
// cluster matches (snap). High values because manga is flat-colored: a page
// reading "in the chapter's palette" matters more than local variety.
const SWAP: f64 = 0.85;
const SNAP: f64 = 0.85;
// ab-plane distance under which a generated cluster counts as the same
// color family as a reference cluster (hair, lips, clothes...).
const MATCH_AB: f64 = 35.0;
const KM_K: usize = 6;
const KM_ITERS: usize = 10;

fn srgb_to_lab(r: u8, g: u8, b: u8) -> (f64, f64, f64) {
    let lin = |c: u8| {
        let c = c as f64 / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    };
    let (rl, gl, bl) = (lin(r), lin(g), lin(b));
    // sRGB D65 -> XYZ
    let x = rl * 0.4124564 + gl * 0.3575761 + bl * 0.1804375;
    let y = rl * 0.2126729 + gl * 0.7151522 + bl * 0.0721750;
    let z = rl * 0.0193339 + gl * 0.1191920 + bl * 0.9503041;
    // D65 white point
    let (x, y, z) = (x / 0.95047, y, z / 1.08883);
    let f = |t: f64| if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
}

fn lab_to_srgb(l: f64, a: f64, b: f64) -> (u8, u8, u8) {
    let fy = (l + 16.0) / 116.0;
    let fx = a / 500.0 + fy;
    let fz = fy - b / 200.0;
    let finv = |t: f64| if t > 0.206893 { t.powf(3.0) } else { (t - 16.0 / 116.0) / 7.787 };
    let x = finv(fx) * 0.95047;
    let y = finv(fy);
    let z = finv(fz) * 1.08883;
    let rl = x * 3.2404542 + y * -1.5371385 + z * -0.4985314;
    let gl = x * -0.9692660 + y * 1.8760108 + z * 0.0415560;
    let bl = x * 0.0556434 + y * -0.2040259 + z * 1.0572252;
    let gam = |c: f64| {
        let c = c.clamp(0.0, 1.0);
        let c = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
        (c * 255.0).round().clamp(0.0, 255.0) as u8
    };
    (gam(rl), gam(gl), gam(bl))
}

/// Chromatic Lab samples on a coarse grid — cheap palette estimates.
fn sample_chroma_lab(image: &RawImage) -> Vec<[f64; 3]> {
    let (w, h) = (image.width as usize, image.height as usize);
    let ch = image.channels as usize;
    if image.channels < 3 || w == 0 || h == 0 {
        return Vec::new();
    }
    let step_x = (w / 512).max(1);
    let step_y = (h / 512).max(1);
    let mut out = Vec::new();
    for y in (0..h).step_by(step_y) {
        for x in (0..w).step_by(step_x) {
            let i = (y * w + x) * ch;
            let (l, a, b) = srgb_to_lab(image.data[i], image.data[i + 1], image.data[i + 2]);
            if (a * a + b * b).sqrt() > GRAY_CHROMA {
                out.push([l, a, b]);
            }
        }
    }
    out
}

fn ab_d(p: &[f64; 3], q: &[f64; 3]) -> f64 {
    ((p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
}

fn lab_d(p: &[f64; 3], q: &[f64; 3]) -> f64 {
    ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
}

/// Deterministic palette estimate: k-means over chromatic pixels, then
/// cluster shares. Used for stored reference palettes (color-reference
/// swatches in the project library) — same algorithm as the harmonizer,
/// so what the user sees is what a harmonization pass would key on.
/// Returns [(hex, share_of_chromatic_px)] sorted by share, empty when the
/// image has no chromatic content.
pub fn palette_clusters(image: &RawImage) -> Vec<(String, f64)> {
    let pts = sample_chroma_lab(image);
    if pts.len() < 30 {
        return Vec::new();
    }
    let cents = kmeans(&pts, KM_K, KM_ITERS);
    if cents.is_empty() {
        return Vec::new();
    }
    let mut counts = vec![0usize; cents.len()];
    for p in &pts {
        let mut bi = 0;
        let mut bd = f64::INFINITY;
        for (i, c) in cents.iter().enumerate() {
            let d = lab_d(p, c);
            if d < bd {
                bd = d;
                bi = i;
            }
        }
        counts[bi] += 1;
    }
    let total = pts.len() as f64;
    let mut out: Vec<(String, f64)> = cents
        .iter()
        .zip(&counts)
        .map(|(c, n)| {
            let (r, g, b) = lab_to_srgb(c[0], c[1], c[2]);
            (format!("#{r:02X}{g:02X}{b:02X}"), *n as f64 / total)
        })
        .collect();
    out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    out
}

/// Deterministic k-means: greedy farthest-point seeding (k-means++ style,
/// fully reproducible) + fixed iterations. Small clusters are dropped so a
/// page's palette stays readable.
fn kmeans(pts: &[[f64; 3]], k: usize, iters: usize) -> Vec<[f64; 3]> {
    if pts.len() < 30 {
        return Vec::new();
    }
    let mut cents: Vec<[f64; 3]> = vec![pts[0]];
    while cents.len() < k {
        let mut best = ([0.0; 3], -1.0);
        for p in pts.iter().step_by(7) {
            let d = cents.iter().map(|c| lab_d(p, c)).fold(f64::INFINITY, f64::min);
            if d > best.1 {
                best = (*p, d);
            }
        }
        if best.1 <= 1.0 {
            break;
        }
        cents.push(best.0);
    }
    for _ in 0..iters {
        let mut sums = vec![[0.0; 4]; cents.len()]; // l,a,b,n
        for p in pts {
            let mut bi = 0;
            let mut bd = f64::INFINITY;
            for (i, c) in cents.iter().enumerate() {
                let d = lab_d(p, c);
                if d < bd {
                    bd = d;
                    bi = i;
                }
            }
            sums[bi][0] += p[0];
            sums[bi][1] += p[1];
            sums[bi][2] += p[2];
            sums[bi][3] += 1.0;
        }
        let next: Vec<[f64; 3]> = sums
            .iter()
            .filter(|s| s[3] >= 30.0)
            .map(|s| [s[0] / s[3], s[1] / s[3], s[2] / s[3]])
            .collect();
        if next.is_empty() {
            break;
        }
        cents = next;
    }
    cents
}

/// Global mean/std ab pull — fallback for thin palettes.
struct LabStats {
    n: usize,
    mean: [f64; 2],
    std: [f64; 2],
}

fn stats_from(pts: &[[f64; 3]]) -> Option<LabStats> {
    if pts.len() < 50 {
        return None;
    }
    let n = pts.len() as f64;
    let mean = [
        pts.iter().map(|p| p[1]).sum::<f64>() / n,
        pts.iter().map(|p| p[2]).sum::<f64>() / n,
    ];
    let std = [
        (pts.iter().map(|p| (p[1] - mean[0]).powi(2)).sum::<f64>() / n).sqrt(),
        (pts.iter().map(|p| (p[2] - mean[1]).powi(2)).sum::<f64>() / n).sqrt(),
    ];
    Some(LabStats { n: pts.len(), mean, std })
}

/// Match the generated page's colors onto the reference page's palette:
/// cluster both pages' chromatic pixels, then pull each generated cluster
/// onto its matched reference color (same hue family = hair, lips, clothes
/// land on the same color as the colored pages), snapping unmatched
/// clusters toward the nearest reference color. Luminance is preserved —
//  only ab (hue/saturation) moves, and ink/paper stay untouched.
fn harmonize_with_reference(generated: &mut RawImage, reference: &RawImage) {
    let gp = sample_chroma_lab(generated);
    let rp = sample_chroma_lab(reference);
    if gp.len() < 200 || rp.len() < 200 {
        info!("Color reference: not enough chroma to match, skipping");
        return;
    }
    let mut gc = kmeans(&gp, KM_K, KM_ITERS);
    let rc = kmeans(&rp, KM_K, KM_ITERS);
    if gc.len() < 2 || rc.is_empty() {
        // Thin palette: fall back to the global mean/std pull.
        if let (Some(gs), Some(rs)) = (stats_from(&gp), stats_from(&rp)) {
            for y in 0..generated.height as usize {
                for x in 0..generated.width as usize {
                    let i = (y * generated.width as usize + x) * 3;
                    let (l, a, b) =
                        srgb_to_lab(generated.data[i], generated.data[i + 1], generated.data[i + 2]);
                    if (a * a + b * b).sqrt() <= GRAY_CHROMA {
                        continue;
                    }
                    let sc = |src: f64, gm: f64, gsd: f64, rm: f64, rsd: f64| {
                        (src - gm) / gsd.max(1.0) * rsd.max(1.0) + rm
                    };
                    let na = a + 0.6 * (sc(a, gs.mean[0], gs.std[0], rs.mean[0], rs.std[0]) - a);
                    let nb = b + 0.6 * (sc(b, gs.mean[1], gs.std[1], rs.mean[1], rs.std[1]) - b);
                    let (r, g, bl) = lab_to_srgb(l, na, nb);
                    generated.data[i] = r;
                    generated.data[i + 1] = g;
                    generated.data[i + 2] = bl;
                }
            }
            info!("Color reference: global tone pull (thin palette)");
        }
        return;
    }
    gc.sort_by(|a, b| lab_d(a, &rc[0]).partial_cmp(&lab_d(b, &rc[0])).unwrap());
    // Map each generated cluster to its reference counterpart.
    let maps: Vec<(&[f64; 3], &[f64; 3], bool)> = gc
        .iter()
        .map(|g| {
            let best = rc.iter().min_by(|x, y| ab_d(g, x).partial_cmp(&ab_d(g, y)).unwrap()).unwrap();
            (g, best, ab_d(g, best) < MATCH_AB)
        })
        .collect();
    let (w, h) = (generated.width as usize, generated.height as usize);
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            let (l, a, b) = srgb_to_lab(generated.data[i], generated.data[i + 1], generated.data[i + 2]);
            if (a * a + b * b).sqrt() <= GRAY_CHROMA {
                continue;
            }
            let p = [l, a, b];
            let (_, m, matched) = maps
                .iter()
                .min_by(|(_, g1, _), (_, g2, _)| lab_d(&p, g1).partial_cmp(&lab_d(&p, g2)).unwrap())
                .unwrap();
            let f = if *matched { SWAP } else { SNAP };
            let na = a + f * (m[1] - a);
            let nb = b + f * (m[2] - b);
            let (r, g, bl) = lab_to_srgb(l, na, nb);
            generated.data[i] = r;
            generated.data[i + 1] = g;
            generated.data[i + 2] = bl;
        }
    }
    let matched = maps.iter().filter(|(_, _, m)| *m).count();
    info!(
        "Color reference applied: {}/{} color clusters matched onto the reference palette",
        matched,
        maps.len()
    );
}

// Which originals already carry color, memoized per absolute path: a scan
// decodes the page once, every later reference lookup is free.
static COLOR_CACHE: OnceLock<Mutex<HashMap<PathBuf, bool>>> = OnceLock::new();

fn original_is_colored(path: &Path) -> bool {
    let cache = COLOR_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache.lock().unwrap().get(path) {
        return *hit;
    }
    let hit = image::open(path)
        .ok()
        .map(|img| {
            let (w, h) = (img.width() as u16, img.height() as u16);
            let rgb = img.to_rgb8();
            is_colored(&RawImage { data: rgb.into_raw(), width: w, height: h, channels: 3 })
        })
        .unwrap_or(false);
    cache.lock().unwrap().insert(path.to_path_buf(), hit);
    hit
}

fn load_rgb(path: &Path) -> Option<RawImage> {
    let img = image::open(path).ok()?.to_rgb8();
    let (w, h) = (img.width() as u16, img.height() as u16);
    Some(RawImage { data: img.into_raw(), width: w, height: h, channels: 3 })
}

/// Nearest already-colored sibling among `entries` (the job's page paths in
/// display order), searched outward from `idx`: a colored cover at the front
/// colors the whole chapter, and the closest reference keeps adjacent pages
/// most alike.
pub fn find_color_reference(entries: &[PathBuf], idx: usize) -> Option<RawImage> {
    if idx >= entries.len() {
        return None;
    }
    let mut step = 1usize;
    loop {
        let back = idx.checked_sub(step);
        let front = idx + step;
        let mut probed = false;
        for cand in [back, if front < entries.len() { Some(front) } else { None }]
            .into_iter()
            .flatten()
        {
            if cand == idx {
                continue;
            }
            probed = true;
            if original_is_colored(&entries[cand]) {
                if let Some(img) = load_rgb(&entries[cand]) {
                    info!(
                        "Color reference: page {} matched against {}",
                        idx + 1,
                        cand + 1
                    );
                    return Some(img);
                }
            }
        }
        if !probed && idx + step >= entries.len() && step > idx {
            return None;
        }
        step += 1;
    }
}

// ------------------------------------------------------------- flux coloring
//
// Reference-guided page coloring (fixed FLUX.2-klein-base-9B + mngclranm
// LoRA). The accepted bench recipe (docs/color-reference-system.md):
// per-panel crops (panel box inset 6, floored to the 16 grid), one
// generation per panel against ONE composed reference board, composite
// strictly inside the panel instance masks, and — the cross-panel part
// that matters — CHAIN REF: the anchor (largest) panel is colored from
// the project board, later panels take the ANCHOR'S RENDER as their
// reference so one character stays one character across the page.
//
// Panel masks come from the shipped rfdetr class-3 instances (page
// resolution, already resized by the detector module). Urakatsu's
// fit_to_page also runs a Farneback warp to align the model's line drift;
// the opencv bindings here carry no optflow module, so V1 aligns by
// Lanczos resize alone + the inset/erode margin. Documented, measurable.

use std::sync::Arc;

use interface_image::Mask;

/// Panel crop geometry: inset 6 like the bench, floored to 16 so the
/// generation grid and the paste-back share the same frame.
pub(crate) struct PanelCrop {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    /// Panel instance mask (page resolution), for the composite gate.
    pub mask: Arc<Mask>,
}

fn mask_bbox(m: &Mask) -> Option<(u32, u32, u32, u32)> {
    let (w, h) = (m.width as usize, m.height as usize);
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            if m.data[y * w + x] > 127 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    if x0 > x1 {
        return None;
    }
    Some((x0 as u32, y0 as u32, (x1 + 1) as u32, (y1 + 1) as u32))
}

/// Panel masks -> crops, anchor (largest area) FIRST. Degenerate panels
/// (tiny slivers, off-page noise) are dropped; overlapping masks keep
/// their own identity — the composite gates on `taken` so pixels land in
/// at most one panel.
pub(crate) fn panel_crops(panels: &[Mask]) -> Vec<PanelCrop> {
    let mut crops: Vec<PanelCrop> = Vec::new();
    for m in panels {
        let Some((x0, y0, x1, y1)) = mask_bbox(m) else {
            continue;
        };
        let (ix0, iy0) = (x0 + 6, y0 + 6);
        let (ix1, iy1) = (x1.saturating_sub(6), y1.saturating_sub(6));
        let (fx0, fy0) = (ix0 - ix0 % 16, iy0 - iy0 % 16);
        let (fx1, fy1) = (ix1 - ix1 % 16, iy1 - iy1 % 16);
        if fx1 <= fx0 || fy1 <= fy0 {
            continue;
        }
        let (w, h) = (fx1 - fx0, fy1 - fy0);
        if w < 64 || h < 64 {
            continue;
        }
        crops.push(PanelCrop {
            x: fx0,
            y: fy0,
            w,
            h,
            mask: Arc::new(m.clone()),
        });
    }
    crops.sort_by_key(|c| std::cmp::Reverse(c.w * c.h));
    crops
}

fn crop_raw(img: &RawImage, x: u32, y: u32, w: u32, h: u32) -> RawImage {
    let ch = img.channels as usize;
    let iw = img.width as usize;
    let mut data = Vec::with_capacity(w as usize * h as usize * ch);
    for row in 0..h as usize {
        let start = ((y as usize + row) * iw + x as usize) * ch;
        data.extend_from_slice(&img.data[start..start + w as usize * ch]);
    }
    RawImage {
        data,
        width: w as u16,
        height: h as u16,
        channels: img.channels,
    }
}

/// Paste `render` (generated at (gw,gh)) into `out` at the crop frame,
/// ONLY where the panel mask says inside and nothing has been painted
/// there yet; returns the pixels actually written. `taken` is updated.
fn paste_panel(
    out: &mut RawImage,
    render: &RawImage,
    crop: &PanelCrop,
    taken: &mut Vec<bool>,
) -> usize {
    let ch = out.channels as usize;
    let (pw, ph) = (out.width as usize, out.height as usize);
    // Resize the render back to crop size on the page scale (the no-
    // Farneback fit_to_page; see module docs).
    let fit = image::imageops::resize(
        &image::RgbImage::from_raw(render.width as u32, render.height as u32, render.data.clone())
            .expect("render buffer"),
        crop.w,
        crop.h,
        image::imageops::FilterType::Lanczos3,
    );
    let mw = crop.mask.width as usize;
    let mh = crop.mask.height as usize;
    let mut written = 0usize;
    for dy in 0..crop.h as usize {
        let py = crop.y as usize + dy;
        if py >= ph {
            break;
        }
        for dx in 0..crop.w as usize {
            let px = crop.x as usize + dx;
            if px >= pw {
                break;
            }
            let mi = py.min(mh - 1) * mw + px.min(mw - 1);
            if crop.mask.data[mi] <= 127 || taken[py * pw + px] {
                continue;
            }
            let si = dy * crop.w as usize + dx;
            let di = (py * pw + px) * ch;
            out.data[di..di + ch]
                .copy_from_slice(&fit.as_raw()[si * 3..si * 3 + ch.min(3)]);
            taken[py * pw + px] = true;
            written += 1;
        }
    }
    written
}

impl Models {
    /// The full reference-guided coloring pass for one page: detect panel
    /// instances (rfdetr class 3), generate per panel with the chain-ref
    /// rule, composite inside panel borders. Falls back to one page-sized
    /// generation when panels are off, undetectable, or detection fails.
    pub async fn flux_colorize(
        &self,
        image: &RawImage,
        config: &ColorizationSettings,
        board: &RawImage,
        det_config: &DetectorSettings,
        ip: &ImageProcessor,
        mut progress: impl FnMut(usize, usize),
    ) -> anyhow::Result<RawImage> {
        // VRAM hand-back before the context loads. A klein render owns the
        // card: the 832x1152 whole-page pass measured 7197 MiB of the
        // 8151 MiB RTX 5060 on this box. The failing run asked ggml for a
        // 5085 MiB graph buffer with 4010 MiB free — the pipeline's stages
        // were still resident: the in-process translator (its GPU offload
        // is fitted to whatever was free when it LOADED, i.e. a whole card
        // at boot) plus the ONNX detector/OCR/inpainter sessions the
        // pipeline keeps warm by policy. Everything here reloads lazily, so
        // the cost is one reload at the next stage, not a lost page.
        let keep_warm = std::env::var("SUIREN_KEEP_WARM")
            .map(|v| v == "1" || v == "always")
            .unwrap_or(false);
        if !keep_warm {
            if local_llama::is_loaded() {
                info!("Flux coloring: releasing the local-llama translator's VRAM before diffusion");
                local_llama::release();
            }
            if base_util::onnx::stage_unload_forced() || base_util::onnx::small_gpu() {
                info!("Flux coloring: handing the ONNX stage sessions back before diffusion");
                self.release_stage_gpu().await;
            }
        }
        let colorizer = self.get_colorizer(crate::settings::Colorizer::Flux2Klein);
        let options = interface_colorizer::ColorizeOptions {
            size: config.size.unwrap_or(512),
            // Base-9B renders draw their own crisp lines; blending solid
            // ink back DOUBLES lines on this model (rejected in the V6
            // bench) — the flip from manga-light's default-on.
            keep_ink: config.keep_ink.unwrap_or(false),
            prompt: config
                .prompt
                .clone()
                .filter(|p| !p.trim().is_empty())
                .unwrap_or_else(|| "mngclranm".to_owned()),
            lora_weight: config.lora_weight.unwrap_or(1.0),
            steps: config.steps.unwrap_or(20),
            cfg: config.cfg.unwrap_or(5.0),
            seed: config.seed.unwrap_or(0),
        };

        let use_panels = config.panels.unwrap_or(true);
        let chain = config.chain_ref.unwrap_or(true);
        let crops: Vec<PanelCrop> = if use_panels {
            let det = match self
                .get_detector(Detector::RfDetr)
                .detect(image, det_config.preprocessor, det_config.options, ip)
                .await
            {
                Ok(d) => Some(d),
                Err(e) => {
                    info!("Flux coloring: panel detection failed ({e:#}); whole-page pass");
                    None
                }
            };
            det.map(|d| panel_crops(&d.panel_instances)).unwrap_or_default()
        } else {
            Vec::new()
        };

        // Panel detection just used the detector; hand it (and anything it
        // pulled in) back before the per-panel chain-ref generations, which
        // each want the same whole-card headroom as the page pass above.
        if !crops.is_empty() && !keep_warm && (base_util::onnx::small_gpu() || base_util::onnx::stage_unload_forced()) {
            info!("Flux coloring: handing the panel detector's GPU session back before diffusion");
            self.release_stage_gpu().await;
        }

        if crops.is_empty() {
            // Whole-page single generation: the LoRA still consumes
            // exactly target + board.
            info!("Flux coloring: whole-page pass {}x{}", image.width, image.height);
            progress(1, 1);
            let out = colorizer
                .colorize_with_reference(image, std::slice::from_ref(board), &options)
                .await?;
            // Fit the render back to page pixels (same no-Farneback rule).
            let fit = image::imageops::resize(
                &image::RgbImage::from_raw(
                    out.width as u32,
                    out.height as u32,
                    out.data.clone(),
                )
                .expect("render buffer"),
                image.width as u32,
                image.height as u32,
                image::imageops::FilterType::Lanczos3,
            );
            return Ok(RawImage {
                data: fit.into_raw(),
                width: image.width,
                height: image.height,
                channels: 3,
            });
        }

        info!("Flux coloring: {} panel(s), chain_ref={chain}", crops.len());
        let mut out = image.clone();
        let mut taken = vec![false; (image.width as usize) * (image.height as usize)];
        let mut anchor_render: Option<RawImage> = None;
        for (n, crop) in crops.iter().enumerate() {
            let crop_img = crop_raw(image, crop.x, crop.y, crop.w, crop.h);
            // Image 2 for this call: project board for the anchor, then
            // the anchor's render for every later panel (bench-proven
            // identity chain). Never a previous page's OUTPUT as truth —
            // only renders made in this same job against the board.
            let reference = match (n, chain, anchor_render.as_ref()) {
                (0, _, _) | (_, false, _) | (_, _, None) => board.clone(),
                (_, _, Some(render)) => render.clone(),
            };
            progress(n + 1, crops.len());
            let render = colorizer
                .colorize_with_reference(&crop_img, std::slice::from_ref(&reference), &options)
                .await?;
            if n == 0 {
                anchor_render = Some(render.clone());
            }
            let written = paste_panel(&mut out, &render, crop, &mut taken);
            info!(
                "Flux coloring: panel {} of {} ({}x{}) -> {written}px composited",
                n + 1,
                crops.len(),
                crop.w,
                crop.h
            );
        }
        Ok(out)
    }
}

impl Models {
    /// Paint the page when a colorizer is configured and the page is black
    /// and white. Ok(None) leaves the page as it is. `reference` — an
    /// already-colored sibling page — anchors the generated palette when
    /// use_reference is on (the default). The Flux2Klein variant ignores
    /// that sibling-scan path: it is reference-conditioned through
    /// `reference_paths` (composed project boards), which is the whole
    /// point of the pairing.
    pub async fn run_colorizer(
        &self,
        image: &RawImage,
        config: &ColorizationSettings,
        _ip: &ImageProcessor,
        reference: Option<&RawImage>,
    ) -> anyhow::Result<Option<RawImage>> {
        let Some(colorizer) = config.colorizer else {
            return Ok(None);
        };
        if is_colored(image) {
            info!("Colorization: page already has color, leaving it alone");
            return Ok(None);
        }
        // Reference-conditioned path: the project's composed color board
        // arrives as an engine-relative path; palette harmonization is
        // skipped for it on purpose — reference conditioning IS the
        // palette mechanism here, double-anchoring would fight it.
        if colorizer == crate::settings::Colorizer::Flux2Klein {
            let rel = config.reference_paths.first().ok_or_else(|| {
                anyhow::anyhow!("Flux2Klein coloring needs a color reference board")
            })?;
            if !rel.starts_with("files/") || rel.contains("..") {
                anyhow::bail!("unsafe color reference path {rel}");
            }
            let opened = image::open(crate::ws::root().join(rel))
                .map_err(|e| anyhow::anyhow!("color reference {rel}: {e}"))?
                .into_rgb8();
            let (bw, bh) = (opened.width(), opened.height());
            let board = RawImage {
                data: opened.into_raw(),
                width: bw as u16,
                height: bh as u16,
                channels: 3,
            };
            let out = self
                .flux_colorize(
                    image,
                    config,
                    &board,
                    &crate::settings::DetectorSettings::default(),
                    _ip,
                    |_n, _t| {},
                )
                .await?;
            return Ok(Some(out));
        }
        info!("Run Colorizer: {:?}", colorizer);
        let options = interface_colorizer::ColorizeOptions {
            size: config.size.unwrap_or(512),
            keep_ink: config.keep_ink.unwrap_or(true),
            ..Default::default()
        };
        let mut colored = self
            .get_colorizer(colorizer)
            .colorize(image, &options)
            .await?;
        if config.use_reference.unwrap_or(true) {
            if let Some(reference) = reference {
                harmonize_with_reference(&mut colored, reference);
            }
        }
        Ok(Some(colored))
    }
}
