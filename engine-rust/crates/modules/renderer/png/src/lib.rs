use std::collections::HashMap;

use anyhow::bail;
use cosmic_text::{
    Align, Attrs, Buffer, Color, FontSystem, LayoutRun, Metrics, Shaping, Stretch, Style,
    SwashCache, Weight, Wrap,
};

use export::Export;
use interface_image::{DimType, Mask, RawImage};

mod balance;
use balance::{Tok, TokKind};
use opencv::{
    core::{Mat, MatTraitConst, Point, Scalar, Size, BORDER_CONSTANT},
    imgproc::{self, dilate, morphology_default_border_value},
};
use ordered_float::OrderedFloat;

pub struct PngRenderer {
    font_system: FontSystem,
    cache: SwashCache,
    /// Mirrors `PngRenderConfig::balanced_wrap` for the current render pass;
    /// `create_buffer` (also called from the font-size fit loop) reads it.
    balanced_wrap: bool,
    /// (x, y, w, h) of each text patch actually pasted during the last
    /// `render()` — lets callers draw the true rendered area in a UI.
    pub rendered_rects: Vec<(u16, u16, u16, u16)>,
}

#[derive(Clone)]
pub struct PngRenderConfig {
    pub min_fontsize: f32,
    pub max_fontsize: f32,
    pub detect_offset: f32,
    pub fg_color: Option<(u8, u8, u8)>,
    pub bg_color: Option<(u8, u8, u8)>,
    pub align: MyAlign,
    pub letter_spacing: Option<f32>,
    pub font_size: f32,
    pub line_height: f32,
    pub family: Option<String>,
    /// Editor override: stroke (outline) around glyphs. Width in px;
    /// None = auto (~font_size/9, min 2). Only drawn when outline_color is set.
    pub outline_color: Option<(u8, u8, u8)>,
    pub outline_width: Option<f32>,
    /// Editor override: use `font_size` verbatim, skip the box auto-fit.
    pub fixed_fontsize: bool,
    /// Manual (editor-driven) re-render: the caller has hand-placed blocks.
    /// Skip every "leave this alone" heuristic (enclosed-region requirement,
    /// notice-board skip, small-font skip, band-splitting) and draw each
    /// block at its own box — explicit user intent overrides the detector.
    pub manual: bool,
    /// Balanced pre-wrap: rebalance the greedy line breaks so lines have
    /// similar widths (min-raggedness DP over measured word widths, same line
    /// count as greedy). Idea borrowed from Koharu (Apache-2.0).
    pub balanced_wrap: bool,
}
#[derive(Clone)]
pub enum MyAlign {
    Left,
    Center,
    Right,
}

impl PngRenderer {
    pub fn render(&mut self, exp: Export, config: PngRenderConfig) -> RawImage {
        self.rendered_rects.clear();
        self.balanced_wrap = config.balanced_wrap;
        let mut img = exp.get_image();
        // The inpainted pixels arrive as an RGBA overlay (alpha > 128 wins);
        // get_image() alone is still the untouched scan.
        let overlay = exp.get_overlay();
        img.apply_filter(&overlay, |a, b| unsafe {
            if *b.get_unchecked(3) > 128 {
                std::ptr::copy_nonoverlapping(b.as_ptr(), a.as_mut_ptr(), 3);
            }
        });
        if img.channels == 3 {
            // apply_patch only alpha-blends when the base is RGBA
            let (w, h) = (img.width as usize, img.height as usize);
            img = img.add_a(vec![255; w * h]);
        }
        // Enclosed-region detection (mirrors why the Python renderer looks
        // neat): after inpainting, every bubble interior is clean white
        // bounded by the dark outline. Connected components over the light
        // pixels give the REAL bubble interior; text is fit inside it.
        // Blocks that are not inside any enclosed region (signboards, panel
        // background text) are skipped like the Python engine does.
        let (region_labels, region_stats, region_lum) = light_components(&img);
        // secondary source: connected components of the inpaint mask (dilated),
        // for bubbles whose outline has gaps the flood-fill escapes through
        let (mask_labels, mask_stats) = mask_components(&overlay);
        // count blocks per region: enclosed boxes hosting 3+ text blocks are
        // notice boards / signs, which the Python engine leaves untouched —
        // translating them just stacks fragments over the artwork
        let blocks = exp.blocks;
        // pre-pass: assign each block to its enclosed region; regions hosting
        // 4+ blocks are notice boards / signs which the Python engine leaves
        // untouched — translating them just stacks fragments over the artwork
        let mut region_of: Vec<Option<((f64, f64, f64, f64), i32)>> = Vec::with_capacity(blocks.len());
        for block in &blocks {
            match block.obb() {
                Some(obb) => region_of.push(region_box(
                    &region_labels,
                    &region_stats,
                    &region_lum,
                    obb.x,
                    obb.y,
                    obb.w,
                    obb.h,
                )),
                None => region_of.push(None),
            }
        }
        let mut region_members: HashMap<i32, Vec<usize>> = HashMap::new();
        for (i, a) in region_of.iter().enumerate() {
            if let Some((_, label)) = a {
                region_members.entry(*label).or_default().push(i);
            }
        }
        // same pre-pass for the mask-fallback components
        let mut mask_of: Vec<Option<((f64, f64, f64, f64), i32)>> = Vec::with_capacity(blocks.len());
        for block in &blocks {
            match block.obb() {
                Some(obb) => mask_of.push(mask_box(&mask_labels, &mask_stats, obb.x, obb.y, obb.w, obb.h)),
                None => mask_of.push(None),
            }
        }
        let mut mask_members: HashMap<i32, Vec<usize>> = HashMap::new();
        for (i, a) in mask_of.iter().enumerate() {
            if let Some((_, label)) = a {
                mask_members.entry(*label).or_default().push(i);
            }
        }
        // reading-order rank of each block inside its shared box
        let mut region_rank: HashMap<usize, (usize, usize)> = HashMap::new();
        let mut mask_rank: HashMap<usize, (usize, usize)> = HashMap::new();
        let obb_y = |i: usize| blocks[i].obb().map(|o| o.y).unwrap_or(0.0);
        for members in region_members.values() {
            let mut sorted = members.clone();
            sorted.sort_by(|a, b| obb_y(*a).partial_cmp(&obb_y(*b)).unwrap_or(std::cmp::Ordering::Equal));
            for (r, idx) in sorted.iter().enumerate() {
                region_rank.insert(*idx, (r, sorted.len()));
            }
        }
        for members in mask_members.values() {
            let mut sorted = members.clone();
            sorted.sort_by(|a, b| obb_y(*a).partial_cmp(&obb_y(*b)).unwrap_or(std::cmp::Ordering::Equal));
            for (r, idx) in sorted.iter().enumerate() {
                mask_rank.insert(*idx, (r, sorted.len()));
            }
        }
        for (i, block) in blocks.into_iter().enumerate() {
            let Some(last) = block.translations.get("last_trans") else {
                continue;
            };
            let Some(trans) = block.translations.get(last) else {
                continue;
            };
            if trans.trim().is_empty() {
                continue;
            }
            let Some(obb) = block.obb() else {
                continue;
            };

            let region = region_of[i];
            let maskc = mask_of[i];
            let kr = region_rank.get(&i).map(|(_, k)| *k).unwrap_or(1);
            let (mut bx, mut by, mut bw, mut bh) = if config.manual {
                // hand-placed: the block's own box IS the canvas, no heuristics
                // (obb.x/y are the CENTER — downstream math expects top-left)
                (obb.x - obb.w / 2.0, obb.y - obb.h / 2.0, obb.w, obb.h)
            } else {
                let ((mut bx, mut by, mut bw, mut bh), rank) = match (region, maskc) {
                    (Some((r, _label)), mask) => match mask {
                        Some((m, _ml)) if kr >= 4 || (m.2 * m.3) < (r.2 * r.3) => {
                            (m, mask_rank.get(&i).copied())
                        }
                        None if kr >= 4 => {
                            log::debug!(
                                "png: skipping block at ({:.0},{:.0}) — notice board region ({} blocks)",
                                obb.x, obb.y, kr
                            );
                            continue;
                        }
                        _ => (r, region_rank.get(&i).copied()),
                    },
                    (None, Some((m, _ml))) => (m, mask_rank.get(&i).copied()),
                    (None, None) => {
                        log::debug!(
                            "png: skipping block at ({:.0},{:.0}) — not inside an enclosed region (sign/background)",
                            obb.x, obb.y
                        );
                        continue;
                    }
                };
                // a box shared by 2-3 blocks (bubble split by the detector into
                // several lines/blocks): band-split it in reading order so each
                // text gets its own slice instead of colliding at one center
                if let Some((rank, k)) = rank {
                    if (2..=3).contains(&k) {
                        by += rank as f64 * bh / k as f64;
                        bh /= k as f64;
                    }
                }
                (bx, by, bw, bh)
            };
            if !config.manual && block.font_size < 14 {
                log::debug!(
                    "png: skipping block at ({:.0},{:.0}) — small font (sign/annotation), leave as-is",
                    obb.x, obb.y
                );
                continue;
            }
            let inset = (bw.min(bh) * 0.07).clamp(3.0, 12.0);
            let inner_w = (bw - 2.0 * inset).max(8.0);
            let inner_h = (bh - 2.0 * inset).max(8.0);

            let size = (inner_w as usize, inner_h as usize);
            let render_block = RenderTextBlock {
                // per-block style beats the global config;
                // colors included — an explicit per-box color is narrower intent
                // than a global render option
                align: match block.align.as_deref() {
                    Some("left") => Align::Left,
                    Some("right") => Align::Right,
                    Some("center") => Align::Center,
                    _ => match config.align {
                        MyAlign::Left => Align::Left,
                        MyAlign::Center => Align::Center,
                        MyAlign::Right => Align::Right,
                    },
                },
                default_font_size: config.font_size,
                default_line_height: block.line_height.unwrap_or(config.line_height),
                vertical: false,
                size,
                texts: vec![Text {
                    text: trans.clone(),
                    letter_spacing: block.letter_spacing.or(config.letter_spacing),
                    color: block.fg_color.or(config.fg_color),
                    bg_color: block.bg_color.or(config.bg_color),
                    stretch: None,
                    style: if block.italic.unwrap_or(false) { Style::Italic } else { Style::Normal },
                    weight: block.weight.map(Weight),
                    family: block.family.clone().or_else(|| config.family.clone()),
                    font_size: config.font_size,
                    line_height: block.line_height.unwrap_or(config.line_height),
                }],
                outline_color: config.outline_color,
                outline_width: config.outline_width,
            };

            let detected = block.font_size as f32;
            // prefer 1-3 lines at a size close to the original; if the real
            // bubble cannot hold that, let more lines grow (Python reaches
            // 4-6 lines at full size) — still fully inside the bubble
            let fit_lines = |renderer: &mut Self, lines: usize| -> f32 {
                let fs = renderer.max_fontsize(size, render_block.clone(), lines, 1.0);
                // hand-placed boxes: size purely to the user's box — the
                // detector's font_size is stale there; auto mode keeps the
                // original-size preference
                if config.manual {
                    fs
                } else {
                    fs.min(detected + config.detect_offset)
                }
            };
            let mut font_size = if let Some(fs) = block.fixed_size {
                // per-box editor override — beats the global size and the fit
                fs
            } else if config.fixed_fontsize {
                // editor picked a size explicitly: draw it verbatim (clamped
                // later); box fit would ignore the user's intent
                config.font_size
            } else {
                let mut fs = fit_lines(self, 3);
                if fs + 6.0 < detected {
                    fs = fs.max(fit_lines(self, 6));
                }
                if fs + 6.0 < detected {
                    fs = fs.max(fit_lines(self, 8));
                }
                fs
            };
            let mut render_block = render_block;
            let mut fs_final = font_size.round().clamp(config.min_fontsize, config.max_fontsize);
            if config.manual && fs_final < 15.0 {
                // below ~15px the glyph raster path yields empty bitmaps;
                // never let a hand-placed box shrink text into invisibility
                fs_final = 15.0;
            }
            render_block.set_font_size(fs_final);
            log::debug!(
                "png: block at ({:.0},{:.0}) obb {:.0}x{:.0} -> region {:.0}x{:.0} fs {:.0}",
                obb.x, obb.y, obb.w, obb.h, bw, bh, render_block.texts[0].font_size
            );
            let text_img = self.render_block(render_block);

            // lettering that leans in the scan (SFX, angled captions) should
            // lean the same way after re-typesetting: rotate (+ optional
            // editor skew) the finished patch around its center, then shrink
            // it back into the box when the transform pushes it past the
            // region bounds.
            let skew = block.skew_x.unwrap_or(0.0);
            let text_img = if block.angle.abs() > 0.5 || skew.abs() > 0.5 {
                let t = transform_patch(&text_img, block.angle, skew);
                log::debug!(
                    "png: rotated patch {}x{} -> {}x{} (angle {:.0}, skew {skew:.0})",
                    text_img.width, text_img.height, t.width, t.height, block.angle
                );
                t
            } else {
                text_img
            };
            let text_img = if (text_img.width as f64) > bw.max(1.0) * 1.35
                || (text_img.height as f64) > bh.max(1.0) * 1.35
            {
                shrink_patch(
                    &text_img,
                    (bw.max(1.0) * 1.35) as u32,
                    (bh.max(1.0) * 1.35) as u32,
                )
            } else {
                text_img
            };

            // guard: text patch must fit inside the image; u16 subtraction below
            // would underflow when the patch is wider/taller than the image
            if text_img.width > img.width || text_img.height > img.height {
                log::warn!(
                    "png renderer: skipping oversized text block ({}x{} vs image {}x{})",
                    text_img.width, text_img.height, img.width, img.height
                );
                continue;
            }
            // center inside the real bubble interior
            let cx = bx + bw / 2.0;
            let cy = by + bh / 2.0;
            let x = (cx - text_img.width as f64 / 2.0)
                .max(0.0)
                .min(img.width as f64 - text_img.width as f64) as u16;
            let y = (cy - text_img.height as f64 / 2.0)
                .max(0.0)
                .min(img.height as f64 - text_img.height as f64) as u16;
            img.apply_patch(&text_img, x, y);
            self.rendered_rects
                .push((x, y, text_img.width, text_img.height));
        }
        img
    }
}

/// Zero-copy view of a CV_8U Mat's bytes (same approach as
/// `base_util::opencv_utils::as_slice`, kept local to avoid the dep).
fn mat_bytes(mat: &mut Mat) -> &[u8] {
    let len = mat.total() * mat.channels() as usize;
    if !mat.is_continuous() {
        // clone-on-write: make a contiguous copy we cannot return safely,
        // so bail with an empty view instead
        return &[];
    }
    let ptr = mat.data();
    if ptr.is_null() {
        return &[];
    }
    unsafe { std::slice::from_raw_parts(ptr, len) }
}

/// Rotate (screen-clockwise degrees) + horizontal-shear an RGBA text patch
/// around its center, returning a new RGBA patch big enough to hold the
/// result. Mirrors the detector's angle convention (atan(dy/dx) over y-down
/// screen coords) so re-typeset SFX lean the way the original art does.
fn transform_patch(img: &RawImage, angle_deg: f64, skew_deg: f32) -> RawImage {
    let w = img.width as i32;
    let h = img.height as i32;
    let fallback = || RawImage {
        width: img.width,
        height: img.height,
        data: img.data.clone(),
        channels: img.channels,
    };
    if w <= 0 || h <= 0 || img.channels != 4 {
        return fallback();
    }
    let flat = match Mat::from_slice(&img.data) {
        Ok(m) => m,
        Err(_) => return fallback(),
    };
    let src = match flat.reshape(4, h) {
        Ok(m) => m,
        Err(_) => return fallback(),
    };
    let th = angle_deg.to_radians();
    let sh = (skew_deg as f64).to_radians().tan();
    let (cc, cs) = (th.cos(), th.sin());
    // y-down screen coords: [cc -cs; cs cc] is visually clockwise; shear is
    // applied first (letters slant), rotation second, both about the center
    let (m00, m01) = (cc, cc * sh - cs);
    let (m10, m11) = (cs, cc);
    let cx = w as f64 / 2.0;
    let cy = h as f64 / 2.0;
    let nw = (m00.abs() * w as f64 + m01.abs() * h as f64).ceil().max(1.0) as i32;
    let nh = (m10.abs() * w as f64 + m11.abs() * h as f64).ceil().max(1.0) as i32;
    let c0 = cx - m00 * cx - m01 * cy + (nw - w) as f64 / 2.0;
    let c1 = cy - m10 * cx - m11 * cy + (nh - h) as f64 / 2.0;
    let mvals = [m00, m01, c0, m10, m11, c1];
    let flat_m = match Mat::from_slice(&mvals) {
        Ok(m) => m,
        Err(_) => return fallback(),
    };
    let m = match flat_m.reshape(1, 2) {
        Ok(m) => m,
        Err(_) => return fallback(),
    };
    let mut dst = Mat::default();
    if let Err(e) = imgproc::warp_affine(
        &src,
        &mut dst,
        &m,
        Size::new(nw, nh),
        imgproc::INTER_LINEAR,
        BORDER_CONSTANT,
        Scalar::all(0.0),
        opencv::core::AlgorithmHint::ALGO_HINT_DEFAULT,
    ) {
        log::warn!("png: warp_affine failed ({e}), drawing unrotated");
        return fallback();
    }
    let data = mat_bytes(&mut dst).to_vec();
    if data.len() < (nw * nh * 4) as usize {
        log::warn!("png: rotated patch buffer too small, drawing unrotated");
        return fallback();
    }
    RawImage {
        width: nw as DimType,
        height: nh as DimType,
        data,
        channels: 4,
    }
}

/// Proportional downscale so a rotated patch still lands near its box.
fn shrink_patch(img: &RawImage, max_w: u32, max_h: u32) -> RawImage {
    let w = img.width as i32;
    let h = img.height as i32;
    if w <= 0 || h <= 0 || img.channels != 4 {
        return RawImage {
            width: img.width,
            height: img.height,
            data: img.data.clone(),
            channels: img.channels,
        };
    }
    let scale = ((max_w as f64 / w as f64).min(max_h as f64 / h as f64)).min(1.0);
    if scale >= 0.999 {
        return RawImage {
            width: img.width,
            height: img.height,
            data: img.data.clone(),
            channels: img.channels,
        };
    }
    let nw = (w as f64 * scale).round().max(1.0) as i32;
    let nh = (h as f64 * scale).round().max(1.0) as i32;
    let flat = match Mat::from_slice(&img.data) {
        Ok(m) => m,
        Err(_) => return RawImage { width: img.width, height: img.height, data: img.data.clone(), channels: img.channels },
    };
    let src = match flat.reshape(4, h) {
        Ok(m) => m,
        Err(_) => return RawImage { width: img.width, height: img.height, data: img.data.clone(), channels: img.channels },
    };
    let mut dst = Mat::default();
    if imgproc::resize(&src, &mut dst, Size::new(nw, nh), 0.0, 0.0, imgproc::INTER_AREA).is_err() {
        return RawImage { width: img.width, height: img.height, data: img.data.clone(), channels: img.channels };
    }
    let data = mat_bytes(&mut dst).to_vec();
    if data.len() < (nw * nh * 4) as usize {
        return RawImage { width: img.width, height: img.height, data: img.data.clone(), channels: img.channels };
    }
    RawImage {
        width: nw as DimType,
        height: nh as DimType,
        data,
        channels: 4,
    }
}

/// Connected components of "light" pixels (min channel >= 180) of the page.
/// Bubble interiors (post-inpaint) are the components we want; the threshold
/// keeps antialiased outline pixels as walls so interiors stay sealed.
/// Also returns the per-pixel luminance for outline tests.
fn light_components(img: &RawImage) -> (Mat, Mat, Vec<u8>) {
    let h = img.height as usize;
    let step = if img.channels == 4 { 4 } else { 3 };
    let lum: Vec<u8> = img
        .data
        .chunks_exact(step)
        .map(|p| p[0].min(p[1]).min(p[2]))
        .collect();
    let light: Vec<u8> = lum.iter().map(|v| if *v >= 180 { 255 } else { 0 }).collect();
    let flat = Mat::from_slice(&light).unwrap();
    let bin: Mat = flat.reshape(1, h as i32).unwrap().clone_pointee();
    let mut labels = Mat::default();
    let mut stats = Mat::default();
    let mut centroids = Mat::default();
    let _n = imgproc::connected_components_with_stats(
        &bin,
        &mut labels,
        &mut stats,
        &mut centroids,
        4,
        opencv::core::CV_32S,
    )
    .unwrap_or(0);
    (labels, stats, lum)
}

/// Fraction of the bbox perimeter bordered by real ink (min channel < 110,
/// +/-3px tolerance). True bubbles are ~0.6-1.0 (continuous outline);
/// background fragments bounded by screentone are ~0.0-0.2.
fn perimeter_ink(lum: &[u8], w: usize, h: usize, x: f64, y: f64, bw: f64, bh: f64) -> f64 {
    let n = 120i32;
    let mut ink = 0usize;
    let mut tot = 0usize;
    let is_ink = |px: i32, py: i32| -> bool {
        for dy in -3..=3 {
            for dx in -3..=3 {
                let (qx, qy) = (px + dx, py + dy);
                if qx < 0 || qy < 0 || qx as usize >= w || qy as usize >= h {
                    continue;
                }
                if lum[(qy as usize) * w + (qx as usize)] < 110 {
                    return true;
                }
            }
        }
        false
    };
    for i in 0..n {
        let t = i as f64 / n as f64;
        // walk the bbox perimeter (4 sides)
        let (px, py) = if t < 0.25 {
            (x + t * 4.0 * bw, y)
        } else if t < 0.5 {
            (x + bw, y + (t - 0.25) * 4.0 * bh)
        } else if t < 0.75 {
            (x + bw - (t - 0.5) * 4.0 * bw, y + bh)
        } else {
            (x, y + bh - (t - 0.75) * 4.0 * bh)
        };
        let (px, py) = (px.round() as i32, py.round() as i32);
        if px < 3 || py < 3 || px as usize >= w - 3 || py as usize >= h - 3 {
            continue;
        }
        tot += 1;
        if is_ink(px, py) {
            ink += 1;
        }
    }
    if tot == 0 {
        0.0
    } else {
        ink as f64 / tot as f64
    }
}

/// Rect of the enclosed light region containing (cx, cy) (or the nearest
/// light pixel within 40px). Rejects the page background (huge components)
/// and slivers too small to be a bubble.
fn region_box(labels: &Mat, stats: &Mat, lum: &[u8], cx: f64, cy: f64, ow: f64, oh: f64) -> Option<((f64, f64, f64, f64), i32)> {
    if labels.empty() || stats.empty() {
        return None;
    }
    let sz = labels.size().ok()?;
    let (w, h) = (sz.width as f64, sz.height as f64);
    let mut best: Option<i32> = None;
    'rings: for r in (0..=40).step_by(2) {
        let x0 = (cx - r as f64).max(0.0) as i32;
        let x1 = (cx + r as f64).min(w - 1.0) as i32;
        let y0 = (cy - r as f64).max(0.0) as i32;
        let y1 = (cy + r as f64).min(h - 1.0) as i32;
        // sample the ring border (interior was covered at smaller radii)
        for y in y0..=y1 {
            for x in x0..=x1 {
                if r > 0 && x != x0 && x != x1 && y != y0 && y != y1 {
                    continue;
                }
                let l = *labels.at_2d::<i32>(y, x).ok()?;
                if l > 0 {
                    best = Some(l);
                    break 'rings;
                }
            }
        }
    }
    let label = best?;
    let x = *stats.at_2d::<i32>(label, 0).ok()? as f64;
    let y = *stats.at_2d::<i32>(label, 1).ok()? as f64;
    let bw = *stats.at_2d::<i32>(label, 2).ok()? as f64;
    let bh = *stats.at_2d::<i32>(label, 3).ok()? as f64;
    let area = *stats.at_2d::<i32>(label, 4).ok()? as f64;
    // background / open panel: unbounded flood — not a bubble
    if area > 0.35 * w * h || bw.max(bh) > 0.9 * w.max(h) {
        return None;
    }
    if area < 150.0 || bw < 12.0 || bh < 12.0 {
        return None;
    }
    // must look like a bubble: mostly filled bbox AND surrounded by real ink
    let fill = area / (bw * bh);
    if fill < 0.45 {
        return None;
    }
    let ink = perimeter_ink(lum, sz.width as usize, sz.height as usize, x, y, bw, bh);
    if ink < 0.45 {
        return None;
    }
    // reject regions wildly bigger than the text they host (panel corners,
    // signboards): real bubbles top out around 8-10x the text bbox
    if bw * bh > 10.0 * (ow * oh).max(400.0) {
        return None;
    }
    Some(((x, y, bw, bh), label))
}

/// Connected components of the inpaint mask (alpha > 128), dilated so the
/// text strokes of one bubble merge into one region. Fallback for bubbles
/// whose outline has gaps (flood fill would escape into the background).
fn mask_components(overlay: &RawImage) -> (Mat, Mat) {
    let h = overlay.height as usize;
    let alpha: Vec<u8> = if overlay.channels == 4 {
        overlay.data.chunks_exact(4).map(|p| p[3]).collect()
    } else {
        vec![0; h * 0]
    };
    let flat = Mat::from_slice(&alpha).unwrap();
    let bin: Mat = flat.reshape(1, h as i32).unwrap().clone_pointee();
    let mut grown = bin.clone();
    if let (Ok(k), Ok(bv)) = (
        imgproc::get_structuring_element(imgproc::MORPH_ELLIPSE, Size::new(25, 25), Point::new(-1, -1)),
        morphology_default_border_value(),
    ) {
        let _ = imgproc::dilate(&bin, &mut grown, &k, Point::new(-1, -1), 1, BORDER_CONSTANT, bv);
    }
    let mut labels = Mat::default();
    let mut stats = Mat::default();
    let mut centroids = Mat::default();
    let _n = imgproc::connected_components_with_stats(
        &grown,
        &mut labels,
        &mut stats,
        &mut centroids,
        8,
        opencv::core::CV_32S,
    )
    .unwrap_or(0);
    (labels, stats)
}

/// Rect + component id of the dominant mask component covering the block's OBB box.
fn mask_box(labels: &Mat, stats: &Mat, cx: f64, cy: f64, ow: f64, oh: f64) -> Option<((f64, f64, f64, f64), i32)> {
    if labels.empty() || stats.empty() {
        return None;
    }
    let sz = labels.size().ok()?;
    let (w, h) = (sz.width, sz.height);
    let x1 = (cx - ow / 2.0).max(0.0) as i32;
    let y1 = (cy - oh / 2.0).max(0.0) as i32;
    let x2 = (cx + ow / 2.0).min(w as f64 - 1.0) as i32;
    let y2 = (cy + oh / 2.0).min(h as f64 - 1.0) as i32;
    let mut counts: HashMap<i32, u32> = HashMap::new();
    for y in (y1..=y2).step_by(2) {
        for x in (x1..=x2).step_by(2) {
            let l = *labels.at_2d::<i32>(y, x).ok()?;
            if l > 0 {
                *counts.entry(l).or_default() += 1;
            }
        }
    }
    let best = counts.into_iter().max_by_key(|(_, c)| *c)?.0;
    let x = *stats.at_2d::<i32>(best, 0).ok()? as f64;
    let y = *stats.at_2d::<i32>(best, 1).ok()? as f64;
    let bw = *stats.at_2d::<i32>(best, 2).ok()? as f64;
    let bh = *stats.at_2d::<i32>(best, 3).ok()? as f64;
    if bw < 12.0 || bh < 12.0 {
        return None;
    }
    // merged across a whole notice board: not a single bubble
    if bw * bh > 10.0 * (ow * oh).max(400.0) {
        return None;
    }
    Some(((x, y, bw, bh), best))
}

/// Outline polygon (page pixels) of the bubble region hosting each block,
/// using the same enclosed-light-region detection + inpaint-mask fallback as
/// `render()`. `None` = no enclosed region (panel/sign text). Editor display
/// only — never read back by the render path.
pub fn bubble_polygons(exp: &Export) -> Vec<Option<Vec<[f64; 2]>>> {
    // same base composition as render(): scan + inpaint overlay
    let mut img = exp.get_image();
    let overlay = exp.get_overlay();
    img.apply_filter(&overlay, |a, b| unsafe {
        if *b.get_unchecked(3) > 128 {
            std::ptr::copy_nonoverlapping(b.as_ptr(), a.as_mut_ptr(), 3);
        }
    });
    if img.channels == 3 {
        let (w, h) = (img.width as usize, img.height as usize);
        img = img.add_a(vec![255; w * h]);
    }
    let (region_labels, region_stats, region_lum) = light_components(&img);
    let (mask_labels, mask_stats) = mask_components(&overlay);
    exp.blocks
        .iter()
        .map(|block| {
            let obb = match block.obb() {
                Some(o) => o,
                None => return None,
            };
            if let Some(((x, y, bw, bh), label)) =
                region_box(&region_labels, &region_stats, &region_lum, obb.x, obb.y, obb.w, obb.h)
            {
                return polygon_for_label(&region_labels, label, x, y, bw, bh);
            }
            if let Some(((x, y, bw, bh), label)) =
                mask_box(&mask_labels, &mask_stats, obb.x, obb.y, obb.w, obb.h)
            {
                return polygon_for_label(&mask_labels, label, x, y, bw, bh);
            }
            None
        })
        .collect()
}

/// Outer contour of one component label, cropped to its bbox window,
/// simplified with Douglas-Peucker (the OpenCV 5.1 bindings on this host
/// lack approx_poly_dp). Page-coordinate points.
fn polygon_for_label(labels: &Mat, label: i32, x: f64, y: f64, bw: f64, bh: f64) -> Option<Vec<[f64; 2]>> {
    let sz = labels.size().ok()?;
    let pad = 2i32;
    let x0 = (x.floor() as i32 - pad).max(0);
    let y0 = (y.floor() as i32 - pad).max(0);
    let x1 = (x.ceil() as i32 + bw as i32 + pad).min(sz.width - 1);
    let y1 = (y.ceil() as i32 + bh as i32 + pad).min(sz.height - 1);
    let (ww, wh) = (x1 - x0 + 1, y1 - y0 + 1);
    if ww < 4 || wh < 4 {
        return None;
    }
    let mut bin: Vec<u8> = Vec::with_capacity((ww as usize) * (wh as usize));
    for wy in 0..wh {
        for wx in 0..ww {
            let l = *labels.at_2d::<i32>(y0 + wy, x0 + wx).ok()?;
            bin.push(if l == label { 255 } else { 0 });
        }
    }
    let flat = Mat::from_slice(&bin).ok()?;
    let mask = flat.reshape(1, wh).ok()?.clone_pointee();
    let mut contours = opencv::core::Vector::<opencv::core::Vector<Point>>::new();
    imgproc::find_contours(
        &mask,
        &mut contours,
        imgproc::RETR_EXTERNAL,
        imgproc::CHAIN_APPROX_SIMPLE,
        Point::default(),
    )
    .ok()?;
    let best = contours
        .iter()
        .max_by(|a, b| poly_area(a).partial_cmp(&poly_area(b)).unwrap_or(std::cmp::Ordering::Equal))?;
    if best.len() < 3 {
        return None;
    }
    let pts: Vec<[f64; 2]> = best
        .iter()
        .map(|p| [(x0 + p.x) as f64, (y0 + p.y) as f64])
        .collect();
    let per = poly_perimeter(&pts);
    let eps = (per * 0.004).clamp(1.5, 6.0);
    Some(douglas_peucker(&pts, eps))
}

fn poly_area(c: &opencv::core::Vector<Point>) -> f64 {
    let s = c.as_slice();
    let n = s.len();
    if n < 3 {
        return 0.0;
    }
    let mut a = 0.0f64;
    for i in 0..n {
        let p = s[i];
        let q = s[(i + 1) % n];
        a += p.x as f64 * q.y as f64 - q.x as f64 * p.y as f64;
    }
    (a / 2.0f64).abs()
}

fn poly_perimeter(pts: &[[f64; 2]]) -> f64 {
    let mut s = 0.0;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        s += ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
    }
    s
}

/// Recursive Douglas-Peucker on a closed polygon (first point re-appended
/// internally, dropped from the result).
fn douglas_peucker(pts: &[[f64; 2]], eps: f64) -> Vec<[f64; 2]> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    let n = pts.len();
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack = vec![(0usize, n - 1)];
    while let Some((a, b)) = stack.pop() {
        if b <= a + 1 {
            continue;
        }
        let (ax, ay) = (pts[a][0], pts[a][1]);
        let (bx, by) = (pts[b][0], pts[b][1]);
        let (dx, dy) = (bx - ax, by - ay);
        let len = (dx * dx + dy * dy).sqrt();
        let mut worst = 0.0f64;
        let mut idx = a;
        for i in (a + 1)..b {
            let d = if len == 0.0 {
                ((pts[i][0] - ax).powi(2) + (pts[i][1] - ay).powi(2)).sqrt()
            } else {
                ((pts[i][0] - ax) * dy - (pts[i][1] - ay) * dx).abs() / len
            };
            if d > worst {
                worst = d;
                idx = i;
            }
        }
        if worst > eps {
            keep[idx] = true;
            stack.push((a, idx));
            stack.push((idx, b));
        }
    }
    let mut out = Vec::new();
    for i in 0..n {
        if keep[i] {
            out.push(pts[i]);
        }
    }
    // drop the duplicated closing point if the contour came closed
    if out.len() > 3 && out[0] == out[out.len() - 1] {
        out.pop();
    }
    out
}

impl Default for PngRenderConfig {
    fn default() -> Self {
        Self {
            min_fontsize: 8.0,
            max_fontsize: 128.0,
            detect_offset: 4.0,
            fg_color: None,
            bg_color: None,
            align: MyAlign::Center,
            letter_spacing: None,
            font_size: 24.0,
            line_height: 1.2,
            family: None,
            outline_color: None,
            outline_width: None,
            fixed_fontsize: false,
            manual: false,
            balanced_wrap: true,
        }
    }
}

impl PngRenderer {
    /// Load extra TTF/OTF fonts (editor font choices: Anime Ace, Comic Shanns…)
    /// into the font system so `family: Some(name)` can match them.
    pub fn with_fonts(fonts_dir: Option<&std::path::Path>) -> Self {
        let mut font_system = FontSystem::new();
        if let Some(dir) = fonts_dir {
            let mut n = 0u32;
            if let Ok(rd) = std::fs::read_dir(dir) {
                for e in rd.flatten() {
                    let p = e.path();
                    let ext = p
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_lowercase();
                    if matches!(ext.as_str(), "ttf" | "otf") {
                        if let Ok(bytes) = std::fs::read(&p) {
                            font_system.db_mut().load_font_data(bytes);
                            n += 1;
                        }
                    }
                }
            }
            log::info!("png: registered {n} engine fonts from {dir:?}");
            let mut fams: Vec<String> = font_system
                .db()
                .faces()
                .flat_map(|f| f.families.iter().map(|(a, _)| a.clone()))
                .collect();
            fams.sort();
            fams.dedup();
            log::info!("png: families on offer: {fams:?}");
        }
        Self {
            font_system,
            cache: SwashCache::new(),
            balanced_wrap: true,
            rendered_rects: Vec::new(),
        }
    }
}

impl Default for PngRenderer {
    fn default() -> Self {
        Self::with_fonts(None)
    }
}

/// CJK ideographs/kana/hangul/fullwidth forms: breakable per character
/// (matches where cosmic-text's line breaker puts opportunities too).
fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x1100..=0x11FF
            | 0x2E80..=0x30FF
            | 0x3130..=0x318F
            | 0x31C0..=0x33FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xAC00..=0xD7AF
            | 0xF900..=0xFAFF
            | 0xFE30..=0xFE4F
            | 0xFF00..=0xFF60
            | 0xFFE0..=0xFFE6
            | 0x20000..=0x2FA1F)
}

fn to_metrics(input: &RenderTextBlock) -> Metrics {
    Metrics::new(
        input.default_font_size,
        input.default_font_size * input.default_line_height,
    )
}

#[derive(Default)]
pub struct ColorMap {
    index: usize,
    map: HashMap<(u8, u8, u8), usize>,
    map2: HashMap<usize, (u8, u8, u8)>,
}

impl ColorMap {
    pub fn get_id(&mut self, color: (u8, u8, u8)) -> anyhow::Result<usize> {
        if let Some(i) = self.map.get(&color) {
            return Ok(*i);
        }
        self.index += 1;
        if self.index >= 255 {
            bail!("To many colors in text block")
        }
        self.map.insert(color, self.index);
        self.map2.insert(self.index, color);

        Ok(self.index)
    }

    pub fn to_image(&self, input: Mask) -> RawImage {
        let w = input.width;
        let h = input.height;
        let mut data = Vec::with_capacity(input.data.len());
        for id in input.data {
            let get = self.map2.get(&(id as usize));
            data.push(match get {
                Some(s) => [s.0, s.1, s.2, 255],
                None => [0, 0, 0, 0],
            });
        }
        let len = data.len() * 4;
        let cap = data.capacity() * 4;
        let ptr = data.as_ptr() as *mut u8;

        std::mem::forget(data);

        let flat: Vec<u8> = unsafe { Vec::from_raw_parts(ptr, len, cap) };
        RawImage {
            data: flat,
            width: w,
            height: h,
            channels: 4,
        }
    }
}

fn backdrop_kernel(font_size: i32) -> opencv::Result<opencv::core::Mat> {
    let k = (font_size as f32 / 12.0).ceil() as i32;
    let size = 2 * k + 1;

    imgproc::get_structuring_element(
        imgproc::MORPH_ELLIPSE,
        Size::new(size, size),
        Point::new(-1, -1),
    )
}

fn wh(layouts: &Vec<LayoutRun<'_>>) -> (usize, usize) {
    let (h, w): (Vec<_>, Vec<_>) = layouts
        .iter()
        .map(|v| (v.line_top + v.line_height, v.line_w))
        .unzip();
    let h = h
        .iter()
        .map(|v| OrderedFloat(*v))
        .max()
        .unwrap_or_default()
        .ceil() as usize;
    let w = w
        .iter()
        .map(|v| OrderedFloat(*v))
        .max()
        .unwrap_or_default()
        .ceil() as usize;
    (w, h)
}
impl PngRenderer {
    /// cosmic-text gates font matches on `font_weight_diff == 0` before the
    /// family name is ever consulted, so lettering fonts that declare a
    /// non-400 weight in their OS/2 table (Anime Ace ships as Light/300)
    /// silently fall back to the default sans. Echo the registered face's
    /// own weight into attrs — the one nearest the caller's request — so the
    /// requested family actually matches; single-face display fonts cannot
    /// synthesize bold, and a real comic font at its native weight beats a
    /// synthetic-bold sans fallback.
    fn family_weight(&self, family: &str, want: Option<Weight>) -> Option<Weight> {
        let want = want.map(|w| w.0 as i32).unwrap_or(400);
        self.font_system
            .db()
            .faces()
            .filter(|f| f.families.iter().any(|(n, _)| n == family))
            .map(|f| ((f.weight.0 as i32 - want).abs(), Weight(f.weight.0)))
            .min_by_key(|(d, _)| *d)
            .map(|(_, w)| w)
    }

    fn create_buffer(&mut self, text: &RenderTextBlock, color_map: &mut ColorMap) -> Buffer {
        let metrics = to_metrics(&text);
        // Resolve face weights before borrowing font_system for the buffer
        let fam_weights: Vec<Option<Weight>> = text
            .texts
            .iter()
            .map(|v| match &v.family {
                Some(f) => self.family_weight(f, v.weight),
                None => None,
            })
            .collect();
        let attrs = Attrs::new();
        let span_attrs: Vec<Attrs> = text
            .texts
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let mut a = v.to_attr(color_map);
                if let Some(Some(w)) = fam_weights.get(i) {
                    a = a.weight(*w);
                }
                a
            })
            .collect();
        // balanced pre-wrap (idea credited in balance.rs,
        // Apache-2.0): insert explicit newlines so lines share width. The DP
        // keeps the greedy line COUNT, so font-size fitting stays consistent.
        let final_texts: Vec<String> =
            if self.balanced_wrap && !text.vertical && text.size.0 > 0 {
                self.balance_spans(&text.texts, &span_attrs, metrics, text.size.0 as f32)
            } else {
                text.texts.iter().map(|v| v.text.clone()).collect()
            };
        let mut buffer_ = Buffer::new(&mut self.font_system, metrics);
        let mut buffer = buffer_.borrow_with(&mut self.font_system);
        if text.vertical {
            // cosmic-text has no true vertical layout; wrapping at the (narrow)
            // box width produces a readable glyph column instead of one
            // 4000px-tall run that used to be skipped as oversized
            buffer.set_size(Some(text.size.0 as f32), None);
            buffer.set_wrap(Wrap::WordOrGlyph);
        } else {
            // Word-only wrapping: never slice a word mid-character inside a
            // narrow box (the old WordOrGlyph behavior produced unreadable
            // "Me-man-g sean-eh" columns on vertical-ish regions)
            buffer.set_size(Some(text.size.0 as f32), None);
            buffer.set_wrap(Wrap::Word);
        }
        let spans = final_texts
            .iter()
            .zip(span_attrs.iter())
            .map(|(s, a)| (s.as_str(), a.clone()))
            .collect::<Vec<_>>();
        buffer.set_rich_text(
            spans.iter().map(|(text, attrs)| (*text, attrs.clone())),
            &attrs,
            Shaping::Advanced,
            Some(text.align),
        );
        buffer.shape_until_scroll(true);
        buffer_
    }

    /// Re-wrap styled spans with balanced line breaks: tokenize every span
    /// into Word/Space/HardBreak tokens (CJK chars are single breakable
    /// words), measure each token with its own attrs, run the min-raggedness
    /// DP, then emit span strings with explicit '\n' at the chosen breaks.
    fn balance_spans(
        &mut self,
        texts: &[Text],
        span_attrs: &[Attrs],
        metrics: Metrics,
        wrap_w: f32,
    ) -> Vec<String> {
        let mut toks: Vec<Tok> = Vec::new();
        for (si, t) in texts.iter().enumerate() {
            let s = t.text.as_str();
            let mut i = 0usize;
            while i < s.len() {
                let c = s[i..].chars().next().unwrap();
                if c == '\n' {
                    toks.push(Tok {
                        kind: TokKind::HardBreak,
                        span: si,
                        start: i,
                        len: c.len_utf8(),
                        w: 0.0,
                    });
                    i += c.len_utf8();
                } else if c.is_whitespace() {
                    let st = i;
                    while i < s.len() {
                        match s[i..].chars().next() {
                            Some(cc) if cc.is_whitespace() => i += cc.len_utf8(),
                            _ => break,
                        }
                    }
                    toks.push(Tok {
                        kind: TokKind::Space,
                        span: si,
                        start: st,
                        len: i - st,
                        w: 0.0,
                    });
                } else if is_cjk(c) {
                    toks.push(Tok {
                        kind: TokKind::Word,
                        span: si,
                        start: i,
                        len: c.len_utf8(),
                        w: 0.0,
                    });
                    i += c.len_utf8();
                } else {
                    let st = i;
                    while i < s.len() {
                        match s[i..].chars().next() {
                            Some(cc) if !cc.is_whitespace() && cc != '\n' && !is_cjk(cc) => {
                                i += cc.len_utf8()
                            }
                            _ => break,
                        }
                    }
                    toks.push(Tok {
                        kind: TokKind::Word,
                        span: si,
                        start: st,
                        len: i - st,
                        w: 0.0,
                    });
                }
            }
        }
        if toks.len() < 3 || toks.len() > 600 {
            return texts.iter().map(|t| t.text.clone()).collect();
        }
        for tk in toks.iter_mut() {
            if tk.kind == TokKind::HardBreak {
                continue;
            }
            let frag = &texts[tk.span].text[tk.start..tk.start + tk.len];
            tk.w = self.measure_width(metrics, frag, &span_attrs[tk.span]);
        }
        let breaks = balance::min_raggedness_breaks(&toks, wrap_w);
        if !breaks.iter().any(|b| *b) {
            return texts.iter().map(|t| t.text.clone()).collect();
        }
        let mut out: Vec<String> = texts.iter().map(|_| String::new()).collect();
        for (ti, tk) in toks.iter().enumerate() {
            let frag = &texts[tk.span].text[tk.start..tk.start + tk.len];
            match tk.kind {
                TokKind::HardBreak => out[tk.span].push_str(frag),
                TokKind::Space => {
                    if breaks[ti] {
                        // break lands here: drop the space, end the line
                        out[tk.span].push('\n');
                    } else {
                        out[tk.span].push_str(frag);
                    }
                }
                TokKind::Word => {
                    if breaks[ti] {
                        out[tk.span].push('\n');
                    }
                    out[tk.span].push_str(frag);
                }
            }
        }
        out
    }

    /// Advance width of `s` shaped on its own with the given metrics/attrs.
    fn measure_width(&mut self, metrics: Metrics, s: &str, attrs: &Attrs) -> f32 {
        let mut b = Buffer::new(&mut self.font_system, metrics);
        {
            let mut bm = b.borrow_with(&mut self.font_system);
            bm.set_size(None, None);
            bm.set_wrap(Wrap::None);
            bm.set_text(s, attrs, Shaping::Advanced);
            bm.shape_until_scroll(true);
        }
        b.layout_runs().map(|r| r.line_w).fold(0.0f32, f32::max)
    }

    pub fn render_block(&mut self, text: RenderTextBlock) -> RawImage {
        let font_size =
            text.texts.iter().map(|v| v.font_size).sum::<f32>() / text.texts.len() as f32;
        let mut color_map = ColorMap::default();
        let buffer = self.create_buffer(&text, &mut color_map);
        let layouts = buffer.layout_runs().collect::<Vec<_>>();
        let (w, h) = wh(&layouts);

        // Outline (stroke): redraw every glyph offset inside a filled disc of
        // radius outline_px, in outline_color, before the fill pass. The
        // canvas is padded by the stroke radius so it is never clipped; the
        // padding is symmetric, so centered placement math is unchanged.
        let outline_color = text.outline_color;
        let outline_px = if outline_color.is_some() {
            text.outline_width
                .unwrap_or_else(|| (font_size / 9.0).max(2.0))
                .round()
                .max(1.0) as i32
        } else {
            0
        };
        let outline_offsets: Vec<(i32, i32)> = if outline_px > 0 {
            (-(outline_px)..=outline_px)
                .flat_map(|dy| (-(outline_px)..=outline_px).map(move |dx| (dx, dy)))
                .filter(|(dx, dy)| {
                    dx * dx + dy * dy <= outline_px * outline_px && (*dx != 0 || *dy != 0)
                })
                .collect()
        } else {
            Vec::new()
        };
        let pad = outline_px as usize;
        // center-aligned lines wider than the wrap width get negative glyph x
        // (line_x = (wrap_w - line_w)/2 < 0); measure the true extent so the
        // canvas contains them instead of clipping the left edge off.
        let x_min = layouts
            .iter()
            .flat_map(|run| run.glyphs.iter())
            .map(|g| g.physical((0., 0.), 1.0).x)
            .min()
            .unwrap_or(0)
            .min(0);
        let x_ext = (-x_min) as usize;
        let cw = w + 2 * pad + x_ext;
        let ch = h + 2 * pad;

        let mut rgb = vec![[0_u8; 4]; ch * cw];
        let mut bg = vec![0_u8; ch * cw];
        for run in layouts {
            for glyph in run.glyphs.iter() {
                let physical_glyph = glyph.physical((0., 0.), 1.0);
                let glyph_color = glyph.color_opt.unwrap_or(Color::rgb(0, 0, 0));
                let meta = glyph.metadata as u8;
                let mut paint = |cx: i32, cy: i32, color: Color| {
                    let x = physical_glyph.x + cx + pad as i32 + x_ext as i32;
                    let y = run.line_y as i32 + physical_glyph.y + cy + pad as i32;
                    let a = color.a();
                    if a == 0 || x < 0 || y < 0 {
                        return;
                    }
                    let x = x as usize;
                    let y = y as usize;
                    // glyphs can slightly exceed the measured layout box
                    // (descenders, advance widths); clip to the canvas.
                    if x >= cw || y >= ch {
                        return;
                    }
                    rgb[y * cw + x] = [color.r(), color.g(), color.b(), a];
                    if a >= 127 {
                        bg[y * cw + x] = meta;
                    }
                };
                if let Some(oc) = outline_color {
                    let oc = Color::rgb(oc.0, oc.1, oc.2);
                    for (dx, dy) in outline_offsets.iter() {
                        self.cache.with_pixels(
                            &mut self.font_system,
                            physical_glyph.cache_key,
                            oc,
                            |x, y, color| paint(x + dx, y + dy, color),
                        );
                    }
                }
                self.cache.with_pixels(
                    &mut self.font_system,
                    physical_glyph.cache_key,
                    glyph_color,
                    |x, y, color| paint(x, y, color),
                );
            }
        }

        let src = Mat::from_slice(&bg).unwrap();
        let src = src.reshape(1, ch as i32).unwrap();
        let mut dst = Mat::default();
        dilate(
            &src,
            &mut dst,
            &backdrop_kernel(font_size as i32).unwrap(),
            Point::new(-1, -1),
            1,
            BORDER_CONSTANT,
            morphology_default_border_value().unwrap(),
        )
        .unwrap();
        let bg = color_map.to_image(Mask::from(dst));
        let len = rgb.len() * 4;
        let cap = rgb.capacity() * 4;
        let ptr = rgb.as_ptr() as *mut u8;

        std::mem::forget(rgb);

        let flat: Vec<u8> = unsafe { Vec::from_raw_parts(ptr, len, cap) };
        // Upstream round-tripped the backdrop through a Mat prepared for
        // gaussian_blur, but the blur itself was commented out — leaving
        // `dst` as an empty Mat (0x0) that made apply() below panic. Skip
        // the pointless conversion and composite directly.
        let text = RawImage {
            width: cw as DimType,
            height: ch as DimType,
            data: flat,
            channels: 4,
        };
        bg.apply(text)
    }

    pub fn max_fontsize(
        &mut self,
        target_size: (usize, usize),
        mut text: RenderTextBlock,
        max_lines: usize,
        eps: f32,
    ) -> f32 {
        let mut measure = |size: f32| {
            let mut color_map = ColorMap::default();
            text.set_font_size(size);
            let buffer = self.create_buffer(&text, &mut color_map);
            let layouts = buffer.layout_runs().collect::<Vec<_>>();
            let lines = layouts.iter().filter(|r| !r.glyphs.is_empty()).count();
            let (w, h) = wh(&layouts);
            (w, h, lines)
        };
        let mut fits = |size: f32| {
            let (w, h, lines) = measure(size);
            w <= target_size.0 && h <= target_size.1 && lines <= max_lines
        };
        let mut low = 0.0;
        let mut high = 1.0;
        while fits(high) {
            high *= 2.0;
        }

        while high - low > eps {
            let mid = (low + high) / 2.0;
            if fits(mid) {
                low = mid;
            } else {
                high = mid;
            }
        }

        low
    }
}

#[derive(Clone)]
pub struct RenderTextBlock {
    align: Align,
    default_font_size: f32,
    default_line_height: f32,
    vertical: bool,
    size: (usize, usize),
    texts: Vec<Text>,
    outline_color: Option<(u8, u8, u8)>,
    outline_width: Option<f32>,
}

impl RenderTextBlock {
    fn set_font_size(&mut self, font_size: f32) {
        self.default_font_size = font_size;
        self.texts.iter_mut().for_each(|v| v.font_size = font_size);
    }
}

#[derive(Clone)]
pub struct Text {
    text: String,
    letter_spacing: Option<f32>,
    color: Option<(u8, u8, u8)>,
    bg_color: Option<(u8, u8, u8)>,
    stretch: Option<Stretch>,
    style: Style,
    weight: Option<Weight>,
    family: Option<String>,
    font_size: f32,
    line_height: f32,
}

impl Text {
    pub fn to_attr<'a>(&'a self, color_map: &mut ColorMap) -> Attrs<'a> {
        let mut attrs = Attrs::new();
        let color = self.color.unwrap_or_default();
        attrs = attrs
            .color(Color::rgb(color.0, color.1, color.2))
            .style(self.style)
            .metrics(Metrics::new(
                self.font_size,
                self.font_size * self.line_height,
            ))
            .metadata(
                color_map
                    .get_id(self.bg_color.unwrap_or((255, 255, 255)))
                    .unwrap(),
            );
        if let Some(letter_spacing) = self.letter_spacing {
            attrs = attrs.letter_spacing(letter_spacing)
        }
        if let Some(stretch) = self.stretch {
            attrs = attrs.stretch(stretch);
        }
        if let Some(weight) = self.weight {
            attrs = attrs.weight(weight);
        }
        if let Some(family) = &self.family {
            attrs = attrs.family(cosmic_text::Family::Name(family));
        }

        attrs
    }
}

#[cfg(test)]
mod tests {
    use cosmic_text::Style;
    use env_logger::Env;

    use crate::{PngRenderer, RenderTextBlock, Text};

    #[test]
    fn transform_patch_rotates_and_shears() {
        let (w, h) = (8u16, 4u16);
        let mut data = vec![0u8; w as usize * h as usize * 4];
        // solid red 4x2 square in the middle
        for y in 1..3u16 {
            for x in 2..6u16 {
                let i = (y as usize * w as usize + x as usize) * 4;
                data[i] = 255;
                data[i + 3] = 255;
            }
        }
        let img = crate::RawImage { width: w, height: h, data, channels: 4 };
        let out = super::transform_patch(&img, 90.0, 0.0);
        // 90-degree rotation swaps the extents (plus shear padding at 0 deg)
        assert!(
            out.height > out.width,
            "90deg should grow height: got {}x{}",
            out.width,
            out.height
        );
        let s = super::transform_patch(&img, 0.0, 45.0);
        // +45 deg horizontal shear widens by tan(45)*h
        assert!(
            s.width >= w + h,
            "45deg shear should widen: got {}x{}",
            s.width,
            s.height
        );
        // some red must survive the warp
        assert!(
            s.data.chunks(4).any(|px| px[0] > 128 && px[3] > 128),
            "sheared patch lost all red pixels"
        );
    }

    #[test]
    fn render_test() {
        env_logger::Builder::from_env(Env::default().default_filter_or("debug")).init();
        let mut renderer = PngRenderer::default();
        let block = RenderTextBlock {
            align: cosmic_text::Align::Center,
            default_font_size: 1.0,
            default_line_height: 1.2,
            vertical: false,
            size: (1000, 2000),
            texts: vec![Text {
                text: "Hello world, this is a test".to_owned(),
                letter_spacing: None,
                color: Some((255, 0, 0)),
                bg_color: None,
                stretch: None,
                style: Style::Normal,
                weight: None,
                family: Some("Arial".to_owned()),
                font_size: 24.0,
                line_height: 1.2,
            }],
            outline_color: None,
            outline_width: None,
        };
        let img = renderer.render_block(block);
        img.to_image().unwrap().save("text.png").unwrap();
    }
}

#[cfg(test)]
mod manual_tests {
    use super::*;

    #[test]
    fn glyph_count_by_size() {
        let mut renderer = PngRenderer::default();
        for fs in [8.0f32, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 20.0, 30.0] {
            let block = RenderTextBlock {
                align: cosmic_text::Align::Center,
                default_font_size: fs,
                default_line_height: 1.2,
                vertical: false,
                size: (375, 60),
                texts: vec![Text {
                    text: "TEST MANUAL 123".to_owned(),
                    letter_spacing: None,
                    color: None,
                    bg_color: None,
                    stretch: None,
                    style: cosmic_text::Style::Normal,
                    weight: None,
                    family: None,
                    font_size: fs,
                    line_height: 1.2,
                }],
                outline_color: None,
                outline_width: None,
            };
            let mut cm = ColorMap::default();
            let mut buffer = renderer.create_buffer(&block, &mut cm);
            buffer.shape_until_scroll(&mut renderer.font_system, true);
            let runs: Vec<_> = buffer.layout_runs().collect();
            let per: Vec<usize> = runs.iter().map(|r| r.glyphs.len()).collect();
            let img = renderer.render_block(block);
            let opaque = img.data.chunks(4).filter(|p| p[3] > 0).count();
            eprintln!("fs={fs} runs={} glyphs={:?} patch={}x{} opaque={}", runs.len(), per, img.width, img.height, opaque);
        }
    }

    #[test]
    fn outline_renders_without_panic() {
        // regression: padded stroke canvas must match the backdrop image size
        // (the old size mismatch panicked in RawImage::apply)
        let mut renderer = PngRenderer::default();
        let block = RenderTextBlock {
            align: cosmic_text::Align::Center,
            default_font_size: 24.0,
            default_line_height: 1.2,
            vertical: false,
            size: (400, 100),
            texts: vec![Text {
                text: "OUTLINE TEST".to_owned(),
                letter_spacing: None,
                color: Some((204, 0, 0)),
                bg_color: None,
                stretch: None,
                style: cosmic_text::Style::Normal,
                weight: None,
                family: None,
                font_size: 24.0,
                line_height: 1.2,
            }],
            outline_color: Some((0, 0, 0)),
            outline_width: Some(2.0),
        };
        let img = renderer.render_block(block);
        let opaque = img.data.chunks(4).filter(|p| p[3] > 0).count();
        assert!(opaque > 500, "expected visible outline+fill pixels, got {opaque}");
        // black outline pixels must exist around the red fill
        let outline_px = img
            .data
            .chunks(4)
            .filter(|p| p[3] > 0 && p[0] < 40 && p[1] < 40 && p[2] < 40)
            .count();
        assert!(outline_px > 100, "expected dark outline pixels, got {outline_px}");
    }

    #[test]
    fn explicit_family_selects_face() {
        // Anime Ace declares weight 300 in its OS/2 table; cosmic-text drops
        // any face whose weight differs from attrs unless attrs echo it.
        // Regression guard: an explicit family must actually change glyphs.
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../fonts");
        let mut renderer = PngRenderer::with_fonts(Some(&dir));
        let mk = |fam: Option<&str>| RenderTextBlock {
            align: cosmic_text::Align::Center,
            default_font_size: 24.0,
            default_line_height: 1.2,
            vertical: false,
            size: (400, 100),
            texts: vec![Text {
                text: "Halo dunia 123".to_owned(),
                letter_spacing: None,
                color: Some((0, 0, 0)),
                bg_color: None,
                stretch: None,
                style: cosmic_text::Style::Normal,
                weight: None,
                family: fam.map(str::to_string),
                font_size: 24.0,
                line_height: 1.2,
            }],
            outline_color: None,
            outline_width: None,
        };
        let a = renderer.render_block(mk(Some("Anime Ace v05")));
        let b = renderer.render_block(mk(None));
        let op = |i: &RawImage| i.data.chunks(4).filter(|p| p[3] > 0).count();
        assert_ne!(
            op(&a),
            op(&b),
            "family Anime Ace v05 (weight 300) should not fall back to default sans"
        );
    }
}
