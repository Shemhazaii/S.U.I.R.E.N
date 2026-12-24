//! Reconstruction strategies. The bodies are the shipped cascade's two model
//! paths moved verbatim from `execute/inpainter` (a929c33) — byte-identical
//! operation order is the P1 contract. Compositing (masked paste / whole-window
//! keep) lives here because it is part of how each strategy reconstructs.

use interface_image::{Mask, RawImage};
use interface_inpainter::InpainterOptions;
use opencv::core::{MatExprTraitConst, MatTrait, MatTraitConst};

use crate::execute::windowed_inpaint::Window;
use crate::execute::ImageProcessor;
use crate::settings::{Inpainter, InpainterSettings};
use crate::setup::Models;

use super::evaluator::{self, EvalConfig, FailedRegion};
use super::texture;

/// What the P3 local-refinement pass did (see RouteReport.evaluation).
#[derive(Default)]
pub(crate) struct RefineOutcome {
    pub escalated: usize,
    pub resolved: usize,
    pub telea_filled: usize,
    pub attempts: Vec<serde_json::Value>,
}

/// P3 local refinement for regions the evaluator condemned. Ladder, cheapest
/// escalation that changes the INPUT first (same input → byte-identical
/// output, re-running the identical window is a documented no-op):
/// 1. re-run the model on that component's window with the hole dilated by 2px
///    (different prefill → genuinely different reconstruction);
/// 2. still failing → Telea-fill just that component (never leaves hard
///    ghost edges; it loses texture, which is why it only follows the model);
/// composites stay strictly under the ORIGINAL component mask — dilation only
/// changes what the model sees, never what gets painted (paste-back invariant,
/// `changed_outside=0` is a graded metric).
pub(crate) async fn refine_residues(
    models: &Models,
    model: Inpainter,
    base: &mut RawImage,
    model_mask: &Mask,
    failed: &[FailedRegion],
    config: &InpainterSettings,
    ip: &ImageProcessor,
    ecfg: &EvalConfig,
    texture_mode: u8,
) -> anyhow::Result<RefineOutcome> {
    let opts = || InpainterOptions {
        inpainting_size: config.inpainting_size,
        color: config.inpaint_color,
        prompt: config.prompt.clone(),
        variant: config.variant.clone(),
        ..Default::default()
    };
    let mut out = RefineOutcome::default();
    for f in failed {
        // Crop window: component bbox + 16px context, clamped to the page and
        // to the model's trained scale where possible.
        let pad = 16i64;
        let mut x0 = (f.x0 - pad).max(0);
        let mut y0 = (f.y0 - pad).max(0);
        let mut x1 = (f.x1 + pad).min(base.width as i64 - 1);
        let mut y1 = (f.y1 + pad).min(base.height as i64 - 1);
        if x1 - x0 + 1 > 512 || y1 - y0 + 1 > 512 {
            x0 = f.x0.max(0);
            y0 = f.y0.max(0);
            x1 = f.x1.min(base.width as i64 - 1);
            y1 = f.y1.min(base.height as i64 - 1);
        }
        let cw = (x1 - x0 + 1) as usize;
        let ch = (y1 - y0 + 1) as usize;
        let (crop, cmask, dilated) =
            util::spawn_blocking!(|| crop_region_masks(base, model_mask, x0, y0, cw, ch))?;
        let t0 = std::time::Instant::now();
        let mut painted = 0usize;
        let mut size_ok = true;
        let mut pass;
        let mut action;
        let mut post = serde_json::Value::Null;
        if texture_mode != 0 {
            // P4 spike: texture reconstructor REPLACES the model rung for
            // condemned regions (single-variable A/B vs the lama_dilated run).
            action = match texture_mode {
                1 => "tex_shiftmap",
                2 => "tex_fsr_best",
                3 => "tex_fsr_fast",
                _ => "tex_patch",
            };
            let tm = texture_mode;
            let filled = texture::fill_crop(&crop, &cmask, tm);
            match filled {
                Some(f) if f.width as usize == cw && f.height as usize == ch => {
                    painted = composite_under_mask(base, &f, x0, y0, cw, &cmask);
                }
                _ => size_ok = false,
            }
            let (p, st) = util::spawn_blocking!(|| recheck_region(
                base, model_mask, f.x0, f.y0, f.x1, f.y1, ecfg
            ))?;
            pass = size_ok && p;
            post = st;
        } else {
            let res = models
                .get_inpainter(model)
                .inpaint(
                    &crop,
                    Mask {
                        width: cw as u16,
                        height: ch as u16,
                        data: dilated,
                    },
                    opts(),
                    ip,
                )
                .await?;
            size_ok = res.width as usize == cw && res.height as usize == ch;
            if size_ok {
                painted = composite_under_mask(base, &res, x0, y0, cw, &cmask);
            }
            let (p, st) = util::spawn_blocking!(|| recheck_region(
                base, model_mask, f.x0, f.y0, f.x1, f.y1, ecfg
            ))?;
            pass = size_ok && p;
            post = st;
            action = "lama_dilated";
        }
        out.escalated += 1;
        if !pass {
            action = "telea";
            let ok =
                util::spawn_blocking!(|| telea_component(base, model_mask, x0, y0, cw, &cmask))?;
            if ok {
                out.telea_filled += 1;
            }
            let (p2, st2) = util::spawn_blocking!(|| recheck_region(
                base, model_mask, f.x0, f.y0, f.x1, f.y1, ecfg
            ))?;
            pass = p2;
            post = st2;
        }
        if pass {
            out.resolved += 1;
        }
        out.attempts.push(serde_json::json!({
            "region": [f.x0, f.y0, f.x1, f.y1],
            "area": f.area,
            "edge_ratio": (f.edge_ratio * 10.0).round() / 10.0,
            "dev_ratio": (f.dev_ratio * 10.0).round() / 10.0,
            "edge_mean": (f.edge_mean * 10.0).round() / 10.0,
            "dev_mean": (f.dev_mean * 10.0).round() / 10.0,
            "crop": [x0, y0, x1, y1],
            "size_ok": size_ok,
            "painted": painted,
            "ms": t0.elapsed().as_millis() as u64,
            "action": action,
            "post": post,
            "result": if pass { "resolved" } else { "unresolved" },
        }));
    }
    Ok(out)
}

/// Crop the page window; return (image crop, component mask, component mask
/// dilated 2px for the model's input only). Component pixels = model_mask
/// within the bbox (components never overlap, per plan_windows extraction).
fn crop_region_masks(
    base: &RawImage,
    model_mask: &Mask,
    x0: i64,
    y0: i64,
    cw: usize,
    ch: usize,
) -> (RawImage, Vec<u8>, Vec<u8>) {
    let iw = base.width as usize;
    let mut crop = RawImage {
        data: Vec::with_capacity(cw * ch * 3),
        width: cw as u16,
        height: ch as u16,
        channels: 3,
    };
    let mut cmask = vec![0u8; cw * ch];
    for y in 0..ch {
        let srow = ((y0 + y as i64) as usize * iw + x0 as usize) * 3;
        crop.data.extend_from_slice(&base.data[srow..srow + cw * 3]);
        let mrow = (y0 + y as i64) as usize * iw + x0 as usize;
        for x in 0..cw {
            cmask[y * cw + x] = if model_mask.data[mrow + x] > 127 {
                255
            } else {
                0
            };
        }
    }
    let mut dilated = cmask.clone();
    for _ in 0..2 {
        let src = dilated.clone();
        for y in 0..ch {
            for x in 0..cw {
                if src[y * cw + x] > 127 {
                    continue;
                }
                let hit = (y > 0 && src[(y - 1) * cw + x] > 127)
                    || (y + 1 < ch && src[(y + 1) * cw + x] > 127)
                    || (x > 0 && src[y * cw + x - 1] > 127)
                    || (x + 1 < cw && src[y * cw + x + 1] > 127);
                if hit {
                    dilated[y * cw + x] = 255;
                }
            }
        }
    }
    (crop, cmask, dilated)
}

/// Paint the model's crop pixels only where the ORIGINAL component mask says
/// so (never the dilated halo).
fn composite_under_mask(
    base: &mut RawImage,
    res: &RawImage,
    x0: i64,
    y0: i64,
    cw: usize,
    cmask: &[u8],
) -> usize {
    let iw = base.width as usize;
    let mut painted = 0usize;
    for y in 0..(res.height as usize) {
        for x in 0..cw {
            if cmask[y * cw + x] > 127 {
                let d = ((y0 + y as i64) as usize * iw + x0 as usize + x) * 3;
                let s = (y * cw + x) * 3;
                if base.data[d..d + 3] != res.data[s..s + 3] {
                    painted += 1;
                }
                base.data[d..d + 3].copy_from_slice(&res.data[s..s + 3]);
            }
        }
    }
    painted
}

/// Re-measure the component (bbox-intersect mask pixels) after refinement.
/// Returns (passes_eval, post-reconstruction stats) — the post stats go into
/// the attempt telemetry so A/B runs grade without re-implementing the metric.
fn recheck_region(
    base: &RawImage,
    model_mask: &Mask,
    x0: i64,
    y0: i64,
    x1: i64,
    y1: i64,
    ecfg: &EvalConfig,
) -> (bool, serde_json::Value) {
    let iw = base.width as i64;
    let mut list: Vec<u32> = Vec::new();
    for y in y0..=y1 {
        for x in x0..=x1 {
            let p = (y * iw + x) as usize;
            if model_mask.data[p] > 127 {
                list.push(p as u32);
            }
        }
    }
    if list.is_empty() {
        return (true, serde_json::Value::Null);
    }
    let s = evaluator::measure(base, model_mask, &list, x0, y0, x1, y1, ecfg);
    let edge_r = if s.ring_edge_mean > 0.5 {
        s.edge_mean / s.ring_edge_mean
    } else {
        s.edge_mean / 0.5
    };
    let dev_r = if s.ring_dev_mean > 0.5 {
        s.dev_mean / s.ring_dev_mean
    } else {
        s.dev_mean / 0.5
    };
    let stats = serde_json::json!({
        "edge_mean": (s.edge_mean * 10.0).round() / 10.0,
        "dev_mean": (s.dev_mean * 10.0).round() / 10.0,
        "edge_r": (edge_r * 10.0).round() / 10.0,
        "dev_r": (dev_r * 10.0).round() / 10.0,
    });
    let condemned = edge_r > ecfg.edge_ratio
        && dev_r > ecfg.dev_ratio
        && (s.edge_mean >= ecfg.abs_edge_floor || s.dev_mean >= ecfg.abs_dev_floor);
    (!condemned, stats)
}

/// Telea-fill just this component inside its crop, painted back under the
/// component mask only. Mirrors tiered_fill's Telea idiom (radius 5).
fn telea_component(
    base: &mut RawImage,
    _model_mask: &Mask,
    x0: i64,
    y0: i64,
    cw: usize,
    cmask: &[u8],
) -> bool {
    let iw = base.width as usize;
    let ch = cmask.len() / cw;
    let mut crop = vec![0u8; cw * ch * 3];
    for y in 0..ch {
        let s = ((y0 + y as i64) as usize * iw + x0 as usize) * 3;
        crop[y * cw * 3..(y + 1) * cw * 3].copy_from_slice(&base.data[s..s + cw * 3]);
    }
    let mut src = match opencv::core::Mat::zeros(ch as i32, cw as i32, opencv::core::CV_8UC3)
        .and_then(|e| e.to_mat())
    {
        Ok(m) => m,
        Err(_) => return false,
    };
    let mut msk = match opencv::core::Mat::zeros(ch as i32, cw as i32, opencv::core::CV_8UC1)
        .and_then(|e| e.to_mat())
    {
        Ok(m) => m,
        Err(_) => return false,
    };
    unsafe {
        std::ptr::copy_nonoverlapping(crop.as_ptr(), src.data_mut(), crop.len());
        std::ptr::copy_nonoverlapping(cmask.as_ptr(), msk.data_mut(), cmask.len());
    }
    let mut dst = opencv::core::Mat::default();
    if opencv::photo::inpaint(&src, &msk, &mut dst, 5.0, opencv::photo::INPAINT_TELEA).is_err() {
        return false;
    }
    if dst.rows() != ch as i32 || dst.cols() != cw as i32 || dst.channels() != 3 {
        return false;
    }
    let dd = base_util::opencv_utils::as_slice::<u8>(&mut dst);
    if dd.len() < cw * ch * 3 {
        return false;
    }
    for y in 0..ch {
        for x in 0..cw {
            if cmask[y * cw + x] > 127 {
                let d = ((y0 + y as i64) as usize * iw + x0 as usize + x) * 3;
                let s = (y * cw + x) * 3;
                base.data[d..d + 3].copy_from_slice(&dd[s..s + 3]);
            }
        }
    }
    true
}

/// Reconstruct the remaining (hard) mask pixels in native-scale windows.
///
/// Windows overlap (context pad), and every window's cmask is the same page
/// mask cropped — so an unguarded pass repaints mask pixels a previous window
/// already fixed: the next model call then sees an already-filled hole (LaMa's
/// FFC keeps the hole's flat color it was handed — a near-white fill becomes a
/// near-white final patch on gray). Each mask pixel is painted by the first
/// covering window; later windows see the result as context, never as a hole.
pub(crate) async fn run_windowed(
    models: &Models,
    model: Inpainter,
    base: &mut RawImage,
    model_mask: &Mask,
    windows: &[Window],
    config: &InpainterSettings,
    diffusion: bool,
    ip: &ImageProcessor,
) -> anyhow::Result<()> {
    let iw = base.width as usize;
    let opts = || InpainterOptions {
        inpainting_size: config.inpainting_size,
        color: config.inpaint_color,
        prompt: config.prompt.clone(),
        variant: config.variant.clone(),
        ..Default::default()
    };
    let mut painted = vec![false; iw * (base.height as usize)];
    for (wi, wnd) in windows.iter().enumerate() {
        let cw = (wnd.x1 - wnd.x0) as u16;
        let ch = (wnd.y1 - wnd.y0) as u16;
        // Crop from `base`: the model sees the already-filled easy
        // regions as context, never raw lettering.
        let mut crop = RawImage {
            data: Vec::with_capacity((cw as usize) * (ch as usize) * 3),
            width: cw,
            height: ch,
            channels: 3,
        };
        let mut cmask: Vec<u8> = Vec::with_capacity((cw as usize) * (ch as usize));
        for y in 0..ch as u32 {
            let src_row = ((wnd.y0 + y) as usize * iw + wnd.x0 as usize) * 3;
            crop.data
                .extend_from_slice(&base.data[src_row..src_row + (cw as usize) * 3]);
            let mrow = (wnd.y0 + y) as usize * iw + wnd.x0 as usize;
            cmask.extend_from_slice(&model_mask.data[mrow..mrow + cw as usize]);
        }
        for (i, mp) in cmask.iter_mut().enumerate() {
            if *mp > 127 {
                let gx = wnd.x0 as usize + i % cw as usize;
                let gy = wnd.y0 as usize + i / cw as usize;
                if painted[gy * iw + gx] {
                    *mp = 0;
                }
            }
        }
        let any_hole = cmask.iter().any(|m| *m > 127);
        if !any_hole {
            continue;
        }
        let res = models
            .get_inpainter(model)
            .inpaint(
                &crop,
                Mask {
                    width: cw,
                    height: ch,
                    data: cmask.clone(),
                },
                opts(),
                ip,
            )
            .await?;
        // Forensic dumps (SUIREN_INPAINT_DBG=<dir>): window input,
        // mask, raw model output before compositing — for white-
        // patch root-causing.
        if let Some(dir) = std::env::var_os("SUIREN_INPAINT_DBG") {
            let dir = std::path::PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            let _ =
                interface_image::save_raw_image(&dir.join(format!("w{wi:02}_input.png")), &crop);
            let _ = interface_image::save_mask(
                &dir.join(format!("w{wi:02}_mask.png")),
                interface_image::Mask {
                    width: cw,
                    height: ch,
                    data: cmask.clone(),
                },
            );
            let _ = interface_image::save_raw_image(&dir.join(format!("w{wi:02}_raw.png")), &res);
        }
        if diffusion && res.width == cw && res.height == ch {
            // Generative fill: the edit model redraws the whole
            // window and the window border is a layout object,
            // so keep what it drew — Koharu's redraw semantics.
            for y in 0..ch as u32 {
                let drow = ((wnd.y0 + y) as usize * iw + wnd.x0 as usize) * 3;
                let srow = (y as usize * cw as usize) * 3;
                base.data[drow..drow + (cw as usize) * 3]
                    .copy_from_slice(&res.data[srow..srow + (cw as usize) * 3]);
                let grow = (wnd.y0 + y) as usize * iw + wnd.x0 as usize;
                painted[grow..grow + cw as usize].fill(true);
            }
        } else {
            // Keep only the model's pixels under the mask, as LaMa's
            // result must never reach past the lettering.
            for (i, mp) in cmask.iter().enumerate() {
                if *mp > 127 {
                    let dx = (i as u32 % cw as u32) as usize;
                    let dy_row = (wnd.y0 + (i as u32 / cw as u32)) as usize;
                    let dy = (dy_row * iw + wnd.x0 as usize + dx) * 3;
                    base.data[dy..dy + 3].copy_from_slice(&res.data[i * 3..i * 3 + 3]);
                    painted[dy / 3] = true;
                }
            }
        }
    }
    Ok(())
}

/// One page-sized model pass; the strategy writes only where the mask says so.
/// `inpainting_size` comes from the selector (LaMa shrinks to stay
/// in-distribution; diffusion models self-window and take the configured size).
pub(crate) async fn run_page_pass(
    models: &Models,
    model: Inpainter,
    base: &mut RawImage,
    model_mask: &Mask,
    config: &InpainterSettings,
    inpainting_size: u16,
    ip: &ImageProcessor,
) -> anyhow::Result<()> {
    let page_opts = InpainterOptions {
        inpainting_size,
        color: config.inpaint_color,
        prompt: config.prompt.clone(),
        variant: config.variant.clone(),
        ..Default::default()
    };
    let inpainted = models
        .get_inpainter(model)
        .inpaint(base, model_mask.clone(), page_opts, ip)
        .await?;
    for (i, pixel) in base.data.chunks_mut(3).enumerate() {
        if model_mask.data[i] > 127 {
            pixel.copy_from_slice(&inpainted.data[i * 3..i * 3 + 3]);
        }
    }
    Ok(())
}
