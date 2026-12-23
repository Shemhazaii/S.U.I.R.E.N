//! Reconstruction strategies. The bodies are the shipped cascade's two model
//! paths moved verbatim from `execute/inpainter` (a929c33) — byte-identical
//! operation order is the P1 contract. Compositing (masked paste / whole-window
//! keep) lives here because it is part of how each strategy reconstructs.

use interface_image::{Mask, RawImage};
use interface_inpainter::InpainterOptions;

use crate::execute::windowed_inpaint::Window;
use crate::execute::ImageProcessor;
use crate::settings::{Inpainter, InpainterSettings};
use crate::setup::Models;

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
