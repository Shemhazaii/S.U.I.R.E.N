use interface_image::{Mask, RawImage};
use interface_inpainter::InpainterOptions;
use log::info;
use std::sync::atomic::{AtomicBool, Ordering};
use util::spawn_blocking;

use crate::{
    execute::{tiered_fill::TieredPlan, windowed_inpaint, ImageProcessor},
    settings::{self, InpainterSettings},
    setup::Models,
};

/// Batch Pass C keeps the sd.cpp context warm across the pages of one
/// stage chunk and releases once at chunk end — the same pattern the
/// translator uses for a translate chunk. Without this, every page of a
/// folder job pays the full multi-GB weight reload (~10 s), which showed
/// up as ~5 min of pure reload on a 33-page pass on an 8 GB card.
/// Only the folder-job inpaint loop sets this; editor fills and the
/// single-page wrapper keep releasing per call (the VRAM safety rule).
static CHUNK_HOLD: AtomicBool = AtomicBool::new(false);

pub fn set_chunk_hold(on: bool) {
    CHUNK_HOLD.store(on, Ordering::SeqCst);
}

impl Models {
    pub async fn run_inpainter(
        &self,
        img: &RawImage,
        original_mask: Mask,
        mask: Mask,
        config: &InpainterSettings,
        ip: &ImageProcessor,
    ) -> anyhow::Result<(RawImage, Mask)> {
        info!("Run Inpainter: {:?}", config.inpainter);
        let mask_ = spawn_blocking!(|| match config.mask {
            settings::Mask::Mask => original_mask,
            settings::Mask::RefinedMask => mask.clone(),
            settings::Mask::Both => ip.mask_func(original_mask, mask.clone(), |f, s| {
                if f > 128 && s > 128 {
                    255
                } else {
                    0
                }
            }),
        })?;
        let plan = if config.tiered_cleanup {
            let p = spawn_blocking!(|| crate::execute::tiered_fill::plan_cleanup(img, &mask))?;
            info!(
                "Tiered cleanup: {} region(s) filled without the model, {} left to it",
                p.easy, p.hard_count
            );
            Some(p)
        } else {
            None
        };

        // Split into: base image (original, or original with easy fills applied)
        // and the mask of pixels that still need the model.
        let (mut base, model_mask) = match plan {
            Some(TieredPlan {
                base,
                hard,
                hard_count,
                ..
            }) => {
                if hard_count == 0 {
                    return Ok((base, mask_));
                }
                (base, hard)
            }
            None => (img.clone(), mask),
        };

        let opts = || InpainterOptions {
            inpainting_size: config.inpainting_size,
            color: config.inpaint_color,
            prompt: config.prompt.clone(),
            variant: config.variant.clone(),
            ..Default::default()
        };

        let mut windowed = false;
        // Diffusion sidecars cost minutes per call; always one pass on the
        // mask crop instead of per-window calls.
        if config.windowed_inpaint && !matches!(config.inpainter, settings::Inpainter::QwenEdit) {
            let windows = spawn_blocking!(|| windowed_inpaint::plan_windows(
                &model_mask,
                config.inpainting_size
            ))?;
            // A page-sized pass is first shrunk to inpainting_size, so compare
            // the window area against that shrunk page, not the raw page pixels.
            let scale =
                (config.inpainting_size as f64 / img.width.max(img.height) as f64).min(1.0);
            let page_cost = (img.width as f64 * scale) * (img.height as f64 * scale);
            let sum_area: u64 = windows.iter().map(|w| w.area()).sum();
            // Windows exist for quality, not cost: they keep the model at the
            // page's own scale, while a page pass shrinks the whole artwork
            // (dense SFX pages shrink to ~0.5x and repaint soft). So windows
            // win even at several times the shrunk-page pixel cost; the caps
            // below only bound runaway fan-out (huge windows, tiny speckles).
            if !windows.is_empty()
                && windows.len() <= 40
                && (sum_area as f64) <= page_cost * 12.0
            {
                windowed = true;
                info!(
                    "Windowed inpaint: {} window(s), {} px vs {} px page pass",
                    windows.len(),
                    sum_area,
                    page_cost as u64
                );
                for wnd in &windows {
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
                        let src_row = ((wnd.y0 + y) as usize * img.width as usize + wnd.x0 as usize) * 3;
                        crop.data
                            .extend_from_slice(&base.data[src_row..src_row + (cw as usize) * 3]);
                        let mrow = (wnd.y0 + y) as usize * img.width as usize + wnd.x0 as usize;
                        cmask.extend_from_slice(&model_mask.data[mrow..mrow + cw as usize]);
                    }
                    let res = self
                        .get_inpainter(config.inpainter)
                        .inpaint(
                            &crop,
                            Mask {
                                width: cw,
                                height: ch,
                                data: cmask.clone(),
                            },
                            opts(),
                            &ip,
                        )
                        .await?;
                    // Keep only the model's pixels under the mask, as LaMa's
                    // result must never reach past the lettering.
                    for (i, mp) in cmask.iter().enumerate() {
                        if *mp > 127 {
                            let dx = (i as u32 % cw as u32) as usize;
                            let dy_row = (wnd.y0 + (i as u32 / cw as u32)) as usize;
                            let dy = (dy_row * img.width as usize + wnd.x0 as usize + dx) * 3;
                            base.data[dy..dy + 3].copy_from_slice(&res.data[i * 3..i * 3 + 3]);
                        }
                    }
                }
            }
        }

        if !windowed {
            if config.windowed_inpaint {
                info!("Windowed inpaint: windows not cheaper than a page pass, using page pass");
            }
            // One page-sized pass; take model pixels only where the mask says so.
            let inpainted = self
                .get_inpainter(config.inpainter)
                .inpaint(&base, model_mask.clone(), opts(), &ip)
                .await?;
            for (i, pixel) in base.data.chunks_mut(3).enumerate() {
                if model_mask.data[i] > 127 {
                    pixel.copy_from_slice(&inpainted.data[i * 3..i * 3 + 3]);
                }
            }
        }

        // Hand VRAM back the moment inpaint is done. A resident sd.cpp
        // context (Qwen-Image ~6.5 GB / FLUX ~5 GB) starves every later
        // TRT/ORT session on an 8 GB card — observed as bfc_arena 276 MB
        // allocation failure in the NEXT job after an editor fill. This
        // function serves both the pipeline stage and inpaint_region, so
        // releasing here covers both. Reload costs seconds.
        // Batch Pass C defers this to chunk end (CHUNK_HOLD): the loop
        // calls release_inpainter_chunk() once before the next chunk.
        if !CHUNK_HOLD.load(Ordering::SeqCst) {
            self.get_inpainter(config.inpainter).release_weights().await;
        }

        Ok((base, mask_))
    }

    /// Chunk-end release for the batch loop: hands the sd.cpp context
    /// back once per stage chunk, then re-arms the per-call rule.
    pub async fn release_inpainter_chunk(&self, config: &InpainterSettings) {
        CHUNK_HOLD.store(false, Ordering::SeqCst);
        self.get_inpainter(config.inpainter).release_weights().await;
    }
}
