mod bubbles;
mod detector;
mod dict;
mod inpainter;
mod mask_refinement;
mod ocr;
mod sfx_style;
mod textline_merge;
mod tiered_fill;
mod translator;
mod upscaler;
mod windowed_inpaint;

use std::{path::PathBuf, ptr, sync::Arc};

use export::Export;
use image::DynamicImage;
use interface_detector::textlines::Quadrilateral;
use interface_image::{CpuImageProcessor, ImageOp, Mask, RawImage};
use log::info;
use ::textline_merge::TextBlock;

use crate::execute::detector::erase_quad_from_mask;
use crate::{
    debug::{bbox::render_bboxes, save_img, save_json, save_mask, textblocks::render_textblocks},
    settings::Settings,
    setup::Models,
};

pub type ImageProcessor = Arc<dyn ImageOp + Sync + Send>;

/// Per-page state that survives between the pre-translate and post-translate
/// passes: the upscaled page, the detector masks, and the merged text blocks
/// awaiting translation. Folder jobs hold one of these per page in RAM so the
/// multi-GB translator model loads once per stage chunk instead of being
/// reloaded once per page (a full-size scan + masks costs tens of MB/page).
pub struct PageState {
    pub img: RawImage,
    pub alpha: Option<Vec<u8>>,
    pub mask: Mask,
    pub gated: Vec<Quadrilateral>,
    pub textblocks: Vec<TextBlock>,
    pub bubble_mask: Option<Mask>,
    pub bubble_instances: Vec<Mask>,
    pub ono_mask: Option<Mask>,
}

impl Models {
    /// Full single-page pipeline: pre → translate → translator unload → post.
    /// Single-page callers (page editor, retry, CLI) use this; folder jobs run
    /// the three passes separately so the translator load is amortized across
    /// the whole chapter (see execute_pre / execute_translate / execute_post).
    pub async fn execute(
        &mut self,
        img: DynamicImage,
        config: &Settings,
        debug_path: Option<PathBuf>,
    ) -> anyhow::Result<Option<Export>> {
        let Some(mut page) = self.execute_pre(img, config, debug_path.clone()).await? else {
            return Ok(None);
        };
        self.execute_translate(&mut page, config).await?;
        // Translation (incl. its proofread pass) is done: hand the VRAM the
        // in-process GGUF occupies back to the GPU so the refined-mask +
        // windowed inpaint stages below run at native scale.
        local_llama::release();
        let exp = self.execute_post(page, config, debug_path).await?;
        Ok(Some(exp))
    }

    /// Everything up to translation: upscale → detect (SFX fallback + review
    /// gate) → OCR → textline merge → pre-dict. Returns `None` for pages with
    /// nothing translatable — the caller passes the original through.
    pub async fn execute_pre(
        &mut self,
        img: DynamicImage,
        config: &Settings,
        debug_path: Option<PathBuf>,
    ) -> anyhow::Result<Option<PageState>> {
        let ip = Arc::new(CpuImageProcessor::default()) as ImageProcessor;
        let (img, alpha) = RawImage::rgba(img);
        let (img, alpha) = self.run_upscaler(img, alpha, config.upscaler, &ip).await?;

        if let Some(debug_path) = &debug_path {
            save_json(config, &debug_path.join("0_config.json"))?;
            save_img(&img, &debug_path.join("0_input.png"))?;
        }

        let det = self.run_detector(&img, &config.detector, &ip).await?;
        let areas = det.textlines;
        let mask = det.mask;
        let bubble_mask = det.bubbles;
        let bubble_instances = det.bubble_instances;
        let balloon_edges =
            ::textline_merge::BalloonEdges::from_instances(&bubble_instances, img.width, img.height);
        let ono_mask = det.onomatopoeia;
        if let Some(debug_path) = &debug_path {
            save_mask(&mask, &debug_path.join("1_mask_raw.png"))?;
            save_json(&areas, &debug_path.join("1_quadrilateral.json"))?;
            render_bboxes(&img, &areas, debug_path)?;
        }
        let (areas, mut mask) = if areas.is_empty() && config.detector.sfx_pass {
            let (fb_areas, fb_mask) = self
                .run_detector_sfx_fallback(&img, &config.detector, &ip)
                .await?;
            if let Some(debug_path) = &debug_path {
                save_json(&fb_areas, &debug_path.join("1b_quadrilateral_sfx.json"))?;
            }
            (fb_areas, fb_mask)
        } else {
            (areas, mask)
        };
        // Koharu-style review gate: areas the detector is unsure about never
        // reach OCR/inpaint — their mask footprint is punched out (original
        // art survives) and they are re-emitted later as editor stub blocks.
        let (areas, mask, gated) = if config.detector.review_below > 0.0 {
            let (keep, low): (Vec<_>, Vec<_>) = areas
                .into_iter()
                .partition(|q| q.score() >= config.detector.review_below as f64);
            for q in &low {
                erase_quad_from_mask(&mut mask, q);
            }
            if !low.is_empty() {
                info!(
                    "Review gate: {} low-confidence area(s) left untouched for manual editing",
                    low.len()
                );
            }
            (keep, mask, low)
        } else {
            (areas, mask, Vec::new())
        };
        if areas.is_empty() && gated.is_empty() {
            return Ok(None);
        }

        let areas = areas.into_iter().map(to_mutex).collect::<Vec<_>>();
        let upscaled_img = img;

        let textlines = if areas.is_empty() {
            Vec::new()
        } else {
            self.run_ocr(&upscaled_img, &areas, &config.ocr, &debug_path, &ip)
                .await?
        };

        if textlines.is_empty() && gated.is_empty() {
            return Ok(None);
        }

        if let Some(debug_path) = &debug_path {
            save_json(&textlines, &debug_path.join("2_quadrilateral.json"))?;
        }

        let mut textblocks = if textlines.is_empty() {
            Vec::new()
        } else {
            self.run_textline_merge(
                &textlines,
                upscaled_img.width,
                upscaled_img.height,
                &config.ocr,
                &config.translator,
                balloon_edges.as_ref(),
            )?
        };
        for q in &gated {
            let pts = q.pts();
            if pts.len() == 4 {
                textblocks.push(TextBlock::review_stub(
                    [pts[0], pts[1], pts[2], pts[3]],
                    q.score() as f64,
                ));
            }
        }
        if textblocks.is_empty() {
            return Ok(None);
        }

        if let Some(debug_path) = &debug_path {
            save_json(&textblocks, &debug_path.join("3_textblock.json"))?;
            render_textblocks(&upscaled_img, &textblocks, debug_path)?;
        }

        let textblocks = self.run_pre_dict(textblocks, &config.translator)?;
        if let Some(debug_path) = &debug_path {
            if config.translator.pre_dict.is_some() {
                save_json(
                    &textlines,
                    &debug_path.join("3_textblock_predict_applied.json"),
                )?;
            }
        }

        Ok(Some(PageState {
            img: upscaled_img,
            alpha,
            mask,
            gated,
            textblocks,
            bubble_mask,
            bubble_instances,
            ono_mask,
        }))
    }

    /// The translate stage on its own, so a folder job can run it for every
    /// page in reading order (cross-page terminology history keeps working)
    /// with the translator model loaded once. The caller decides when to
    /// `local_llama::release()` — the single-page wrapper does it per page,
    /// folder jobs once per stage chunk.
    pub async fn execute_translate(
        &mut self,
        page: &mut PageState,
        config: &Settings,
    ) -> anyhow::Result<()> {
        // The detector session can pin GBs of VRAM (RF-DETR @1920 on the TRT
        // EP holds ~2.7 GB) and ORT never hands the arena back after a
        // stage — the in-process GGUF translator sizes its GPU offload from
        // FREE VRAM, so drop the detector before loading it. Detection is
        // done at this point; the next detect stage reloads the session
        // transparently (TRT engine-cache deserialization ~2 s).
        self.get_detector(config.detector.detector).unload().await;
        let blocks = std::mem::take(&mut page.textblocks);
        page.textblocks = self.run_translators(blocks, &config.translator).await?;
        Ok(())
    }

    /// Everything after translation: post-dict → balloon/onomatopoeia
    /// assignment → SFX font style → mask refinement → inpaint → Export.
    pub async fn execute_post(
        &mut self,
        page: PageState,
        config: &Settings,
        debug_path: Option<PathBuf>,
    ) -> anyhow::Result<Export> {
        let ip = Arc::new(CpuImageProcessor::default()) as ImageProcessor;
        let PageState {
            img: upscaled_img,
            alpha,
            mut mask,
            gated,
            textblocks,
            bubble_mask,
            bubble_instances,
            ono_mask,
        } = page;

        if let Some(debug_path) = &debug_path {
            save_json(
                &textblocks,
                &debug_path.join("4_textblocks_translated.json"),
            )?;
        }

        let mut textblocks = self.run_post_dict(textblocks, &config.translator)?;

        // Koharu-style: when the detector segmented real speech balloons
        // (RF-DETR `bubble` class), outline each block with that segmentation
        // rather than the renderer's enclosed-light-region heuristic, which
        // leaks onto white body/bed art on busy pages.
        bubbles::assign_detected_bubbles(
            &mut textblocks,
            bubble_mask.as_ref(),
            &bubble_instances,
        );

        // Blocks sitting on the layout detector's onomatopoeia segmentation:
        // flag them so the renderer letters their translation in a face
        // matching the original sound-effect style (YuzuMarker style read).
        bubbles::mark_onomatopoeia(&mut textblocks, ono_mask.as_ref());

        // Flagged SFX blocks: read the original lettering style from the scan
        // and letter the translation in the matching bundled face.
        if config.detector.sfx_style {
            let root = std::env::var("ENGINE_ROOT")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|_| std::path::PathBuf::from("."));
            // Same convention as the detector/OCR models (<root>/models);
            // <root>/files/models kept as fallback for older dev trees.
            let model_dir = ["models/font-style", "files/models/font-style"]
                .iter()
                .map(|p| root.join(p))
                .find(|d| d.is_dir())
                .unwrap_or_else(|| root.join("models/font-style"));
            sfx_style::match_sfx_style(&upscaled_img, &mut textblocks, &model_dir);
        }

        // RF-DETR's mask is an instance segmentation that already hugs the
        // glyphs; FitText's re-fit (built for polygon detectors like DBNet)
        // dilates by ~30% of text height, which drags surrounding line art,
        // screentone and bubble borders into the repaint window — the model
        // fills that band soft and the page reads as blurry patches. Use the
        // mask as-is with a fixed 3px grow (Koharu's policy) instead.
        let rfdetr_wide = matches!(config.detector.detector, crate::settings::Detector::RfDetr)
            && config.mask_refinement.method == ::mask_refinement::Method::FitText;
        let mask_ref_cfg = if rfdetr_wide {
            info!("Mask refinement: RfDetr glyph mask detected, switching FitText -> Raw (11px grow inside balloons, 5px outside)");
            crate::settings::MaskRefinementSettings {
                method: ::mask_refinement::Method::Raw,
                // The RfDetr mask head is a fixed 288px grid upsampled to page
                // size: stair-stepped and ~2-4px short of the stroke edges on
                // brush SFX. Grow wider than Koharu's 3px (their masks come
                // from a 1920px input) so windowed LaMa gets the whole glyph.
                kernel_size: 11,
                ..config.mask_refinement.clone()
            }
        } else {
            config.mask_refinement.clone()
        };

        let mut mask_refined = Models::run_mask_refinement(
            &upscaled_img,
            &mask,
            &textblocks,
            &mask_ref_cfg,
            &ip,
        )?;

        // The wide grow cleans glyph halos on white balloons but, left
        // unbounded, it erodes bubble outlines and nearby coat/hair line
        // art. Clip it to the balloon interiors and fall back to a tight
        // grow for everything outside (SFX, text over backgrounds).
        if rfdetr_wide {
            if let Some(bm) = &bubble_mask {
                let tight_cfg = crate::settings::MaskRefinementSettings {
                    method: ::mask_refinement::Method::Raw,
                    kernel_size: 5,
                    ..config.mask_refinement.clone()
                };
                let tight =
                    Models::run_mask_refinement(&upscaled_img, &mask, &textblocks, &tight_cfg, &ip)?;
                if bm.width == mask_refined.width && bm.height == mask_refined.height {
                    for (cell, (t, b)) in mask_refined
                        .data
                        .iter_mut()
                        .zip(tight.data.iter().zip(bm.data.iter()))
                    {
                        if *b <= 127 {
                            *cell = *t;
                        }
                    }
                    info!("Mask refinement: wide grow clipped to balloon interiors");
                }
            }
        }

        // mask refinement reshapes masks around block lines — punch gated
        // quads out of both generations so the inpainter never sees them
        for q in &gated {
            erase_quad_from_mask(&mut mask, q);
            erase_quad_from_mask(&mut mask_refined, q);
        }

        if let Some(debug_path) = &debug_path {
            save_mask(&mask_refined, &debug_path.join("4_mask_refined.png"))?;
        }

        let upscaled_img = Arc::new(upscaled_img);

        let (inpainted, mask) = self
            .run_inpainter(&upscaled_img, mask, mask_refined, &config.inpainter, &ip)
            .await?;

        let inpainted = inpainted.add_a(mask.data);
        if let Some(debug_path) = &debug_path {
            let mut img = upscaled_img.as_ref().clone();
            img.apply_filter(&inpainted, |a, b| unsafe {
                if *b.get_unchecked(3) > 128 {
                    ptr::copy_nonoverlapping(b.as_ptr(), a.as_mut_ptr(), 3);
                }
            });
            save_img(&img, &debug_path.join("5_inpainted.png"))?;
        }

        Ok(Export::new(
            match alpha {
                Some(a) => upscaled_img.as_ref().clone().add_a(a),
                None => upscaled_img.as_ref().clone(),
            }
            .to_image()?,
            inpainted.to_image()?,
            textblocks,
            None,
        ))
    }
}

fn to_mutex<T>(areas: T) -> Arc<parking_lot::Mutex<T>> {
    Arc::new(parking_lot::Mutex::new(areas))
}
