pub(crate) mod bubbles;
pub(crate) mod colorizer;
mod decensor;
mod detector;
mod dict;
pub(crate) mod faces;
pub(crate) mod garments;
pub(crate) mod inpainter;
mod mask_refinement;
mod ocr;
mod seg_bars;
mod seg_mosaic;
mod seg_white_bars;
pub(crate) mod sfx;
mod sfx_style;
pub(crate) mod route;
pub(crate) mod textline_merge;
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
    pub panel_instances: Vec<Mask>,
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
        let exp = self.execute_post(page, config, debug_path, None, None).await?;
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

        // Decensor first: the redrawn art (not the black bars) is what every
        // later stage sees, so detection/OCR/inpaint never fight bar pixels.
        let img = if config.decensor.enabled {
            let (dec, bars, regions) = self.run_decensor(&img, &config.decensor, &ip).await?;
            if regions > 0 {
                log::info!("decensor: {bars} bar(s) across {regions} region(s) redrawn");
                if let Some(debug_path) = &debug_path {
                    save_img(&dec, &debug_path.join("0b_decensored.png"))?;
                }
            }
            dec
        } else {
            img
        };

        let det = self.run_detector(&img, &config.detector, &ip).await?;
        let areas = det.textlines;
        let block_level = det.block_level_regions;
        let mask = det.mask;
        let bubble_mask = det.bubbles;
        let bubble_instances = det.bubble_instances;
        let panel_instances = det.panel_instances;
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
        // A wide detector region straddling two conjoined balloons must be
        // cut per balloon BEFORE the review gate, so its confident children
        // (which may score under the gate) still drive the split.
        let areas = bubbles::split_conjoined_areas(areas);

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
            let regions = textline_merge::detector_regions(block_level, &areas, &textlines);
            self.run_textline_merge(
                &textlines,
                upscaled_img.width,
                upscaled_img.height,
                &config.ocr,
                &config.translator,
                balloon_edges.as_ref(),
                regions.as_deref(),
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
            panel_instances,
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
        // OCR (Hayai: 5 TRT session pools, ~1.5-2 GB) is done for this page
        // too — without this the translator fit only offloads half its
        // layers and decodes mostly on CPU.
        self.get_ocr(config.ocr.ocr).unload().await;
        if let Some(up) = config.upscaler.upscaler {
            self.get_upscaler(up).unload().await;
        }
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
        route_out: Option<PathBuf>,
        color_reference: Option<&RawImage>,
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
            panel_instances,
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

        // Koharu behavior: SFX the translator left in Japanese script are
        // romanized (never raw kana in the output); flagged by the layout
        // class or the short-kana heuristic.
        sfx::romanize_untranslated_sfx(&mut textblocks, "auto");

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
            info!("Mask refinement: RfDetr — switching FitText -> Raw (detector mask + 3px grow; Koharu GROW=3)");
            crate::settings::MaskRefinementSettings {
                method: ::mask_refinement::Method::Raw,
                // Koharu's fixed lettering grow: just enough for the
                // anti-aliased stroke edge. OCR-box methods (TextBox) drag
                // balloon outlines, frames and screentone into the repaint
                // window on busy SFX pages — the model redraws them soft.
                kernel_size: 3,
                dilation_offset: 0.0,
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

        // RfDetr Raw path: the detector's text segmentation (+3px Koharu
        // grow) is the base mask — balloon outlines/frames/tone are never
        // in it, so they stay razor sharp. Because RfDetr textline recall
        // sometimes misses a whole line, OCR lines are refilled as an ink
        // backstop (dark glyph pixels inside the quads ONLY — never the
        // white balloon interior), then outline/art clearance trims any
        // slack that grabbed strokes. Balloon-edge doodles welded to an
        // SFX textline (hearts, chevrons) go with it — accepted.
        if rfdetr_wide && mask_ref_cfg.method == ::mask_refinement::Method::Raw {
            // Recall backstop: RfDetr textline detection sometimes misses a
            // whole line (a 34-page run left 12/15 balloons with original
            // text). Refill OCR lines — but ONLY dark ink pixels inside the
            // quads, never the white balloon interior, and no wide grow:
            // the TextBox-era smudge came from painting whole boxes + 12px
            // into outlines and tone.
            let (w, h) = (mask_refined.width as usize, mask_refined.height as usize);
            let mut ink = vec![false; w * h];
            for i in 0..w * h {
                let lum = (upscaled_img.data[i * 3] as u32
                    + upscaled_img.data[i * 3 + 1] as u32
                    + upscaled_img.data[i * 3 + 2] as u32)
                    / 3;
                ink[i] = lum < 150;
            }
            let mut added = vec![false; w * h];
            let mut n_added = 0usize;
            for tb in &textblocks {
                // SFX blocks are exactly where the detector is strongest and
                // where an ink backstop would grab hatching/tone around the
                // lettering — keep the tight raw mask there.
                if tb.onomatopoeia {
                    continue;
                }
                for quad in &tb.lines {
                    let xs: Vec<i32> = quad.iter().map(|p| p.x as i32).collect();
                    let ys: Vec<i32> = quad.iter().map(|p| p.y as i32).collect();
                    let x0 = (*xs.iter().min().unwrap_or(&0)).max(0) as usize;
                    let x1 = (*xs.iter().max().unwrap_or(&0)).min(w as i32 - 1) as usize;
                    let y0 = (*ys.iter().min().unwrap_or(&0)).max(0) as usize;
                    let y1 = (*ys.iter().max().unwrap_or(&0)).min(h as i32 - 1) as usize;
                    for py in y0..=y1 {
                        for px in x0..=x1 {
                            let i = py * w + px;
                            if ink[i] && mask_refined.data[i] <= 127 && !added[i] {
                                added[i] = true;
                                mask_refined.data[i] = 255;
                                n_added += 1;
                            }
                        }
                    }
                }
            }
            // Same 3px edge grow the detector mask got.
            let grown = tiered_fill::dilate_n_page(&added, w, h, 3);
            let mut glyph_zone = mask.data.iter().map(|r| *r > 127).collect::<Vec<bool>>();
            for (gz, (a, g)) in
                glyph_zone.iter_mut().zip(added.iter().zip(grown.iter()))
            {
                if *a || *g {
                    *gz = true;
                }
            }
            let fringe = grown.iter().filter(|g| **g).count() - added.iter().filter(|a| **a).count();
            info!(
                "Mask refinement: Raw recall backstop — +{n_added} OCR ink px (+{fringe} grow px) where the detector missed text"
            );
            // Protect the immediate glyph zone (detector text + refilled
            // glyphs +3px) and clear everything else that sits on a balloon
            // outline — box ink that grabbed an outline crossing the line.
            if let Some(edges) = ::textline_merge::BalloonEdges::from_instances(
                &bubble_instances,
                upscaled_img.width,
                upscaled_img.height,
            ) {
                let mut near = glyph_zone.clone();
                for _ in 0..3 {
                    near = tiered_fill::dilate_page(&near, w, h);
                }
                let mut cleared = 0usize;
                for py in 0..h {
                    for px in 0..w {
                        let i = py * w + px;
                        if mask_refined.data[i] <= 127 || near[i] {
                            continue;
                        }
                        let gx = (px as f64 * edges.scale_x).round() as i64;
                        let gy = (py as f64 * edges.scale_y).round() as i64;
                        let mut hit = false;
                        'nbr: for dy in -1..=1 {
                            for dx in -1..=1 {
                                let (x, y) = (gx + dx, gy + dy);
                                if x >= 0
                                    && y >= 0
                                    && (y as usize) < edges.height
                                    && (x as usize) < edges.width
                                    && edges.bits[y as usize * edges.width + x as usize]
                                {
                                    hit = true;
                                    break 'nbr;
                                }
                            }
                        }
                        if hit {
                            mask_refined.data[i] = 0;
                            cleared += 1;
                        }
                    }
                }
                if cleared > 0 {
                    info!("Mask refinement: Raw path — cleared {cleared} px sitting on balloon outlines");
                }
            }
            // Grow rings and box slack that landed on art strokes/tone get
            // cut back; components overlapping the glyph zone survive.
            let authoritative: Vec<bool> = mask
                .data
                .iter()
                .zip(added.iter())
                .map(|(r, a)| *r > 127 || *a)
                .collect();
            let cleared_art = tiered_fill::art_margin_clearance(
                &upscaled_img,
                &mut mask_refined,
                &glyph_zone,
                &authoritative,
            );
            if cleared_art > 0 {
                info!("Mask refinement: Raw path — cut {cleared_art} px off art strokes outside the glyph zone");
            }
        }

        // Never repaint balloon strokes: clear any TextBox mask pixel sitting
        // on a detector balloon outline (±1 grid cell to also catch the
        // antialiased edge around the stroke). The text boxes themselves are
        // inset from the borders; only grown corners graze them.
        if mask_ref_cfg.method == ::mask_refinement::Method::TextBox {
            // Core = union of the raw OCR line boxes (no grow). Stroke
            // clearance only applies to the grown margin: a glyph that
            // actually touches a balloon outline must still be erased —
            // text removal wins over stroke preservation.
            let (core_w, core_h) =
                (mask_refined.width as usize, mask_refined.height as usize);
            let mut core = vec![false; core_w * core_h];
            for tb in &textblocks {
                for quad in &tb.lines {
                    let pts: [[f64; 2]; 4] = [
                        [quad[0].x as f64, quad[0].y as f64],
                        [quad[1].x as f64, quad[1].y as f64],
                        [quad[2].x as f64, quad[2].y as f64],
                        [quad[3].x as f64, quad[3].y as f64],
                    ];
                    let xs: Vec<f64> = pts.iter().map(|p| p[0]).collect();
                    let ys: Vec<f64> = pts.iter().map(|p| p[1]).collect();
                    let x0 = xs.iter().cloned().fold(f64::INFINITY, f64::min).max(0.0) as usize;
                    let y0 = ys.iter().cloned().fold(f64::INFINITY, f64::min).max(0.0) as usize;
                    let x1 = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
                        .min(mask_refined.width as f64 - 1.0) as usize;
                    let y1 = ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
                        .min(mask_refined.height as f64 - 1.0) as usize;
                    for y in y0..=y1 {
                        for x in x0..=x1 {
                            core[y * mask_refined.width as usize + x] = true;
                        }
                    }
                }
            }
            // The raw detector text mask sometimes covers glyphs an OCR line
            // quad clipped (a word running past the quad edge). Union it back
            // within 30px of the line boxes and mark those pixels
            // authoritative: they survive the contrast trim and the stroke
            // clearance — a detector-seen text pixel is never mere margin.
            //
            // Guard: only lettering-sized components are trustworthy. The
            // layout mask FILLS the whole detected region, so around SFX on
            // busy art its ring covers bubble outlines, speed lines, frame
            // edges and screentone patches; authorizing those turned the
            // ring into a repainted smudge band. Keep components <= ~glyph
            // scale (15k px); reject thin elongated strokes (frame/speed/
            // outline lines) and huge merged region fills. Anything a quad
            // really clipped is a small blob near the box edge, and the
            // line-band flood below independently recovers walked glyphs.
            let mut auth = vec![false; core.len()];
            let mut union_only = vec![false; core.len()];
            // Ink map shared by the union guard and the line-band flood:
            // only DARK raw-mask pixels can be lettering — the layout mask
            // also fills white region interior, and authorizing white let
            // LaMa repaint whole balloon interiors.
            let mut ink = vec![false; core_w * core_h];
            for i in 0..core_w * core_h {
                let lum = (upscaled_img.data[i * 3] as u32
                    + upscaled_img.data[i * 3 + 1] as u32
                    + upscaled_img.data[i * 3 + 2] as u32)
                    / 3;
                ink[i] = lum < 150;
            }
            {
                let mut seed = core.clone();
                // 30px: an OCR quad sometimes clips the last glyph of a line
                // (boxes end mid-word); RfDetr's raw mask hugs glyphs only, so
                // its pixels near a line box are that line's text, not art.
                for _ in 0..30 {
                    seed = tiered_fill::dilate_page(&seed, core_w, core_h);
                }
                for (a, (s, (r, k))) in auth
                    .iter_mut()
                    .zip(seed.iter().zip(mask.data.iter().zip(ink.iter())))
                {
                    *a = *s && *r > 127 && *k;
                }
                // 4-connected components over the union ring; drop strokes
                // and region-scale fills before anything is authorized.
                let mut seen = vec![false; auth.len()];
                let mut stack: Vec<usize> = Vec::new();
                for start in 0..auth.len() {
                    if !auth[start] || seen[start] {
                        continue;
                    }
                    seen[start] = true;
                    stack.push(start);
                    let (mut x0, mut y0, mut x1, mut y1, mut size) =
                        (usize::MAX, usize::MAX, 0usize, 0usize, 0usize);
                    let mut members: Vec<usize> = Vec::new();
                    while let Some(p) = stack.pop() {
                        members.push(p);
                        let (px, py) = (p % core_w, p / core_w);
                        x0 = x0.min(px);
                        y0 = y0.min(py);
                        x1 = x1.max(px);
                        y1 = y1.max(py);
                        size += 1;
                        for (dx, dy) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                            let (nx, ny) = (px as isize + dx, py as isize + dy);
                            if nx < 0 || ny < 0 || nx >= core_w as isize || ny >= core_h as isize {
                                continue;
                            }
                            let np = ny as usize * core_w + nx as usize;
                            if auth[np] && !seen[np] {
                                seen[np] = true;
                                stack.push(np);
                            }
                        }
                    }
                    let (bw, bh) = (x1 - x0 + 1, y1 - y0 + 1);
                    let thin_stroke = (bw.min(bh) as u64) <= 12
                        && (bw.max(bh) as u64) >= 40
                        && (bw.max(bh) as u64) >= 3 * (bw.min(bh) as u64);
                    let huge = (bw.max(bh) as u64) > 160 || (bw.min(bh) as u64) > 120;
                    if size > 15_000 || thin_stroke || huge {
                        for &p in &members {
                            auth[p] = false;
                        }
                    } else {
                        for &p in &members {
                            union_only[p] = true;
                        }
                    }
                }
                for (cell, a) in mask_refined.data.iter_mut().zip(auth.iter()) {
                    if *a {
                        *cell = 255;
                    }
                }
            }
            // OCR quads sometimes clip the last glyph of a line. Walk each
            // line's band outward from its box edge: ink reachable with gaps
            // of at most 3px belongs to that line. A column whose dark run
            // exceeds a third of the band height is a balloon border or art
            // stroke, not lettering — stop before masking it.
            {
                let ink_at = |x: usize, y: usize| ink[y * core_w + x];
                for tb in &textblocks {
                    for quad in &tb.lines {
                        let pts: [[f64; 2]; 4] = [
                            [quad[0].x as f64, quad[0].y as f64],
                            [quad[1].x as f64, quad[1].y as f64],
                            [quad[2].x as f64, quad[2].y as f64],
                            [quad[3].x as f64, quad[3].y as f64],
                        ];
                        let xs: Vec<f64> = pts.iter().map(|p| p[0]).collect();
                        let ys: Vec<f64> = pts.iter().map(|p| p[1]).collect();
                        let bx0 = xs.iter().cloned().fold(f64::INFINITY, f64::min).max(0.0) as isize;
                        let bx1 = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
                            .min(core_w as f64 - 1.0) as isize;
                        let by0 = ys.iter().cloned().fold(f64::INFINITY, f64::min).max(0.0) as isize;
                        let by1 = ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
                            .min(core_h as f64 - 1.0) as isize;
                        let band = (by1 - by0 + 1) as usize;
                        for dir in [-1isize, 1isize] {
                            let mut x = if dir < 0 { bx0 - 1 } else { bx1 + 1 };
                            let mut gap = 0usize;
                            let mut walked = 0isize;
                            while x >= 0
                                && (x as usize) < core_w
                                && walked < 60
                            {
                                let mut run = 0usize;
                                let mut hit = 0usize;
                                let mut y = by0;
                                while y <= by1 {
                                    if ink_at(x as usize, y as usize) {
                                        hit += 1;
                                        run += 1;
                                        if run > band / 3 {
                                            break;
                                        }
                                    } else {
                                        run = 0;
                                    }
                                    y += 1;
                                }
                                if run > band / 3 {
                                    break;
                                }
                                if hit > 0 {
                                    gap = 0;
                                    let mut y = by0;
                                    while y <= by1 {
                                        if ink_at(x as usize, y as usize) {
                                            auth[(y as usize) * core_w + x as usize] = true;
                                        }
                                        y += 1;
                                    }
                                } else {
                                    gap += 1;
                                    if gap > 3 {
                                        break;
                                    }
                                }
                                x += dir;
                                walked += 1;
                            }
                        }
                    }
                }
                for (cell, a) in mask_refined.data.iter_mut().zip(auth.iter()) {
                    if *a {
                        *cell = 255;
                    }
                }
            }

            let (trim_comps, released) = tiered_fill::contrast_refine(
                &upscaled_img,
                &mut mask_refined,
                &core,
                &auth,
            );
            info!(
                "Mask refinement: TextBox contrast trim — {trim_comps} component(s), \
                 {released} blank px released around glyphs"
            );

            // Ink halo: mask pixels inside the raw OCR boxes, grown 6px.
            // Stroke clearance must skip it — a glyph that crosses a balloon
            // outline keeps its fringe masked (text removal wins over stroke
            // preservation), otherwise the cleared band leaves a crisp glyph
            // remnant behind. 6px covers the box-edge slack around glyphs
            // the OCR quad clipped.
            let mut _halo = vec![false; core.len()];
            for i in 0..core.len() {
                _halo[i] = (core[i] || (auth[i] && !union_only[i])) && mask_refined.data[i] > 127;
            }
            for _ in 0..6 {
                let mut nxt = _halo.clone();
                for py in 1..mask_refined.height as usize - 1 {
                    for px in 1..mask_refined.width as usize - 1 {
                        let i = py * mask_refined.width as usize + px;
                        if _halo[i] {
                            continue;
                        }
                        let mut nb = false;
                        for dy in -1..=1isize {
                            for dx in -1..=1isize {
                                let ny = py as isize + dy;
                                let nx = px as isize + dx;
                                if _halo[(ny * mask_refined.width as isize + nx) as usize] {
                                    nb = true;
                                    break;
                                }
                            }
                            if nb {
                                break;
                            }
                        }
                        nxt[i] = nb;
                    }
                }
                _halo = nxt;
            }
            if let Some(edges) = ::textline_merge::BalloonEdges::from_instances(
                &bubble_instances,
                upscaled_img.width,
                upscaled_img.height,
            ) {
                // Protect only the immediate glyph zone (core grown 3px): a
                // glyph that truly crosses a balloon outline keeps its
                // fringe. Everywhere else, mask pixels sitting on an outline
                // are grow/halo overshoot — clearing them lets the crisp
                // stroke survive instead of being repainted soft by the model.
                let mut near_core = core.clone();
                for _ in 0..3 {
                    near_core = tiered_fill::dilate_page(&near_core, core_w, core_h);
                }
                let mut cleared = 0usize;
                for py in 0..mask_refined.height as usize {
                    for px in 0..mask_refined.width as usize {
                        let i = py * mask_refined.width as usize + px;
                        if mask_refined.data[i] <= 127 || core[i] || near_core[i] {
                            continue;
                        }
                        let gx = (px as f64 * edges.scale_x).round() as i64;
                        let gy = (py as f64 * edges.scale_y).round() as i64;
                        let mut hit = false;
                        'nbr: for dy in -1..=1 {
                            for dx in -1..=1 {
                                let (x, y) = (gx + dx, gy + dy);
                                if x >= 0
                                    && y >= 0
                                    && (y as usize) < edges.height
                                    && (x as usize) < edges.width
                                    && edges.bits[y as usize * edges.width + x as usize]
                                {
                                    hit = true;
                                    break 'nbr;
                                }
                            }
                        }
                        if hit {
                            mask_refined.data[i] = 0;
                            cleared += 1;
                        }
                    }
                }
                info!("Mask refinement: cleared {cleared} px sitting on balloon outlines");
            }

            // Art stroke & tone clearance: thin long ink strokes (bubble
            // outlines, panel frames, speed lines) and tiny specks
            // (screentone flecks) that the grow/halo margin swept in get
            // cut out of the mask — they live outside the glyph zone, and
            // LaMa repainting them is the soft smudge band around every
            // SFX on busy art.
            {
                let mut near = core.clone();
                for _ in 0..3 {
                    near = tiered_fill::dilate_page(&near, core_w, core_h);
                }
                let cleared_art = tiered_fill::art_margin_clearance(
                    &upscaled_img,
                    &mut mask_refined,
                    &near,
                    &auth,
                );
                if cleared_art > 0 {
                    info!(
                        "Mask refinement: cleared {cleared_art} px on art strokes/tone specks outside the glyph zone"
                    );
                }
            }
        }

        // The wide grow cleans glyph halos on white balloons but, left
        // unbounded, it erodes bubble outlines and nearby coat/hair line
        // art. Clip it to the balloon interiors and fall back to a tight
        // grow for everything outside (SFX, text over backgrounds).
        if rfdetr_wide
            && mask_ref_cfg.method == ::mask_refinement::Method::Raw
            && mask_ref_cfg.kernel_size > 3
        {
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

        let (inpainted, mask, route_report) = self
            .run_inpainter(&upscaled_img, mask, mask_refined, &config.inpainter, &ip, &bubble_instances, &panel_instances)
            .await?;

        if let Some(debug_path) = &debug_path {
            crate::debug::save_json(&route_report, &debug_path.join("6_route.json"))?;
        }
        // P5: batch/editor path has no debug dir — persist the report at the
        // caller-chosen path so the editor overlay (GET /routes/<page>) works
        // for real jobs. Best-effort; diagnostics never fail a page.
        if let Some(p) = &route_out {
            if let Some(dir) = p.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let _ = std::fs::write(p, serde_json::to_vec(&route_report).unwrap_or_default());
        }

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

        // Colorization: paint the cleaned, lettering-free page after the
        // inpainter and before the translated text goes on. The colored page
        // replaces both base and overlay (the overlay keeps the inpaint
        // alpha), so the renderer and the page editor work on the painted
        // page. Pages that already carry color are left alone.
        let (base, inpainted) = if config.colorization.colorizer.is_some() {
            let mut merged = upscaled_img.as_ref().clone();
            merged.apply_filter(&inpainted, |a, b| unsafe {
                if *b.get_unchecked(3) > 128 {
                    ptr::copy_nonoverlapping(b.as_ptr(), a.as_mut_ptr(), 3);
                }
            });
            match self
                .run_colorizer(&merged, &config.colorization, &ip, color_reference)
                .await?
            {
                Some(colored) => {
                    let new_alpha: Vec<u8> =
                        inpainted.data.chunks_exact(4).map(|p| p[3]).collect();
                    (colored.clone(), colored.add_a(new_alpha))
                }
                None => (
                    match alpha {
                        Some(a) => upscaled_img.as_ref().clone().add_a(a),
                        None => upscaled_img.as_ref().clone(),
                    },
                    inpainted,
                ),
            }
        } else {
            (
                match alpha {
                    Some(a) => upscaled_img.as_ref().clone().add_a(a),
                    None => upscaled_img.as_ref().clone(),
                },
                inpainted,
            )
        };

        Ok(Export::new(
            base.to_image()?,
            inpainted.to_image()?,
            textblocks,
            None,
        ))
    }
}

fn to_mutex<T>(areas: T) -> Arc<parking_lot::Mutex<T>> {
    Arc::new(parking_lot::Mutex::new(areas))
}
