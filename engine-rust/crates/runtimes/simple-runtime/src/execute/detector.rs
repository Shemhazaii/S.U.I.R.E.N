use interface_detector::{
    textlines::{MyPoint, Quadrilateral},
    DefaultOptions, Detection, PreprocessorOptions,
};
use interface_image::{Mask, RawImage};
use log::info;

use crate::{execute::ImageProcessor, settings::DetectorSettings, setup::Models};

impl Models {
    pub async fn run_detector(
        &mut self,
        img: &RawImage,
        config: &DetectorSettings,
        ip: &ImageProcessor,
    ) -> anyhow::Result<Detection> {
        info!("Run Detector: {:?}", config.detector);
        let det = match self
            .get_detector(config.detector)
            .detect(img, config.preprocessor, config.options, ip)
            .await
        {
            Ok(d) => d,
            Err(e) => {
                // RfDetr is the stack default but its ONLY usable asset is
                // the 1920px TRT export (the CPU ONNX export was never
                // published — the "model" slot holds upstream safetensors).
                // If a GPU hiccup takes TRT out, fail the page or keep the
                // pipeline moving on DBNet. Default: keep moving; set
                // SUIREN_DETECTOR_FALLBACK=0 to surface the hard error.
                let keep_going = matches!(config.detector, crate::settings::Detector::RfDetr)
                    && std::env::var("SUIREN_DETECTOR_FALLBACK")
                        .map_or(true, |v| !v.eq_ignore_ascii_case("0"));
                if !keep_going {
                    return Err(e);
                }
                log::warn!(
                    "RfDetr unavailable ({e:#}); falling back to DBNet for this run"
                );
                self.get_detector(crate::settings::Detector::DBNet)
                    .detect(img, config.preprocessor, config.options, ip)
                    .await?
            }
        };
        info!("Detector found {} text areas", det.textlines.len());
        Ok(det)
    }

    /// Zero-area SFX fallback — see `DetectorSettings::sfx_pass`. Hand-drawn
    /// sound effects are high-contrast but score well below the bubble-tuned
    /// default thresholds; rerun the same detector lowered and let the
    /// ink-density filter pay for the reduced bar.
    pub async fn run_detector_sfx_fallback(
        &mut self,
        img: &RawImage,
        config: &DetectorSettings,
        ip: &ImageProcessor,
    ) -> anyhow::Result<(Vec<Quadrilateral>, Mask)> {
        // sketch-style pages have thin strokes: keep the generous default
        // unclip and detect at full-ish res; thresholds sit just under the
        // scores real SFX lettering reaches (~0.5 in testing). The user's
        // onomatopoeia threshold (0 = built-in 0.4) sets the box bar; the
        // text bar trails it by 0.1 as tuned.
        let t = if config.options.onomatopoeia_threshold > 0.0 {
            config.options.onomatopoeia_threshold
        } else {
            0.4
        };
        let opts = DefaultOptions {
            detect_size: 2048,
            unclip_ratio: 2.3,
            text_threshold: (t - 0.1).max(0.05),
            box_threshold: t,
            onomatopoeia: true,
            onomatopoeia_threshold: config.options.onomatopoeia_threshold,
        };
        let pre = PreprocessorOptions {
            auto_rotate: true,
            ..config.preprocessor
        };
        info!("SFX fallback: rerunning detector at lowered thresholds");
        let det = self
            .get_detector(config.detector)
            .detect(img, pre, opts, ip)
            .await?;
        let areas = det.textlines;
        let mut mask = det.mask;
        let total = areas.len();
        // real SFX lettering scores ~0.5; near-zero boxes are line-art noise.
        // Pad surviving quads 25% out from their centroid: DBNet tends to box
        // only the dense core of a vertical SFX string, leaving the trailing
        // chōonpu/dakuten strokes outside the mask.
        let kept: Vec<Quadrilateral> = areas
            .into_iter()
            .filter(|q| q.score() >= 0.3 && dense_ink(img, q))
            .map(|q| {
                let pts = q.pts();
                let cx = pts.iter().map(|p| p.x as f64).sum::<f64>() / pts.len() as f64;
                let cy = pts.iter().map(|p| p.y as f64).sum::<f64>() / pts.len() as f64;
                let fat = pts
                    .iter()
                    .map(|p| MyPoint {
                        x: (cx + (p.x as f64 - cx) * 1.25).round() as i64,
                        y: (cy + (p.y as f64 - cy) * 1.25).round() as i64,
                    })
                    .collect();
                Quadrilateral::new2(fat, q.score())
            })
            .collect();
        // the detector's mask only covers the tight cores; repaint it so the
        // padded quads (and their trailing strokes) actually get inpainted
        for q in &kept {
            fill_quad_in_mask(&mut mask, q);
        }
        info!("SFX fallback: {} candidates, kept {} text areas", total, kept.len());
        Ok((kept, mask))
    }
}

/// Scanline-free 4-point polygon paint: small boxes, cheap point-in-quad test.
fn fill_quad_in_mask(mask: &mut Mask, q: &Quadrilateral) {
    let pts = q.pts();
    let xs = pts.iter().map(|p| p.x);
    let ys = pts.iter().map(|p| p.y);
    let (min_x, max_x) = (xs.clone().min().unwrap(), xs.max().unwrap());
    let (min_y, max_y) = (ys.clone().min().unwrap(), ys.max().unwrap());
    let (min_x, min_y) = (min_x.max(0), min_y.max(0));
    let (max_x, max_y) = (
        max_x.min(mask.width as i64 - 1),
        max_y.min(mask.height as i64 - 1),
    );
    if max_x < min_x || max_y < min_y {
        return;
    }
    let cross = |a: &MyPoint, b: &MyPoint, px: i64, py: i64| {
        (b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.x)
    };
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let mut pos = 0;
            let mut neg = 0;
            for i in 0..4 {
                let c = cross(&pts[i], &pts[(i + 1) % 4], x, y);
                if c > 0 {
                    pos += 1;
                } else if c < 0 {
                    neg += 1;
                }
            }
            // convex quad: inside iff all edge signs agree (either winding)
            if pos == 0 || neg == 0 {
                mask.data[(y * mask.width as i64 + x) as usize] = 255;
            }
        }
    }
}

/// Inverse of `fill_quad_in_mask`: punch a quad (padded 12% around its
/// centroid, matching the detector's mask dilation fringe) out of the mask.
/// Used by the review gate so low-confidence areas never reach the inpainter.
pub(crate) fn erase_quad_from_mask(mask: &mut Mask, q: &Quadrilateral) {
    let src = q.pts();
    if src.len() < 3 {
        return;
    }
    let cx = src.iter().map(|p| p.x as f64).sum::<f64>() / src.len() as f64;
    let cy = src.iter().map(|p| p.y as f64).sum::<f64>() / src.len() as f64;
    let pts: Vec<MyPoint> = src
        .iter()
        .map(|p| MyPoint {
            x: (cx + (p.x as f64 - cx) * 1.12).round() as i64,
            y: (cy + (p.y as f64 - cy) * 1.12).round() as i64,
        })
        .collect();
    let xs = pts.iter().map(|p| p.x);
    let ys = pts.iter().map(|p| p.y);
    let (min_x, max_x) = (xs.clone().min().unwrap(), xs.max().unwrap());
    let (min_y, max_y) = (ys.clone().min().unwrap(), ys.max().unwrap());
    let (min_x, min_y) = (min_x.max(0), min_y.max(0));
    let (max_x, max_y) = (
        max_x.min(mask.width as i64 - 1),
        max_y.min(mask.height as i64 - 1),
    );
    if max_x < min_x || max_y < min_y {
        return;
    }
    let cross = |a: &MyPoint, b: &MyPoint, px: i64, py: i64| {
        (b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.x)
    };
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let mut pos = 0;
            let mut neg = 0;
            for i in 0..pts.len() {
                let c = cross(&pts[i], &pts[(i + 1) % pts.len()], x, y);
                if c > 0 {
                    pos += 1;
                } else if c < 0 {
                    neg += 1;
                }
            }
            if pos == 0 || neg == 0 {
                mask.data[(y * mask.width as i64 + x) as usize] = 0;
            }
        }
    }
}

/// SFX strokes are thick solid ink. Line-art blobs and gradients that slip
/// through a lowered threshold are either sparse-ink or absurdly large.
/// Sample the AABB on a coarse grid and keep text-sized, ink-dense boxes.
fn dense_ink(img: &RawImage, q: &Quadrilateral) -> bool {
    let (x0, y0, x1, y1) = q.xyxy();
    let (x0, y0) = (x0.max(0), y0.max(0));
    let (x1, y1) = (
        x1.min(img.width as i64 - 1),
        y1.min(img.height as i64 - 1),
    );
    let (w, h) = (x1 - x0 + 1, y1 - y0 + 1);
    if w < 24 || h < 24 {
        return false;
    }
    if w * h > (img.width as i64 * img.height as i64) / 4 {
        return false;
    }
    let step = (w.min(h) / 48).max(1);
    let mut ink = 0i64;
    let mut total = 0i64;
    let mut y = y0;
    while y <= y1 {
        let mut x = x0;
        while x <= x1 {
            let p = img.rgba_pixel(x as u16, y as u16);
            let lum = (p[0] as u16 + p[1] as u16 + p[2] as u16) / 3;
            if lum < 128 {
                ink += 1;
            }
            total += 1;
            x += step;
        }
        y += step;
    }
    total > 0 && ink * 100 >= total * 8
}
