//! Post-reconstruction residual detection (P3 evaluator).
//!
//! Cheap CV only — no model, no LLM. A reconstruction failed when the pixels
//! the model painted carry markedly more local structure than the background
//! ring around them: ghost lettering left behind by the inpainter shows up as
//! high edge energy *inside* the painted region while the surrounding paper
//! stays quiet. Textured backgrounds are handled the same way the tiered-fill
//! gates handle them — RELATIVE to the ring, never absolute thresholds
//! (an absolute "busy interior" rule false-positives on screentone, which is
//! legitimate background structure the model correctly continued).

use interface_image::{Mask, RawImage};

#[derive(Clone, Debug)]
pub struct EvalConfig {
    /// Components smaller than this are not evaluated (speckle noise, thin
    /// antialiased edges — the model's answer and Telea's agree anyway).
    pub min_area: usize,
    /// Ring width around the component used for the background reference
    /// (same 5 px as tiered_fill's ring).
    pub ring_dilation: i64,
    /// Fail when mean interior edge energy exceeds ring edge energy by this
    /// ratio (ghost strokes are far sharper than the paper around them).
    pub edge_ratio: f64,
    /// Fail when mean interior deviation from the ring's median luminance
    /// exceeds the ring's own deviation by this ratio.
    pub dev_ratio: f64,
    /// Absolute floors (calibrated on the P0 corpus, run6/run8 probes): the
    /// ratios alone condemn low-contrast smudges on dead-flat paper (p33
    /// strip: ratios 9.6/15.4 but edge_mean 11, dev_mean 9 — invisible) and
    /// borderline-textured busy pages. A real residual ghost measures
    /// edge_mean >= 38 or dev_mean >= 120 (manhattan ghost strokes); noise
    /// sits far below. At least ONE floor must also be crossed.
    pub abs_edge_floor: f64,
    pub abs_dev_floor: f64,
    /// Cap ring sampling so huge components stay O(ring-capped) not O(page).
    pub max_ring_samples: usize,
}

impl Default for EvalConfig {
    fn default() -> Self {
        Self {
            min_area: 150,
            ring_dilation: 5,
            edge_ratio: 2.5,
            dev_ratio: 2.6,
            abs_edge_floor: 25.0,
            abs_dev_floor: 80.0,
            max_ring_samples: 20_000,
        }
    }
}

/// One hard component and the measurements that condemn it.
#[derive(Clone, Debug)]
pub struct FailedRegion {
    /// Component bbox (escalation crops exactly this, padded).
    pub x0: i64,
    pub y0: i64,
    pub x1: i64,
    pub y1: i64,
    pub area: usize,
    pub edge_ratio: f64,
    pub dev_ratio: f64,
    pub edge_mean: f64,
    pub dev_mean: f64,
}

/// Raw per-component measurements; kept public so escalation can re-measure
/// after a refinement pass without re-extracting components.
#[derive(Clone, Debug)]
pub struct RegionStats {
    pub area: usize,
    /// Mean Sobel-like edge energy over the component's own (painted) pixels.
    pub edge_mean: f64,
    /// Mean edge energy over the unmasked ring.
    pub ring_edge_mean: f64,
    /// Mean |lum - ring median| over the component pixels.
    pub dev_mean: f64,
    /// Mean absolute luminance deviation of the ring from its own median.
    pub ring_dev_mean: f64,
}

fn lum(img: &RawImage, p: usize) -> f64 {
    // perceptual-ish luma; manga is grayscale anyway
    0.299 * img.data[p * 3] as f64
        + 0.587 * img.data[p * 3 + 1] as f64
        + 0.114 * img.data[p * 3 + 2] as f64
}

/// Extract components of the mask (page-connected, matching plan_windows'
/// component extraction) and measure each against its background ring.
/// Returns (checked_component_count, condemned_components).
pub fn find_residues(
    img: &RawImage,
    model_mask: &Mask,
    cfg: &EvalConfig,
) -> (usize, Vec<FailedRegion>) {
    let w = img.width as i64;
    let h = img.height as i64;
    let n = (w * h) as usize;
    // connected components: box + member list (members reused for stats)
    let mut labels = vec![-1i32; n];
    let mut boxes: Vec<(i64, i64, i64, i64)> = Vec::new();
    let mut members: Vec<Vec<u32>> = Vec::new();
    let mut stack: Vec<u32> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) as usize;
            if model_mask.data[p] <= 127 || labels[p] >= 0 {
                continue;
            }
            let id = boxes.len() as i32;
            let mut box_ = (x, y, x, y);
            let mut list = Vec::new();
            labels[p] = id;
            stack.push(p as u32);
            while let Some(cur) = stack.pop() {
                let cur = cur as i64;
                let (cx, cy) = (cur % w, cur / w);
                box_ = (
                    box_.0.min(cx),
                    box_.1.min(cy),
                    box_.2.max(cx),
                    box_.3.max(cy),
                );
                list.push(cur as u32);
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let (nx, ny) = (cx + dx, cy + dy);
                        if nx < 0 || ny < 0 || nx >= w || ny >= h {
                            continue;
                        }
                        let np = (ny * w + nx) as usize;
                        if model_mask.data[np] > 127 && labels[np] < 0 {
                            labels[np] = id;
                            stack.push(np as u32);
                        }
                    }
                }
            }
            boxes.push(box_);
            members.push(list);
        }
    }

    let mut failed = Vec::new();
    let mut checked = 0usize;
    for ((x0, y0, x1, y1), list) in boxes.into_iter().zip(members) {
        if list.len() < cfg.min_area {
            continue;
        }
        checked += 1;
        let s = measure(img, model_mask, &list, x0, y0, x1, y1, cfg);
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
        if edge_r > cfg.edge_ratio
            && dev_r > cfg.dev_ratio
            && (s.edge_mean >= cfg.abs_edge_floor || s.dev_mean >= cfg.abs_dev_floor)
        {
            failed.push(FailedRegion {
                x0,
                y0,
                x1,
                y1,
                area: s.area,
                edge_ratio: edge_r,
                dev_ratio: dev_r,
                edge_mean: s.edge_mean,
                dev_mean: s.dev_mean,
            });
        }
    }
    (checked, failed)
}

/// Measure one component (its mask pixels) against the unmasked ring around
/// its bbox dilated by `ring_dilation`. `list` = the component's pixel indices.
pub fn measure(
    img: &RawImage,
    model_mask: &Mask,
    list: &[u32],
    x0: i64,
    y0: i64,
    x1: i64,
    y1: i64,
    cfg: &EvalConfig,
) -> RegionStats {
    let w = img.width as i64;
    let h = img.height as i64;
    // interior edge energy: center-difference gradient on painted pixels
    let mut edge_sum = 0.0f64;
    let mut lums: Vec<f64> = Vec::with_capacity(list.len());
    for &p in list {
        let p = p as i64;
        let (x, y) = (p % w, p / w);
        let e = if x > 0 && x < w - 1 && y > 0 && y < h - 1 {
            let gx = lum(img, (p + 1) as usize) - lum(img, (p - 1) as usize);
            let gy = lum(img, (p + w) as usize) - lum(img, (p - w) as usize);
            gx.abs() + gy.abs()
        } else {
            0.0
        };
        edge_sum += e;
        lums.push(lum(img, p as usize));
    }
    // ring: bbox dilated, inside page, not under the mask. For EDGE energy we
    // additionally skip pixels within 3px of the mask: the blob's own rim
    // gradient appears on both sides of the boundary and would dominate the
    // ring mean, hiding whether the INTERIOR carries sharper structure than
    // the actual surrounding paper (residual ink vs. continued background).
    let rx0 = (x0 - cfg.ring_dilation).max(0);
    let ry0 = (y0 - cfg.ring_dilation).max(0);
    let rx1 = (x1 + cfg.ring_dilation).min(w - 1);
    let ry1 = (y1 + cfg.ring_dilation).min(h - 1);
    let near_mask = |px: i64, py: i64| -> bool {
        for dy in -3..=3 {
            for dx in -3..=3 {
                let (nx, ny) = (px + dx, py + dy);
                if nx >= 0 && ny >= 0 && nx < w && ny < h && model_mask.data[(ny * w + nx) as usize] > 127
                {
                    return true;
                }
            }
        }
        false
    };
    let mut ring: Vec<f64> = Vec::new();
    let mut ring_edge_sum = 0.0f64;
    let mut ring_px = 0usize;
    let stride =
        (((rx1 - rx0 + 1) * (ry1 - ry0 + 1)) as usize / cfg.max_ring_samples.max(1)).max(1);
    let mut idx = 0usize;
    for y in ry0..=ry1 {
        for x in rx0..=rx1 {
            idx += 1;
            if idx % stride != 0 {
                continue;
            }
            let p = (y * w + x) as usize;
            if model_mask.data[p] > 127 {
                continue;
            }
            ring.push(lum(img, p));
            if x > 0 && x < w - 1 && y > 0 && y < h - 1 && !near_mask(x, y) {
                let gx = lum(img, p + 1) - lum(img, p - 1);
                let gy = lum(img, p + w as usize) - lum(img, p - w as usize);
                ring_edge_sum += gx.abs() + gy.abs();
            }
            ring_px += 1;
        }
    }
    let ring_med = median(&mut ring);
    let dev_sum: f64 = lums.iter().map(|v| (v - ring_med).abs()).sum();
    let ring_dev: f64 = if ring_px > 0 {
        // ring deviation measured against the same median (full, unsampled,
        // re-derived below is overkill; sampled mean-abs is enough here)
        // re-collect to keep the median list (ring was consumed by median)
        // — cheap enough for 20k samples
        let mut r2: Vec<f64> = Vec::new();
        let mut i2 = 0usize;
        for y in ry0..=ry1 {
            for x in rx0..=rx1 {
                i2 += 1;
                if i2 % stride != 0 {
                    continue;
                }
                let p = (y * w + x) as usize;
                if model_mask.data[p] > 127 {
                    continue;
                }
                r2.push(lum(img, p));
            }
        }
        r2.iter().map(|v| (v - ring_med).abs()).sum::<f64>() / r2.len().max(1) as f64
    } else {
        0.0
    };
    RegionStats {
        area: list.len(),
        edge_mean: edge_sum / list.len().max(1) as f64,
        ring_edge_mean: ring_edge_sum / ring_px.max(1) as f64,
        dev_mean: dev_sum / list.len().max(1) as f64,
        ring_dev_mean: ring_dev,
    }
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(w: u16, h: u16, v: u8, noise: bool) -> RawImage {
        let mut img = RawImage {
            data: vec![v; (w as usize) * (h as usize) * 3],
            width: w,
            height: h,
            channels: 3,
        };
        if noise {
            for (i, b) in img.data.iter_mut().enumerate() {
                *b = (*b as i16 + ((i * 7) % 5) as i16 - 2) as u8;
            }
        }
        img
    }

    fn box_mask(w: u16, h: u16, x0: u16, y0: u16, x1: u16, y1: u16) -> Mask {
        let mut m = Mask {
            width: w,
            height: h,
            data: vec![0; (w as usize) * (h as usize)],
        };
        for y in y0..=y1 {
            for x in x0..=x1 {
                m.data[(y as usize) * (w as usize) + x as usize] = 255;
            }
        }
        m
    }

    #[test]
    fn clean_flat_reconstruction_passes() {
        let img = flat(120, 120, 100, true);
        let mask = box_mask(120, 120, 50, 50, 60, 60);
        assert!(find_residues(&img, &mask, &EvalConfig::default())
            .1
            .is_empty());
    }

    #[test]
    fn ghost_stroke_inside_mask_fails() {
        let mut img = flat(120, 120, 100, true);
        // leftover dark ink plate inside the masked region (worst ghost class:
        // solid residual, high absolute deviation from the paper)
        for y in 45u16..67 {
            for x in 45u16..67 {
                let p = ((y as usize) * 120 + x as usize) * 3;
                for c in 0..3 {
                    img.data[p + c] = 10;
                }
            }
        }
        let mask = box_mask(120, 120, 45, 45, 66, 66); // 22x22 = 484 px > min_area
        let f = find_residues(&img, &mask, &EvalConfig::default()).1;
        assert_eq!(f.len(), 1, "ghost plate must be flagged: {f:?}");
        assert!(f[0].edge_ratio > 2.5);
        assert!(f[0].dev_mean >= 80.0);
    }

    #[test]
    fn low_contrast_smudge_below_floor_passes() {
        // p33-strip class: huge RATIOS on dead-flat paper but invisible in
        // absolute terms — the calibration floors must spare it.
        let mut img = flat(120, 120, 250, false);
        for y in 46u16..66 {
            for x in 46u16..66 {
                let p = ((y as usize) * 120 + x as usize) * 3;
                for c in 0..3 {
                    img.data[p + c] = 240;
                }
            }
        }
        // thin dark hairline only (edge ratio explodes, absolutes stay tiny)
        for y in 46u16..66 {
            let p = ((y as usize) * 120 + 55usize) * 3;
            for c in 0..3 {
                img.data[p + c] = 200;
            }
        }
        let mask = box_mask(120, 120, 45, 45, 66, 66);
        assert!(find_residues(&img, &mask, &EvalConfig::default())
            .1
            .is_empty());
    }

    #[test]
    fn textured_background_continuation_passes() {
        // checkerboard background; mask region filled with the SAME checker
        // (what a good inpainter produces) must not be flagged
        let mut img = RawImage {
            data: vec![0; 120 * 120 * 3],
            width: 120,
            height: 120,
            channels: 3,
        };
        for y in 0..120usize {
            for x in 0..120usize {
                let v = if (x / 4 + y / 4) % 2 == 0 { 60 } else { 140 };
                let p = (y * 120 + x) * 3;
                img.data[p] = v;
                img.data[p + 1] = v;
                img.data[p + 2] = v;
            }
        }
        let mask = box_mask(120, 120, 50, 50, 63, 63);
        assert!(find_residues(&img, &mask, &EvalConfig::default())
            .1
            .is_empty());
    }

    #[test]
    fn speckle_below_min_area_is_skipped() {
        let img = flat(120, 120, 100, false);
        let mask = box_mask(120, 120, 50, 50, 52, 52); // 9 px
        assert!(find_residues(&img, &mask, &EvalConfig::default())
            .1
            .is_empty());
    }

    /// Calibration probe (not part of the suite): point EVAL_PROBE_DIR at a
    /// debug page directory (needs 5_inpainted.png + 4_mask_refined.png) and
    /// run `cargo test --release eval_probe_corpus -- --ignored --nocapture`.
    /// Measures evaluator verdicts on already-accepted pipeline output.
    #[test]
    #[ignore]
    fn eval_probe_corpus() {
        let dir = std::env::var("EVAL_PROBE_DIR").expect("set EVAL_PROBE_DIR");
        let mk = image::open(format!("{dir}/5_inpainted.png"))
            .unwrap()
            .to_rgb8();
        let (w, h) = (mk.width() as u16, mk.height() as u16);
        let img = RawImage {
            data: mk.into_raw(),
            width: w,
            height: h,
            channels: 3,
        };
        let mm = image::open(format!("{dir}/4_mask_refined.png"))
            .unwrap()
            .to_luma8();
        let mask = Mask {
            width: mm.width() as u16,
            height: mm.height() as u16,
            data: mm.into_raw(),
        };
        let (checked, failed) = find_residues(
            &img,
            &mask,
            &EvalConfig {
                min_area: 100,
                ..Default::default()
            },
        );
        println!(
            "{}: checked={checked} failed={}",
            dir.rsplit('/').next().unwrap_or(&dir),
            failed.len()
        );
        for f in &failed {
            println!(
                "  [{},{},{},{}] area={} edge={:.1} dev={:.1}",
                f.x0, f.y0, f.x1, f.y1, f.area, f.edge_ratio, f.dev_ratio
            );
        }
    }
}
