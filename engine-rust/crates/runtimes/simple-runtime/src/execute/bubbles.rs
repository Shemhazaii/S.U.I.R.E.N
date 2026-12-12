//! Koharu-style bubble assignment.
//!
//! When the detector segments real speech balloons (RF-DETR's `bubble` class,
//! surfaced as `Detection::bubbles`), outline each text block with that
//! segmentation instead of the renderer's enclosed-light-region heuristic
//! (`png::bubble_polygons`), which leaks onto white body/bed art on busy
//! pages. Mirrors `koharu_layout_highres`: bubbles are connected components
//! of the bubble mask, ownership is decided by counting the block's *pixels*
//! inside a bubble (not its bbox — a side remark's box can overlap a balloon
//! it isn't in), and the outline is the component's contour simplified with
//! Douglas-Peucker.
//!
//! Blocks the detector put in no balloon keep `bubble_polygon = None`; the
//! WS backfill (`bubble_polygon.is_none()` guard) then fills them with the
//! legacy heuristic, so SFX/panel text behavior is unchanged.

use std::collections::HashMap;

use interface_image::Mask;
use log::info;
use opencv::{
    core::{Mat, MatTrait, MatTraitConst},
    imgproc,
};
use textline_merge::TextBlock;

/// Fraction of a block's sampled corners inside one balloon component for
/// that balloon to own the block. Koharu's `IN_BUBBLE`: measured on Manga109,
/// no text had a fifth of its box in a *second* balloon, so 0.5 is safe.
const IN_BUBBLE: f64 = 0.5;

/// Minimum balloon component size in page pixels — detector noise below this
/// shouldn't carve outlines.
const MIN_BUBBLE_AREA: i32 = 900;

pub fn assign_detected_bubbles(blocks: &mut [TextBlock], bubble_mask: Option<&Mask>) {
    let Some(mask) = bubble_mask else { return };
    let (w, h) = (mask.width as i32, mask.height as i32);
    if w <= 0 || h <= 0 || mask.data.len() < (w as usize) * (h as usize) {
        return;
    }

    // Component-label map for the union of all balloon instance masks.
    let mut labels_mat = Mat::default();
    let mut stats_mat = Mat::default();
    let mut centroids_mat = Mat::default();
    let count = match mat_from_mask(mask, w, h).and_then(|bin| {
        Ok(imgproc::connected_components_with_stats(
            &bin,
            &mut labels_mat,
            &mut stats_mat,
            &mut centroids_mat,
            8,
            opencv::core::CV_32S,
        )?)
    }) {
        Ok(n) => n,
        Err(e) => {
            info!("bubbles: connected components failed: {e}");
            return;
        }
    };
    if count <= 1 {
        return;
    }

    // Contour polygon per component id (skip noise).
    let mut polys: HashMap<i32, Vec<[f64; 2]>> = HashMap::new();
    for id in 1..count {
        let bw = stats_mat.at_2d::<i32>(id, 2).map(|v| *v).unwrap_or(0);
        let bh = stats_mat.at_2d::<i32>(id, 3).map(|v| *v).unwrap_or(0);
        if bw * bh < MIN_BUBBLE_AREA {
            continue;
        }
        if let Some(poly) = component_contour(&labels_mat, id) {
            polys.insert(id, poly);
        }
    }
    if polys.is_empty() {
        return;
    }

    let mut assigned = 0usize;
    for block in blocks.iter_mut() {
        // Ownership by sampled block corners (Koharu counts glyph pixels;
        // block corners are the closest proxy we have before OCR rasterize).
        let mut counts: HashMap<i32, u32> = HashMap::new();
        let mut sampled = 0u32;
        for quad in &block.lines {
            for p in quad {
                let x = p.x.max(0).min(w as i64 - 1) as i32;
                let y = p.y.max(0).min(h as i64 - 1) as i32;
                if let Ok(l) = labels_mat.at_2d::<i32>(y, x) {
                    if *l > 0 && polys.contains_key(l) {
                        *counts.entry(*l).or_default() += 1;
                    }
                }
                sampled += 1;
            }
        }
        if sampled == 0 {
            continue;
        }
        let Some((&owner, &hits)) = counts.iter().max_by_key(|(_, c)| *c) else {
            continue;
        };
        if (hits as f64) / (sampled as f64) < IN_BUBBLE {
            continue;
        }
        if let Some(poly) = polys.get(&owner) {
            block.bubble_polygon = Some(poly.clone());
            assigned += 1;
        }
    }
    info!(
        "bubbles: {} balloon components, {} blocks outlined from detector segmentation",
        polys.len(),
        assigned
    );
}

fn mat_from_mask(mask: &Mask, w: i32, h: i32) -> anyhow::Result<Mat> {
    // Mask data is single-channel 0/255; connected_components needs 8UC1.
    let flat = Mat::from_slice(&mask.data)?;
    let m = flat.reshape(1, h)?;
    anyhow::ensure!(m.size()?.width == w, "bubble mask row width mismatch");
    Ok(m.clone_pointee())
}

fn poly_area(c: &opencv::core::Vector<opencv::core::Point>) -> f64 {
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

/// Iterative-per-stack Douglas-Peucker, same eps policy as the png renderer.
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
    pts.iter()
        .enumerate()
        .filter(|(i, _)| keep[*i])
        .map(|(_, p)| *p)
        .collect()
}

/// External contour of one component label, simplified the same way the
/// renderer simplifies its heuristic polygons (eps = 0.4% of perimeter,
/// clamped to 1.5..6 px).
fn component_contour(labels: &Mat, id: i32) -> Option<Vec<[f64; 2]>> {
    let bin = component_bin(labels, id)?;
    let mut contours = opencv::core::Vector::<opencv::core::Vector<opencv::core::Point>>::new();
    imgproc::find_contours(
        &bin,
        &mut contours,
        imgproc::RETR_EXTERNAL,
        imgproc::CHAIN_APPROX_SIMPLE,
        opencv::core::Point::default(),
    )
    .ok()?;
    let best = contours
        .iter()
        .max_by(|a, b| {
            poly_area(a)
                .partial_cmp(&poly_area(b))
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;
    if best.len() < 3 {
        return None;
    }
    let pts: Vec<[f64; 2]> = best.iter().map(|p| [p.x as f64, p.y as f64]).collect();
    let per = poly_perimeter(&pts);
    let eps = (per * 0.004).clamp(1.5, 6.0);
    Some(douglas_peucker(&pts, eps))
}

/// 8UC1 binary image isolating one component label (full page window; the
/// components here are balloon-sized, no bbox cropping needed).
fn component_bin(labels: &Mat, id: i32) -> Option<Mat> {
    let sz = labels.size().ok()?;
    let (w, h) = (sz.width as usize, sz.height as usize);
    let mut bin: Vec<u8> = Vec::with_capacity(w * h);
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let l = *labels.at_2d::<i32>(y, x).ok()?;
            bin.push(if l == id { 255 } else { 0 });
        }
    }
    let flat = Mat::from_slice(&bin).ok()?;
    flat.reshape(1, h as i32).ok().map(|m| m.clone_pointee())
}
