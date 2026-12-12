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
    core::{Mat, MatExprTraitConst, MatTrait, MatTraitConst},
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

pub fn assign_detected_bubbles(
    blocks: &mut [TextBlock],
    bubble_mask: Option<&Mask>,
    instances: &[Mask],
) {
    let Some(mask) = bubble_mask else { return };
    let (w, h) = (mask.width as i32, mask.height as i32);
    if w <= 0 || h <= 0 || mask.data.len() < (w as usize) * (h as usize) {
        return;
    }

    // Label map: with per-instance data each balloon keeps its own label, so
    // touching/overlapping balloons stay separate objects (earlier instance
    // wins shared pixels). Without it, fall back to connected components of
    // the unioned mask.
    let mut labels_mat = Mat::default();
    let mut areas: HashMap<i32, i64> = HashMap::new();
    let mut cc_count = 0i32;
    let mut stats_mat = Mat::default();
    if !instances.is_empty() {
        match Mat::zeros(h, w, opencv::core::CV_32S)
            .and_then(|expr| expr.to_mat())
        {
            Ok(m) => labels_mat = m,
            Err(e) => {
                info!("bubbles: label map alloc failed: {e}");
                return;
            }
        }
        for (k, inst) in instances.iter().enumerate() {
            let id = (k + 1) as i32;
            if inst.width as i32 != w
                || inst.height as i32 != h
                || inst.data.len() < (w as usize) * (h as usize)
            {
                continue;
            }
            let mut area = 0i64;
            for y in 0..h {
                for x in 0..w {
                    if inst.data[(y as usize) * (w as usize) + (x as usize)] > 127 {
                        if let Ok(cell) = labels_mat.at_2d_mut::<i32>(y, x) {
                            if *cell == 0 {
                                *cell = id;
                                area += 1;
                            }
                        }
                    }
                }
            }
            if area > 0 {
                areas.insert(id, area);
            }
        }
    } else {
        let mut centroids_mat = Mat::default();
        cc_count = match mat_from_mask(mask, w, h).and_then(|bin| {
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
    }

    // Contour polygon per component id (skip noise).
    let mut polys: HashMap<i32, Vec<[f64; 2]>> = HashMap::new();
    if !instances.is_empty() {
        for (&id, &area) in areas.iter() {
            if area < MIN_BUBBLE_AREA as i64 {
                continue;
            }
            if let Some(poly) = component_contour(&labels_mat, id) {
                polys.insert(id, poly);
            }
        }
    } else {
        for id in 1..cc_count {
            let bw = stats_mat.at_2d::<i32>(id, 2).map(|v| *v).unwrap_or(0);
            let bh = stats_mat.at_2d::<i32>(id, 3).map(|v| *v).unwrap_or(0);
            if bw * bh < MIN_BUBBLE_AREA {
                continue;
            }
            if let Some(poly) = component_contour(&labels_mat, id) {
                polys.insert(id, poly);
            }
        }
    }
    if polys.is_empty() {
        return;
    }

    let mut assigned = 0usize;
    let mut claims: Vec<(usize, i32)> = Vec::new();
    for (bi, block) in blocks.iter_mut().enumerate() {
        // Ownership by sampled block corners (Koharu counts glyph pixels;
        // block corners are the closest proxy we have before OCR rasterize).
        let mut counts: HashMap<i32, u32> = HashMap::new();
        let mut sampled = 0u32;
        for quad in &block.lines {
            // Corners alone under-count on long lines over curved
            // balloon edges; edge midpoints sample the interior too.
            let mut pts: [(i32, i32); 8] = [(0, 0); 8];
            for (k, p) in quad.iter().enumerate() {
                pts[k] = (
                    p.x.max(0).min(w as i64 - 1) as i32,
                    p.y.max(0).min(h as i64 - 1) as i32,
                );
                let q = &quad[(k + 1) % 4];
                pts[4 + k] = (
                    ((p.x + q.x) / 2).max(0).min(w as i64 - 1) as i32,
                    ((p.y + q.y) / 2).max(0).min(h as i64 - 1) as i32,
                );
            }
            for (x, y) in pts {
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
            claims.push((bi, owner));
        }
    }
    info!(
        "bubbles: {} balloon components, {} blocks outlined from detector segmentation",
        polys.len(),
        assigned
    );

    // Class-aware detectors can merge two touching/overlapping balloons into
    // a single instance. When several blocks legitimately claim the same
    // instance, split it into lobes (watershed on the distance transform)
    // and hand each claimant its own lobe outline.
    let mut contested: HashMap<i32, Vec<usize>> = HashMap::new();
    for &(bi, owner) in claims.iter() {
        contested.entry(owner).or_default().push(bi);
    }
    let mut split = 0usize;
    for (owner, idxs) in contested {
        if idxs.len() < 2 || !polys.contains_key(&owner) {
            continue;
        }
        // Seed each claimant's lettering box; watershed splits the merged
        // blob along its medial axis between the seeds.
        let boxes: Vec<(i32, i32, i32, i32)> = idxs
            .iter()
            .map(|&bi| {
                let mut x1 = i32::MAX;
                let mut y1 = i32::MAX;
                let mut x2 = i32::MIN;
                let mut y2 = i32::MIN;
                for quad in &blocks[bi].lines {
                    for p in quad {
                        x1 = x1.min(p.x as i32);
                        y1 = y1.min(p.y as i32);
                        x2 = x2.max(p.x as i32);
                        y2 = y2.max(p.y as i32);
                    }
                }
                (x1, y1, x2, y2)
            })
            .collect();
        let Some(lobes) = split_lobe_polygons(&labels_mat, owner, w, h, &boxes) else {
            continue;
        };
        for (poly, k) in lobes {
            if let Some(&bi) = idxs.get(k) {
                blocks[bi].bubble_polygon = Some(poly);
                split += 1;
            }
        }
    }
    if split > 0 {
        info!("bubbles: split merged balloons for {split} block(s)");
    }
}

/// Split one labelled balloon between its claiming text blocks via marker
/// watershed: each block's lettering seeds a basin, boundaries follow the
/// shape's medial axis. Returns (polygon, block index) per claimant.
fn split_lobe_polygons(
    labels: &Mat,
    owner: i32,
    w: i32,
    h: i32,
    boxes: &[(i32, i32, i32, i32)], // block line bboxes (x1,y1,x2,y2), page coords
) -> Option<Vec<(Vec<[f64; 2]>, usize)>> {
    use opencv::core::CV_8UC1;
    if boxes.len() < 2 {
        return None;
    }
    // Binary image of just this instance.
    let mut bin = Mat::zeros(h, w, CV_8UC1).ok()?.to_mat().ok()?;
    for y in 0..h {
        for x in 0..w {
            if *labels.at_2d::<i32>(y, x).ok()? == owner {
                *bin.at_2d_mut::<u8>(y, x).ok()? = 255;
            }
        }
    }
    // Watershed on the distance transform: basins grow from the markers and
    // merge along the medial axis, giving a fair split of the merged blob.
    let mut dist = Mat::default();
    imgproc::distance_transform(&bin, &mut dist, 2, 3, opencv::core::CV_32F).ok()?;
    let mut mx = 1.0f32;
    for y in 0..h {
        for x in 0..w {
            let v = *dist.at_2d::<f32>(y, x).ok()?;
            if v > mx {
                mx = v;
            }
        }
    }
    let mut grad = Mat::zeros(h, w, CV_8UC1).ok()?.to_mat().ok()?;
    for y in 0..h {
        for x in 0..w {
            *grad.at_2d_mut::<u8>(y, x).ok()? =
                ((*dist.at_2d::<f32>(y, x).ok()? / mx) * 255.0) as u8;
        }
    }
    let mut dil = Mat::default();
    imgproc::dilate(
        &bin,
        &mut dil,
        &Mat::ones(5, 5, CV_8UC1).ok()?.to_mat().ok()?,
        opencv::core::Point::new(-1, -1),
        2,
        opencv::core::BORDER_CONSTANT,
        opencv::core::Scalar::all(0.0),
    )
    .ok()?;
    // Markers: 1 = sure background, 2+k = block k's lettering box.
    let mut markers = Mat::zeros(h, w, opencv::core::CV_32S).ok()?.to_mat().ok()?;
    let mut seeded = 0usize;
    for (k, &(x1, y1, x2, y2)) in boxes.iter().enumerate() {
        let x1 = x1.max(0).min(w - 1);
        let y1 = y1.max(0).min(h - 1);
        let x2 = x2.max(0).min(w - 1);
        let y2 = y2.max(0).min(h - 1);
        let mut hits = 0usize;
        for y in y1..=y2 {
            for x in x1..=x2 {
                if *bin.at_2d::<u8>(y, x).ok()? > 0 {
                    let m = markers.at_2d_mut::<i32>(y, x).ok()?;
                    if *m == 0 {
                        *m = (k + 2) as i32;
                        hits += 1;
                    }
                }
            }
        }
        if hits > 0 {
            seeded += 1;
        }
    }
    if seeded < 2 {
        return None;
    }
    for y in 0..h {
        for x in 0..w {
            let m = markers.at_2d_mut::<i32>(y, x).ok()?;
            if *m == 0 && *bin.at_2d::<u8>(y, x).ok()? == 0 && *dil.at_2d::<u8>(y, x).ok()? > 0 {
                *m = 1;
            }
        }
    }
    let mut bgr = Mat::default();
    imgproc::cvt_color(
        &grad,
        &mut bgr,
        opencv::imgproc::COLOR_GRAY2BGR,
        3,
        opencv::core::AlgorithmHint::ALGO_HINT_DEFAULT,
    )
    .ok()?;
    imgproc::watershed(&bgr, &mut markers).ok()?;
    let mut out = Vec::new();
    for k in 0..boxes.len() {
        if let Some(poly) = component_contour(&markers, (k + 2) as i32) {
            out.push((poly, k));
        }
    }
    if out.len() < 2 {
        return None;
    }
    Some(out)
}

/// Fraction of a block's line boxes that must sit on the detector's
/// onomatopoeia segmentation for the block to be sound-effect lettering.
const IN_ONO: f64 = 0.3;

/// Flag blocks whose line boxes lie over the detector's onomatopoeia
/// segmentation, so the renderer can style-match their lettering. The mask
/// holds the class-aware detector's `onomatopoeia` instance masks: ordinary
/// balloon text has essentially none of its line box covered, while SFX
/// glyphs cover a large share of their own line boxes.
pub fn mark_onomatopoeia(blocks: &mut [TextBlock], ono_mask: Option<&Mask>) {
    let Some(mask) = ono_mask else { return };
    let (w, h) = (mask.width as i32, mask.height as i32);
    if w <= 0 || h <= 0 || mask.data.len() < (w as usize) * (h as usize) {
        return;
    }
    let on_ono = |x: i32, y: i32| mask.data[(y * w + x) as usize] != 0;
    let mut marked = 0usize;
    for b in blocks.iter_mut() {
        let (mut hit, mut total) = (0u64, 0u64);
        for quad in &b.lines {
            let xs: Vec<i32> = quad.iter().map(|p| p.x as i32).collect();
            let ys: Vec<i32> = quad.iter().map(|p| p.y as i32).collect();
            let (x1, x2) = (xs.iter().min().copied().unwrap_or(0), xs.iter().max().copied().unwrap_or(0));
            let (y1, y2) = (ys.iter().min().copied().unwrap_or(0), ys.iter().max().copied().unwrap_or(0));
            let (x1, y1) = (x1.clamp(0, w - 1), y1.clamp(0, h - 1));
            let (x2, y2) = (x2.clamp(0, w - 1), y2.clamp(0, h - 1));
            if x2 <= x1 || y2 <= y1 {
                continue;
            }
            for y in y1..=y2 {
                for x in x1..=x2 {
                    total += 1;
                    if on_ono(x, y) {
                        hit += 1;
                    }
                }
            }
        }
        if total > 0 && (hit as f64) >= IN_ONO * (total as f64) {
            b.onomatopoeia = true;
            marked += 1;
        }
    }
    if marked > 0 {
        info!("bubbles: {marked} block(s) flagged onomatopoeia by layout mask");
    }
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
