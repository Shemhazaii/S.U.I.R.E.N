//! Mosaic / pixelation censorship detection.
//!
//! PORTED from https://github.com/spgsroot/koharu (Apache-2.0), file
//! `crates/koharu-ml/src/eromanga_seg.rs`: `detect_mosaic_mask` and every
//! helper it uses (`mostly_monochrome`, `retain_large_mosaic_regions`,
//! `sample_positions`, `retain_vertices_among_flat_tiles`, `flat_integral`,
//! `rgb_to_opencv_hsv`, `integral_image`, `rect_average`, `repeated_feature`,
//! `estimate_period`). The algorithm, lattice tests and EVERY constant and
//! threshold are identical to upstream. Deviations for this engine, each
//! behaviour-preserving or strictly safer:
//!
//! - I/O is a flat row-major RGB byte slice (3 bytes per pixel, no alpha —
//!   this engine's `RawImage` layout) instead of `image::RgbImage`, and the
//!   result is a `Vec<u8>` 0/255 mask that is ALWAYS `width * height` long.
//!   Upstream's early returns already produced a full-size zero image, so
//!   only the type changes.
//! - `MosaicConfig` is public with public fields and the detector takes
//!   `&MosaicConfig` instead of hard-coding `MosaicConfig::default()`.
//! - `retain_large_mosaic_regions` replaces `imageproc`'s
//!   `connected_components(Connectivity::Eight)` with an inline 8-connected
//!   flood fill (labels are `u32`; imageproc stores them in `u8` and would
//!   wrap past 255 components — areas stay exact here, otherwise identical
//!   semantics).
//! - The `if ... && let` chains in `estimate_period` become nested `if let`s
//!   because this crate builds on edition 2021 (semantics identical).
//! - The half- to full-page upscale still calls `image::imageops::resize`
//!   with `FilterType::Nearest` exactly as upstream, so mask pixels match.
//!
//! Upstream module documentation for this path follows verbatim:
//!
//! Mosaic detection ports the feature-map and period heuristics from
//! `comfyui-fast-mosaic-detector` (MIT, Takahiro Yano). Koharu adds one check
//! of its own: a lattice vertex must sit among flat tiles at full resolution,
//! which keeps halftone dot screens from passing for mosaics.

use image::{GrayImage, imageops::FilterType};

/// Tunables of the mosaic detector; values mirror upstream's private
/// `MosaicConfig`.
#[derive(Clone, Copy, Debug)]
pub struct MosaicConfig {
    pub hue_low: f32,
    pub hue_high: f32,
    pub saturation_threshold: f32,
    pub gradient_threshold: f32,
    pub ratio_threshold: f32,
    pub length_min: usize,
    pub length_max: usize,
    pub band_height: usize,
    pub band_half_width: usize,
    /// Side of the window that must be flat for a pixel to count as tile interior.
    pub flat_window: usize,
    /// Largest per-channel spread inside that window; lossy sources wander by a few levels.
    pub flat_tolerance: u8,
    /// Radius around a lattice vertex over which tile interior is counted.
    pub flat_radius: usize,
    /// Smallest share of tile interior around a vertex.
    pub flat_fraction: f32,
}

impl Default for MosaicConfig {
    fn default() -> Self {
        Self {
            hue_low: 35.0,
            hue_high: 160.0,
            saturation_threshold: 25.0,
            gradient_threshold: 2.5,
            ratio_threshold: 2.74,
            length_min: 4,
            length_max: 25,
            band_height: 1,
            band_half_width: 15,
            flat_window: 4,
            flat_tolerance: 20,
            flat_radius: 10,
            flat_fraction: 0.12,
        }
    }
}

/// Detects pixelation censorship in an RGB page.
///
/// `rgb` is the original page (`width * height * 3` bytes, RGB rows). Returns
/// a full `width * height` 0/255 mask — never shorter, so callers may OR it
/// with other masks and index blindly.
pub fn mosaic_mask(
    rgb: &[u8],
    width: usize,
    height: usize,
    cfg: &MosaicConfig,
) -> Vec<u8> {
    debug_assert_eq!(rgb.len(), width * height * 3);
    debug_assert!(width <= u32::MAX as usize && height <= u32::MAX as usize);
    let small_width = (width / 2).max(1);
    let small_height = (height / 2).max(1);
    if small_width < 9 || small_height < 9 {
        return vec![0_u8; width * height];
    }
    // The half-resolution grid keeps its source coordinates so lattice vertices
    // can be checked against the full-resolution page.
    let columns = sample_positions(width, small_width);
    let rows = sample_positions(height, small_height);
    let mut small = vec![0_u8; small_width * small_height * 3];
    for y in 0..small_height {
        for x in 0..small_width {
            let source = (rows[y] * width + columns[x]) * 3;
            let target = (y * small_width + x) * 3;
            small[target..target + 3].copy_from_slice(&rgb[source..source + 3]);
        }
    }

    let mut value = vec![0.0_f32; small_width * small_height];
    let mut eligible = vec![false; small_width * small_height];
    for (index, pixel) in small.chunks_exact(3).enumerate() {
        let (hue, saturation, brightness) = rgb_to_opencv_hsv([pixel[0], pixel[1], pixel[2]]);
        value[index] = brightness;
        eligible[index] = hue <= cfg.hue_low
            || hue >= cfg.hue_high
            || saturation <= cfg.saturation_threshold;
    }

    let mut horizontal = vec![0.0_f32; small_width * small_height];
    let mut vertical = vec![0.0_f32; small_width * small_height];
    for y in 0..small_height {
        for x in 0..small_width {
            let index = y * small_width + x;
            if y + 1 < small_height {
                horizontal[index] = (value[index] - value[index + small_width]).abs();
            }
            if x + 1 < small_width {
                vertical[index] = (value[index] - value[index + 1]).abs();
            }
        }
    }
    let horizontal = integral_image(&horizontal, small_width, small_height);
    let vertical = integral_image(&vertical, small_width, small_height);
    let mut feature = vec![false; small_width * small_height];
    let band = cfg.band_height;
    let half = cfg.band_half_width;
    for y in (2 + band)..small_height.saturating_sub(3 + band) {
        for x in (2 + band)..small_width.saturating_sub(3 + band) {
            let x0 = x.saturating_sub(half);
            let x1 = (x + half + 1).min(small_width);
            let y0 = y.saturating_sub(half);
            let y1 = (y + half + 1).min(small_height);
            let val1h = rect_average(&horizontal, small_width, x0, x1, y - 2 - band, y - 2);
            let val2h = rect_average(&horizontal, small_width, x0, x1, y + 3, y + 3 + band);
            let val3h = rect_average(&horizontal, small_width, x0, x1, y, y + 1);
            let val1v = rect_average(&vertical, small_width, x - 2 - band, x - 2, y0, y1);
            let val2v = rect_average(&vertical, small_width, x + 3, x + 3 + band, y0, y1);
            let val3v = rect_average(&vertical, small_width, x, x + 1, y0, y1);
            let val12 = val1h + val2h + val1v + val2v + 1.0;
            let val3hv = val3h * val3v;
            let ratio = 16.0 * val3hv / (val12 * val12 + f32::EPSILON);
            feature[y * small_width + x] = eligible[y * small_width + x]
                && val3hv > cfg.gradient_threshold.powi(2)
                && ratio > cfg.ratio_threshold.powi(2);
        }
    }

    retain_vertices_among_flat_tiles(&mut feature, rgb, width, height, &columns, &rows, cfg);

    let Some(period) = estimate_period(&feature, small_width, small_height, cfg) else {
        return vec![0_u8; width * height];
    };
    let radius = period.div_ceil(2);
    let mut dilated = vec![false; small_width * small_height];
    for y in 0..small_height {
        for x in 0..small_width {
            if !feature[y * small_width + x]
                || !repeated_feature(&feature, small_width, small_height, x, y, period)
            {
                continue;
            }
            let top = y.saturating_sub(radius);
            let bottom = (y + radius + 1).min(small_height);
            let left = x.saturating_sub(radius);
            let right = (x + radius + 1).min(small_width);
            for target_y in top..bottom {
                dilated[target_y * small_width + left..target_y * small_width + right].fill(true);
            }
        }
    }

    let small_mask: Vec<u8> = dilated
        .iter()
        .map(|&on| u8::from(on) * 255)
        .collect();
    let small_mask = GrayImage::from_raw(small_width as u32, small_height as u32, small_mask)
        .expect("the half-resolution mask has the dimensions it was built with");
    let mask = image::imageops::resize(&small_mask, width as u32, height as u32, FilterType::Nearest)
        .into_raw();
    if mostly_monochrome(rgb, width, height) {
        retain_large_mosaic_regions(&mask, width, height)
    } else {
        mask
    }
}

fn mostly_monochrome(rgb: &[u8], width: usize, height: usize) -> bool {
    let chromatic = rgb
        .chunks_exact(3)
        .filter(|pixel| {
            let maximum = pixel.iter().copied().max().unwrap_or(0);
            let minimum = pixel.iter().copied().min().unwrap_or(0);
            maximum.abs_diff(minimum) > 8
        })
        .count();
    chromatic.saturating_mul(100) < width * height
}

/// Keeps only mask components of at least `1/400` of the page (minimum 64 px).
fn retain_large_mosaic_regions(mask: &[u8], width: usize, height: usize) -> Vec<u8> {
    let (labels, areas) = component_areas(mask, width, height);
    let minimum_area = (width * height).div_ceil(400).max(64);
    labels
        .iter()
        .map(|&label| {
            if label > 0 && areas[label as usize] >= minimum_area {
                255
            } else {
                0
            }
        })
        .collect()
}

/// Eight-connected components of a 0/nonzero mask; label 0 is background and
/// `areas[label]` the pixel count of each component.
fn component_areas(mask: &[u8], width: usize, height: usize) -> (Vec<u32>, Vec<usize>) {
    let mut labels = vec![0_u32; mask.len()];
    let mut areas = vec![0_usize; 1];
    let mut pending = Vec::new();
    for start in 0..mask.len() {
        if mask[start] == 0 || labels[start] != 0 {
            continue;
        }
        let label = areas.len() as u32;
        areas.push(0);
        labels[start] = label;
        pending.push(start);
        while let Some(index) = pending.pop() {
            areas[label as usize] += 1;
            let (x, y) = (index % width, index / width);
            for ny in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    let neighbour = ny * width + nx;
                    if mask[neighbour] != 0 && labels[neighbour] == 0 {
                        labels[neighbour] = label;
                        pending.push(neighbour);
                    }
                }
            }
        }
    }
    (labels, areas)
}

/// Full-resolution source of every cell of the half-resolution grid: the pixel
/// `imageops::resize` samples for `FilterType::Nearest`, kept explicit so
/// vertices can be mapped back onto the page.
fn sample_positions(full: usize, small: usize) -> Vec<usize> {
    let ratio = full as f32 / small as f32;
    (0..small)
        .map(|index| (((index as f32 + 0.5) * ratio).floor() as usize).min(full - 1))
        .collect()
}

/// Drops lattice-vertex candidates that do not sit among flat tiles.
///
/// A pixel mosaic repaints every tile in a single colour, so the page around a
/// real vertex is mostly flat. A dot screen is not: ink and paper alternate
/// inside every lattice cell, so no flat window is wider than a dot. Sampling
/// such a screen on the half-resolution grid still aliases the dots into a
/// dense lattice of vertices, which would outvote real tiles in the period
/// histogram and satisfy the repetition test on its own, so candidates are
/// verified before either runs. This is a deliberate divergence from upstream,
/// which accepts any periodic edge lattice.
fn retain_vertices_among_flat_tiles(
    feature: &mut [bool],
    rgb: &[u8],
    full_width: usize,
    full_height: usize,
    columns: &[usize],
    rows: &[usize],
    cfg: &MosaicConfig,
) {
    if !feature.contains(&true) {
        return;
    }
    let flat = flat_integral(rgb, full_width, full_height, cfg);
    for (index, hit) in feature.iter_mut().enumerate() {
        if !*hit {
            continue;
        }
        let x = columns[index % columns.len()];
        let y = rows[index / columns.len()];
        let density = rect_average(
            &flat,
            full_width,
            x.saturating_sub(cfg.flat_radius),
            (x + cfg.flat_radius + 1).min(full_width),
            y.saturating_sub(cfg.flat_radius),
            (y + cfg.flat_radius + 1).min(full_height),
        );
        *hit = density >= cfg.flat_fraction;
    }
}

/// Integral image of the pixels whose `flat_window`-square neighbourhood,
/// clamped at the page edge, varies by at most `flat_tolerance` in every
/// channel.
fn flat_integral(rgb: &[u8], width: usize, height: usize, cfg: &MosaicConfig) -> Vec<f32> {
    let raw = rgb;
    let before = cfg.flat_window / 2;
    let after = cfg.flat_window - before - 1;
    let stride = width + 1;
    let mut integral = vec![0.0_f32; stride * (height + 1)];
    for y in 0..height {
        let rows = y.saturating_sub(before)..=(y + after).min(height - 1);
        let mut row_total = 0.0_f32;
        for x in 0..width {
            let columns = x.saturating_sub(before)..=(x + after).min(width - 1);
            let mut minimum = [u8::MAX; 3];
            let mut maximum = [u8::MIN; 3];
            let mut is_flat = true;
            'window: for row in rows.clone() {
                for column in columns.clone() {
                    let offset = (row * width + column) * 3;
                    for (channel, &sample) in raw[offset..offset + 3].iter().enumerate() {
                        minimum[channel] = minimum[channel].min(sample);
                        maximum[channel] = maximum[channel].max(sample);
                        if maximum[channel] - minimum[channel] > cfg.flat_tolerance {
                            is_flat = false;
                            break 'window;
                        }
                    }
                }
            }
            if is_flat {
                row_total += 1.0;
            }
            integral[(y + 1) * stride + x + 1] = integral[y * stride + x + 1] + row_total;
        }
    }
    integral
}

fn rgb_to_opencv_hsv([red, green, blue]: [u8; 3]) -> (f32, f32, f32) {
    let red = f32::from(red) / 255.0;
    let green = f32::from(green) / 255.0;
    let blue = f32::from(blue) / 255.0;
    let maximum = red.max(green).max(blue);
    let minimum = red.min(green).min(blue);
    let delta = maximum - minimum;
    let hue = if delta <= f32::EPSILON {
        0.0
    } else if maximum == red {
        60.0 * ((green - blue) / delta).rem_euclid(6.0)
    } else if maximum == green {
        60.0 * ((blue - red) / delta + 2.0)
    } else {
        60.0 * ((red - green) / delta + 4.0)
    } / 2.0;
    let saturation = if maximum <= f32::EPSILON {
        0.0
    } else {
        delta / maximum * 255.0
    };
    (hue, saturation, maximum * 255.0)
}

fn integral_image(values: &[f32], width: usize, height: usize) -> Vec<f32> {
    let stride = width + 1;
    let mut integral = vec![0.0_f32; stride * (height + 1)];
    for y in 0..height {
        let mut row = 0.0;
        for x in 0..width {
            row += values[y * width + x];
            integral[(y + 1) * stride + x + 1] = integral[y * stride + x + 1] + row;
        }
    }
    integral
}

fn rect_average(
    integral: &[f32],
    width: usize,
    left: usize,
    right: usize,
    top: usize,
    bottom: usize,
) -> f32 {
    if right <= left || bottom <= top {
        return 0.0;
    }
    let stride = width + 1;
    let sum = integral[bottom * stride + right]
        - integral[top * stride + right]
        - integral[bottom * stride + left]
        + integral[top * stride + left];
    sum / ((right - left) * (bottom - top)) as f32
}

fn repeated_feature(
    feature: &[bool],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    period: usize,
) -> bool {
    let matching = |horizontal: bool| {
        [-1_i64, 1].iter().any(|direction| {
            (-1_i64..=1).any(|slack| {
                let offset = *direction * period as i64 + slack;
                let target = if horizontal {
                    (x as i64 + offset, y as i64)
                } else {
                    (x as i64, y as i64 + offset)
                };
                target.0 >= 0
                    && target.1 >= 0
                    && target.0 < width as i64
                    && target.1 < height as i64
                    && feature[target.1 as usize * width + target.0 as usize]
            })
        })
    };
    matching(true) && matching(false)
}

fn estimate_period(
    feature: &[bool],
    width: usize,
    height: usize,
    cfg: &MosaicConfig,
) -> Option<usize> {
    let mut horizontal = vec![0_u32; cfg.length_max + 1];
    let mut vertical = vec![0_u32; cfg.length_max + 1];
    for y in 0..height.saturating_sub(cfg.length_max) {
        for x in 0..width.saturating_sub(cfg.length_max) {
            if !feature[y * width + x] {
                continue;
            }
            // Upstream discards clusters of adjacent gradient hits before
            // looking for repeated orthogonal, tile-sized spacing.
            if !(1..cfg.length_min).any(|offset| feature[y * width + x + offset]) {
                if let Some(distance) = (cfg.length_min..=cfg.length_max)
                    .find(|&distance| feature[y * width + x + distance])
                {
                    horizontal[distance] += 1;
                }
            }
            if !(1..cfg.length_min).any(|offset| feature[(y + offset) * width + x]) {
                if let Some(distance) = (cfg.length_min..=cfg.length_max)
                    .find(|&distance| feature[(y + distance) * width + x])
                {
                    vertical[distance] += 1;
                }
            }
        }
    }
    let sum_x: u32 = horizontal.iter().sum();
    let sum_y: u32 = vertical.iter().sum();
    let (x_period, x_hits) = (cfg.length_min..=cfg.length_max)
        .map(|period| (period, horizontal[period]))
        .max_by_key(|&(_, hits)| hits)?;
    let (y_period, y_hits) = (cfg.length_min..=cfg.length_max)
        .map(|period| (period, vertical[period]))
        .max_by_key(|&(_, hits)| hits)?;
    if sum_x <= 2
        || sum_y <= 2
        || x_hits <= 3
        || y_hits <= 3
        || x_hits as f32 / sum_x as f32 <= 0.1
        || y_hits as f32 / sum_y as f32 <= 0.1
        || x_period.abs_diff(y_period) > 2
    {
        return None;
    }
    Some((x_period + y_period) / 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Adapted for this engine: canvases are flat RGB slices (3 bytes per
    // pixel) and `mosaic_mask` takes the page plus a `MosaicConfig`.

    fn canvas(width: usize, height: usize, color: [u8; 3]) -> Vec<u8> {
        let mut page = vec![0_u8; width * height * 3];
        for pixel in page.chunks_exact_mut(3) {
            pixel.copy_from_slice(&color);
        }
        page
    }

    fn fill(page: &mut [u8], width: usize, left: usize, top: usize, right: usize, bottom: usize, color: [u8; 3]) {
        for y in top..bottom {
            for x in left..right {
                let offset = (y * width + x) * 3;
                page[offset..offset + 3].copy_from_slice(&color);
            }
        }
    }

    #[test]
    fn detects_pixel_grid_and_rejects_flat_image() {
        let mut pixelated = canvas(192, 192, [220, 170, 150]);
        for tile_y in 5..19 {
            for tile_x in 5..19 {
                let value = if (tile_x + tile_y) % 2 == 0 { 40 } else { 235 };
                fill(
                    &mut pixelated,
                    192,
                    tile_x * 8,
                    tile_y * 8,
                    (tile_x + 1) * 8,
                    (tile_y + 1) * 8,
                    [value, value, value],
                );
            }
        }
        let detected = mosaic_mask(&pixelated, 192, 192, &MosaicConfig::default());
        assert!(detected[96 * 192 + 96] > 0);

        let flat = canvas(192, 192, [128, 128, 128]);
        assert!(
            mosaic_mask(&flat, 192, 192, &MosaicConfig::default())
                .iter()
                .all(|value| *value == 0)
        );
    }

    /// Soft 45-degree dot screen, like a scanned screentone: dots sit on a
    /// 4.2 px diamond lattice (8.4 px along rows) and fade from ink to paper
    /// between radii `core` and `edge`, both in tenths of a pixel.
    fn dot_screen(width: usize, height: usize, core: i32, edge: i32) -> Vec<u8> {
        const STEP: i32 = 42;
        let span = edge * edge - core * core;
        let mut page = vec![0_u8; width * height * 3];
        for y in 0..height {
            for x in 0..width {
                let (u, v) = (10 * x as i32 + 5, 10 * y as i32 + 5);
                let mut shade = 255_i32;
                for column in u.div_euclid(STEP)..=u.div_euclid(STEP) + 1 {
                    for row in v.div_euclid(STEP)..=v.div_euclid(STEP) + 1 {
                        if (column + row) % 2 != 0 {
                            continue;
                        }
                        let distance = (u - STEP * column).pow(2) + (v - STEP * row).pow(2);
                        shade = shade.min((distance - core * core).clamp(0, span) * 255 / span);
                    }
                }
                let offset = (y * width + x) * 3;
                page[offset..offset + 3].fill(shade as u8);
            }
        }
        page
    }

    /// A page with a dot screen on its left half and a tile mosaic on the
    /// right, one deterministic shade in `low..low + span` per tile.
    fn mosaic_beside_screen(tile: usize, tiles: usize, low: u32, span: u32) -> Vec<u8> {
        let (width, height) = (384_usize, 256_usize);
        let mut page = canvas(width, height, [255, 255, 255]);
        let screen = dot_screen(192, 256, 15, 26);
        for y in 0..256 {
            for x in 0..192 {
                let source = (y * 192 + x) * 3;
                let target = (y * width + x) * 3;
                page[target..target + 3].copy_from_slice(&screen[source..source + 3]);
            }
        }
        let mut state = 12_345_u32;
        for tile_y in 0..tiles {
            for tile_x in 0..tiles {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345) & 0x7fff_ffff;
                let shade = (low + (state >> 16) % span) as u8;
                fill(
                    &mut page,
                    width,
                    224 + tile_x * tile,
                    56 + tile_y * tile,
                    224 + (tile_x + 1) * tile,
                    56 + (tile_y + 1) * tile,
                    [shade; 3],
                );
            }
        }
        page
    }

    #[test]
    fn rejects_halftone_dot_screens() {
        for (core, edge) in [(10, 22), (12, 24), (15, 26), (18, 28)] {
            let screen = dot_screen(256, 256, core, edge);
            assert!(
                mosaic_mask(&screen, 256, 256, &MosaicConfig::default())
                    .iter()
                    .all(|value| *value == 0),
                "dot screen with core {core} and edge {edge} was taken for a mosaic"
            );
        }
    }

    #[test]
    fn keeps_pixel_mosaic_beside_halftone() {
        for (tile, tiles, low, span) in [(12, 11, 100, 60), (16, 8, 90, 100)] {
            let page = mosaic_beside_screen(tile, tiles, low, span);
            let mask = mosaic_mask(&page, 384, 256, &MosaicConfig::default());
            let middle = tile * tiles / 2;
            assert!(
                mask[(56 + middle) * 384 + 224 + middle] > 0,
                "mosaic of {tile} px tiles was not detected beside the screen"
            );
            assert!(
                (0..256).all(|y| (0..192).all(|x| mask[y * 384 + x] == 0)),
                "screen beside the mosaic of {tile} px tiles was masked"
            );
        }
    }

    /// This engine's contract: the mask is always page-sized, even when the
    /// detector bails out early (upstream returned a full-size zero image).
    #[test]
    fn mask_is_always_page_sized() {
        let tiny = canvas(5, 13, [7, 9, 11]);
        let mask = mosaic_mask(&tiny, 5, 13, &MosaicConfig::default());
        assert_eq!(mask.len(), 5 * 13);
        assert!(mask.iter().all(|value| *value == 0));

        let wide = canvas(17, 21, [7, 9, 11]);
        assert_eq!(
            mosaic_mask(&wide, 17, 21, &MosaicConfig::default()).len(),
            17 * 21
        );
    }
}
