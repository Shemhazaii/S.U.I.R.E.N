//! Cell-based flat-fill de-ghost (auto path only).
//!
//! Port of the proven `flat_fill_residue` pass from the old `feat/western-inpaint`
//! branch (comment in b7cee14 confirms it worked there; the code never shipped).
//! After the model pass, histogram the MASKED pixels per 64px cell (never per
//! mask component) and repaint pixels that deviate from the cell's dominant
//! colour with that colour's EXACT mean. This repairs LaMa ghost wedges,
//! underline stubs and AA bands left ON TOP OF a flat fill — exactly the
//! residue the P3 component-averaged evaluator measures as clean (a ~300px
//! ghost inside a 20k px component dilutes edge_mean under every floor;
//! measured 2026-12-24: evaluator "checked:33, no residuals" while the page
//! showed a wedge+underline at x1229 y320).
//!
//! Why per-CELL, not per-component (do not "simplify" back): `mask_boxes`
//! overlap-merge + dilation weld neighbouring balloons and the art gutters
//! between them into one component, so a whole-component dominant colour is
//! meaningless — the old shipped guard answered filled=0 at any floor while a
//! residual map showed tens of thousands of deviating px. Halftone/gradient/
//! mixed cells fall below the 60% share and stay untouched: the cell itself
//! IS the flatness guard, no separate edge guard needed — since the
//! mask-width law (aabc229: +2px grow, outlines never enter the mask) there
//! is no linework inside the mask for an edge guard to protect.
//!
//! The fill colour must be the dominant bucket's EXACT mean, not the bucket
//! centre: bucket centres are ±4 off and leave a faint halo at fill edges.

use interface_image::{Mask, RawImage};

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct DeghostStats {
    pub cells_filled: usize,
    pub filled_px: usize,
    pub cells_skipped: usize,
}

/// Grid cell size in px. 64 keeps halftone fields (Koharu tier gates measure
/// on the same scale) out of qualifying cells while covering a whole small
/// balloon interior in one cell.
const CELL: i64 = 64;
/// Cells with fewer masked px than this are specks/thin strokes — the model
/// and Telea agree on them; measuring adds noise, not safety.
const MIN_CELL_PX: usize = 64;
/// A cell is flat when this share of its masked px sit in one 8-level bucket.
const DOMINANT_SHARE: f64 = 0.6;
/// A masked px is a ghost when max-channel deviation from the fill colour
/// exceeds this (calibrated with the western-inpaint flat_fill work; the
/// Python mirror in flatfill_cells_sim.py uses the same 35).
const DEVIATION: i32 = 35;

pub fn flat_fill_residue(img: &mut RawImage, mask: &Mask) -> DeghostStats {
    let w = img.width as i64;
    let h = img.height as i64;
    let mut stats = DeghostStats::default();
    for cy in (0..h).step_by(CELL as usize) {
        for cx in (0..w).step_by(CELL as usize) {
            let ex = (cx + CELL).min(w);
            let ey = (cy + CELL).min(h);
            let mut cells: Vec<usize> = Vec::new();
            // bucket key (r>>3,g>>3,b>>3) -> (count, r_sum, g_sum, b_sum)
            let mut buckets: std::collections::HashMap<(u8, u8, u8), (u32, u32, u32, u32)> =
                std::collections::HashMap::new();
            for y in cy..ey {
                for x in cx..ex {
                    let p = (y * w + x) as usize;
                    if mask.data[p] <= 127 {
                        continue;
                    }
                    cells.push(p);
                    let (r, g, b) = (img.data[p * 3], img.data[p * 3 + 1], img.data[p * 3 + 2]);
                    let k = (r >> 3, g >> 3, b >> 3);
                    let e = buckets.entry(k).or_insert((0, 0, 0, 0));
                    e.0 += 1;
                    e.1 += r as u32;
                    e.2 += g as u32;
                    e.3 += b as u32;
                }
            }
            if cells.len() < MIN_CELL_PX {
                continue;
            }
            let (_k, agg) = buckets
                .iter()
                .max_by_key(|(_, a)| a.0)
                .expect("cells non-empty implies buckets non-empty");
            if (agg.0 as f64) < DOMINANT_SHARE * cells.len() as f64 {
                stats.cells_skipped += 1;
                continue;
            }
            // EXACT mean of the dominant bucket's own colours (integer mean,
            // matching the Python mirror) — not the bucket centre.
            let fill = [
                (agg.1 / agg.0) as u8,
                (agg.2 / agg.0) as u8,
                (agg.3 / agg.0) as u8,
            ];
            let mut hits = 0usize;
            for p in cells {
                let d = (img.data[p * 3] as i32 - fill[0] as i32)
                    .abs()
                    .max((img.data[p * 3 + 1] as i32 - fill[1] as i32).abs())
                    .max((img.data[p * 3 + 2] as i32 - fill[2] as i32).abs());
                if d > DEVIATION {
                    img.data[p * 3] = fill[0];
                    img.data[p * 3 + 1] = fill[1];
                    img.data[p * 3 + 2] = fill[2];
                    hits += 1;
                }
            }
            if hits > 0 {
                stats.cells_filled += 1;
                stats.filled_px += hits;
            }
        }
    }
    stats
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(w: u32, h: u32, at: impl Fn(u32, u32) -> (u8, u8, u8)) -> RawImage {
        let mut data = vec![0u8; (w as usize) * (h as usize) * 3];
        for y in 0..h {
            for x in 0..w {
                let p = ((y * w + x) as usize) * 3;
                let (r, g, b) = at(x, y);
                data[p] = r;
                data[p + 1] = g;
                data[p + 2] = b;
            }
        }
        RawImage { width: w as _, height: h as _, channels: 3, data }
    }

    fn mask_all(w: u32, h: u32) -> Mask {
        Mask { width: w as _, height: h as _, data: vec![255u8; (w * h) as usize] }
    }

    #[test]
    fn ghost_wedge_on_flat_gets_filled() {
        let mut img = page(128, 128, |x, y| {
            if x >= 56 && x < 80 && y >= 60 && y < 66 {
                (20, 20, 25) // dark ghost wedge + underline
            } else {
                (180, 200, 220) // flat pale-blue balloon fill
            }
        });
        let st = flat_fill_residue(&mut img, &mask_all(128, 128));
        assert!(st.filled_px >= 24 * 6 - 16, "ghost px filled, got {}", st.filled_px);
        let p = ((63 * 128 + 68) as usize) * 3;
        assert!(
            (img.data[p] as i32 - 180).abs() <= 6
                && (img.data[p + 1] as i32 - 200).abs() <= 6
                && (img.data[p + 2] as i32 - 220).abs() <= 6,
            "ghost painted to the flat fill colour"
        );
    }

    #[test]
    fn mottled_cells_stay_untouched() {
        // 50/50 two-tone cell: no bucket reaches the 60% share.
        let img0 = page(128, 128, |x, y| {
            if (x / 2 + y / 2) % 2 == 0 {
                (30, 30, 30)
            } else {
                (220, 220, 220)
            }
        });
        let mut img = img0.clone();
        let st = flat_fill_residue(&mut img, &mask_all(128, 128));
        assert_eq!(st.filled_px, 0);
        assert!(st.cells_skipped > 0);
        assert_eq!(img.data, img0.data);
    }

    #[test]
    fn unmasked_pixels_are_never_touched() {
        let mut img = page(128, 128, |x, y| {
            if x >= 56 && x < 70 && y >= 60 && y < 70 {
                (15, 15, 15)
            } else {
                (180, 200, 220)
            }
        });
        let mut m = mask_all(128, 128);
        for y in 55..75u32 {
            for x in 50..75u32 {
                m.data[(y * 128 + x) as usize] = 0; // hole over the ghost
            }
        }
        let st = flat_fill_residue(&mut img, &m);
        let p = ((64 * 128 + 62) as usize) * 3;
        assert_eq!((img.data[p], img.data[p + 1], img.data[p + 2]), (15, 15, 15));
        let _ = st;
    }
}
