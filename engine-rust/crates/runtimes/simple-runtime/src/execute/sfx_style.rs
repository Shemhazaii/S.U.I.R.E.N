//! Style-matched sound-effect lettering.
//!
//! Blocks the class-aware layout detector flagged `onomatopoeia` keep their
//! original look after re-typesetting: each block's lettering crop from the
//! untouched scan is read by the YuzuMarker.FontDetection export, its likeliest
//! style group is mapped onto one of Suiren's bundled lettering faces, and the
//! block's `family` is set — so a brush-written SFX comes back in a handwritten
//! face, an impact SFX in a comic display face. Editor overrides (`family`
//! already set) always win; blocks the detector skipped are left untouched.
//! Model files live in `files/models/font-style/`; without them the stage no-ops.

use std::path::Path;

use font_style::{Crop, FontStyle, family_for};
use interface_image::RawImage;
use log::{debug, info, warn};
use textline_merge::TextBlock;

/// Least group probability before we let the detection pick the face; below
/// it the page default stays (the network splits some faces across groups).
const SURE: f64 = 0.45;

/// Padding around the block's line boxes when cropping: SFX strokes usually
/// run past the OCR quads and the classifier wants full glyphs.
const PAD: i64 = 8;

pub fn match_sfx_style(img: &RawImage, blocks: &mut [TextBlock], model_dir: &Path) {
    let onnx = model_dir.join("yuzumarker-font-detection.onnx");
    let kernels = model_dir.join("kernels.json");
    if !onnx.exists() || !kernels.exists() {
        debug!("font-style: no model under {}, skipping SFX style match", model_dir.display());
        return;
    }
    let targets: Vec<usize> = blocks
        .iter()
        .enumerate()
        .filter(|(_, b)| b.onomatopoeia && !b.skip_translate && b.family.is_none())
        .map(|(i, _)| i)
        .collect();
    if targets.is_empty() {
        return;
    }
    let mut fs = match FontStyle::load(&onnx, &kernels) {
        Ok(v) => v,
        Err(e) => {
            warn!("font-style: model load failed, keeping default faces: {e}");
            return;
        }
    };

    // Crop each target block out of the untouched scan.
    let mut boxes = Vec::with_capacity(targets.len());
    for &i in &targets {
        let b = &blocks[i];
        let (mut x1, mut y1) = (i64::MAX, i64::MAX);
        let (mut x2, mut y2) = (i64::MIN, i64::MIN);
        for quad in &b.lines {
            for p in quad {
                x1 = x1.min(p.x);
                y1 = y1.min(p.y);
                x2 = x2.max(p.x);
                y2 = y2.max(p.y);
            }
        }
        let x1 = (x1 - PAD).clamp(0, img.width as i64 - 1) as u32;
        let y1 = (y1 - PAD).clamp(0, img.height as i64 - 1) as u32;
        let x2 = (x2 + PAD).clamp(0, img.width as i64 - 1) as u32;
        let y2 = (y2 + PAD).clamp(0, img.height as i64 - 1) as u32;
        boxes.push((x1, y1, x2, y2));
    }
    let crops: Vec<Vec<u8>> = boxes
        .iter()
        .map(|(x1, y1, x2, y2)| crop_rgba(img, *x1, *y1, *x2, *y2))
        .collect();

    let mut matched = 0usize;
    for (chunk_i, chunk) in crops.chunks(8).enumerate() {
        let views: Vec<Crop<'_>> = chunk
            .iter()
            .enumerate()
            .map(|(k, data)| Crop {
                data,
                width: boxes[chunk_i * 8 + k].2 - boxes[chunk_i * 8 + k].0 + 1,
                height: boxes[chunk_i * 8 + k].3 - boxes[chunk_i * 8 + k].1 + 1,
            })
            .collect();
        match fs.predict(&views) {
            Ok(results) => {
                for (k, (kernel, p)) in results.into_iter().enumerate() {
                    let i = targets[chunk_i * 8 + k];
                    if p < SURE {
                        debug!(
                            "font-style: block {i} unsure ({kernel} {p:.2}), keeping default"
                        );
                        continue;
                    }
                    if let Some((family, weight)) = family_for(&kernel) {
                        let b = &mut blocks[i];
                        b.family = Some(family.to_string());
                        b.weight = Some(weight);
                        matched += 1;
                        info!("font-style: block {i} -> {family} ({kernel} {p:.2})");
                    }
                }
            }
            Err(e) => warn!("font-style: batch {chunk_i} failed, keeping defaults: {e}"),
        }
    }
    if matched > 0 {
        info!("font-style: {matched} onomatopoeia block(s) given a matching face");
    }
}

/// Axis-aligned sub-image of an RGBA RawImage, inclusive corners.
fn crop_rgba(img: &RawImage, x1: u32, y1: u32, x2: u32, y2: u32) -> Vec<u8> {
    let (w, h) = (img.width as usize, img.height as usize);
    let step = if img.channels == 3 { 3 } else { 4 };
    let mut out = Vec::with_capacity(((x2 - x1 + 1) * (y2 - y1 + 1)) as usize * 4);
    for y in y1 as usize..=y2 as usize {
        for x in x1 as usize..=x2 as usize {
            if x < w && y < h {
                let i = (y * w + x) * step;
                if i + step <= img.data.len() {
                    if step == 4 {
                        out.extend_from_slice(&img.data[i..i + 4]);
                    } else {
                        out.extend_from_slice(&[img.data[i], img.data[i + 1], img.data[i + 2], 255]);
                    }
                } else {
                    out.extend_from_slice(&[0, 0, 0, 0]);
                }
            } else {
                out.extend_from_slice(&[0, 0, 0, 0]);
            }
        }
    }
    out
}
