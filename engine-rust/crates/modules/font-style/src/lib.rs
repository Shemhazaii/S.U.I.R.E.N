//! YuzuMarker.FontDetection as an ONNX style reader.
//!
//! A ResNet-50 classifier over 6,150 CJK fonts (upstream:
//! <https://github.com/JeffersonQin/YuzuMarker.FontDetection>, weights:
//! <https://huggingface.co/mayocream/yuzumarker-fontdetection>). The raw
//! 6,150 font softmax probabilities are summed through the `kernels.json`
//! table published beside the weights into 19 broad style groups (gothic,
//! mincho, brush, pop, ...), which is what we need: a re-typeset sound
//! effect should be lettered in a face of the *original* style, not the
//! project default. Same grouping Koharu's pipeline does; here the style
//! then maps onto Suiren's bundled lettering fonts.
//!
//! Preprocessing matches the upstream export notes (`config.json` of the
//! weights repo): crop stretched to 512x512, RGB, scaled to 0..1, no
//! normalization. Outputs: 6,162 logits — fonts softmaxed over the first
//! 6,150; the trailing direction/regression heads are ignored.

use anyhow::{Context, Result, bail, ensure};
use base_util::onnx::new_session;
use ort::{inputs, value::Tensor};
use opencv::{
    core::{Mat, MatTrait, MatTraitConst, Size},
    imgproc,
};

/// `config.FONT_COUNT`: the first outputs, one per font.
const FONTS: usize = 6150;
/// Upstream `transforms.Resize((512, 512))`: stretch, aspect ratio kept out.
const SIZE: i32 = 512;

/// One lettering crop: RGBA bytes plus extent, as `interface_image::RawImage`
/// hands them over.
pub struct Crop<'a> {
    pub data: &'a [u8],
    pub width: u32,
    pub height: u32,
}

pub struct FontStyle {
    session: ort::session::Session,
    /// The style group of each font index, from `kernels.json`.
    kernels: Vec<String>,
}

impl FontStyle {
    /// Load the exported ONNX graph and the font->style table.
    pub fn load(onnx_path: &std::path::Path, kernels_path: &std::path::Path) -> Result<Self> {
        let mut session = new_session(&[])?.commit_from_file(onnx_path)?;
        ensure!(
            !session.inputs.is_empty(),
            "font-style onnx has no inputs"
        );
        let raw = std::fs::read(kernels_path).context("read kernels.json")?;
        let kernels = parse_kernels(&raw)?;
        ensure!(
            kernels.len() == FONTS,
            "kernels.json holds {} fonts, expected {FONTS}",
            kernels.len()
        );
        Ok(Self { session, kernels })
    }

    /// Style of each crop: its likeliest style group and that group's
    /// probability, fonts summed per group.
    pub fn predict(&mut self, crops: &[Crop<'_>]) -> Result<Vec<(String, f64)>> {
        if crops.is_empty() {
            return Ok(Vec::new());
        }
        let n = crops.len();
        let mut batch = Vec::with_capacity(n * 3 * SIZE as usize * SIZE as usize);
        for c in crops {
            batch.extend(preprocess(c)?);
        }
        let arr = ndarray::Array4::from_shape_vec((n, 3, SIZE as usize, SIZE as usize), batch)
            .context("font-style: batch shape")?;
        let tensor = Tensor::from_array(arr)?;
        let input_name = self
            .session
            .inputs
            .first()
            .map(|i| i.name.clone())
            .unwrap_or_else(|| "input".to_string());
        let out = self.session.run(inputs! { input_name.as_str() => tensor })?;
        let logits = out[0]
            .try_extract_array()?
            .into_dimensionality::<ndarray::Ix2>()?;
        ensure!(
            logits.ncols() >= FONTS,
            "font-style output has {} cols, expected >= {FONTS}",
            logits.ncols()
        );
        let mut results = Vec::with_capacity(n);
        for row in logits.rows() {
            results.push(score_row(&row, &self.kernels));
        }
        Ok(results)
    }
}

/// RGBA crop -> 512x512 RGB f32 CHW plane, values 0..1 (upstream ToTensor,
/// no normalization).
fn preprocess(crop: &Crop<'_>) -> Result<Vec<f32>> {
    let (w, h) = (crop.width as i32, crop.height as i32);
    if w <= 0 || h <= 0 || crop.data.len() < (w * h * 4) as usize {
        bail!("font-style: bad crop {w}x{h} len {}", crop.data.len());
    }
    let flat = Mat::from_slice(&crop.data[..(w * h * 4) as usize])?;
    let src = flat.reshape(4, h)?;
    let mut rgb = opencv::core::Mat::default();
    imgproc::cvt_color(
        &src,
        &mut rgb,
        imgproc::COLOR_RGBA2RGB,
        0,
        opencv::core::AlgorithmHint::ALGO_HINT_DEFAULT,
    )?;
    let mut big = opencv::core::Mat::default();
    imgproc::resize(
        &rgb,
        &mut big,
        Size::new(SIZE, SIZE),
        0.0,
        0.0,
        imgproc::INTER_LINEAR,
    )?;
    let plane_len = (SIZE as usize) * (SIZE as usize);
    ensure!(
        big.is_continuous() && !big.data().is_null(),
        "font-style: resize output not contiguous"
    );
    let bytes = unsafe { std::slice::from_raw_parts(big.data(), plane_len * 3).to_vec() };
    // HWC -> CHW
    let plane = (SIZE * SIZE) as usize;
    let mut out = vec![0.0f32; plane * 3];
    for (i, &v) in bytes.iter().enumerate() {
        let c = i / plane;
        let p = i % plane;
        out[c * plane + p] = v as f32 / 255.0;
    }
    Ok(out)
}

/// Font logits -> (style group, group probability): softmax the font row,
/// then sum per group (the same reduction the weights' README describes).
fn score_row(row: &ndarray::ArrayView1<f32>, kernels: &[String]) -> (String, f64) {
    // softmax over the font logits (numerically stabilized)
    let max = row.iter().take(FONTS).copied().fold(f32::MIN, f32::max);
    let mut exps = vec![0.0f64; FONTS];
    let mut sum = 0.0f64;
    for i in 0..FONTS {
        let e = (row[i] as f64 - max as f64).exp();
        exps[i] = e;
        sum += e;
    }
    let mut acc: std::collections::HashMap<&str, f64> = Default::default();
    if sum > 0.0 {
        for (i, e) in exps.into_iter().enumerate() {
            *acc.entry(kernels[i].as_str()).or_insert(0.0) += e / sum;
        }
    }
    acc.into_iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(k, p)| (k.to_string(), p))
        .unwrap_or_else(|| ("unknown".into(), 0.0))
}

/// `kernels.json` (mayocream repo): the style group of every font index.
/// Accepts either a JSON array of group names, or an object mapping
/// `font_index -> group` / `group -> [font_indices]`.
fn parse_kernels(raw: &[u8]) -> Result<Vec<String>> {
    let v: serde_json::Value = serde_json::from_slice(raw).context("parse kernels.json")?;
    if let Some(arr) = v.as_array() {
        if arr.len() == FONTS {
            return arr
                .iter()
                .map(|x| {
                    x.as_str()
                        .map(str::to_string)
                        .or_else(|| x.as_i64().map(|i| i.to_string()))
                        .context("kernels.json: non-string entry")
                })
                .collect();
        }
    }
    if let Some(obj) = v.as_object() {
        // group -> [font indices]
        let mut out = vec![String::new(); FONTS];
        let mut filled = vec![false; FONTS];
        for (group, list) in obj {
            if let Some(list) = list.as_array() {
                for idx in list {
                    if let Some(i) = idx.as_u64() {
                        if (i as usize) < FONTS {
                            out[i as usize] = group.clone();
                            filled[i as usize] = true;
                        }
                    }
                }
            } else if let Some(i) = group.parse::<usize>().ok() {
                // "index" -> group
                if i < FONTS {
                    if let Some(g) = list.as_str() {
                        out[i] = g.to_string();
                        filled[i] = true;
                    }
                }
            }
        }
        if filled.iter().any(|f| *f) {
            out.iter_mut().for_each(|g| {
                if g.is_empty() {
                    *g = "unknown".into();
                }
            });
            return Ok(out);
        }
    }
    bail!("kernels.json: unrecognized layout");
}

/// Map a detected style group to one of Suiren's bundled lettering faces.
/// `None` keeps the page's default face. Suiren's lettering is Latin, so
/// this maps Japanese style groups to the Latin face with the same feel:
/// brush/handwriting groups to the handwritten faces, pop/decorative to the
/// comic display faces, and the workhorse gothic/serif groups to the
/// default. The editor's font dropdown can always override per block.
pub fn family_for(kernel: &str) -> Option<(&'static str, u16)> {
    Some(match kernel {
        "brush" | "gyokai" | "gyosho" | "sosho" | "kaisho" | "handwriting" => ("Kalam", 400),
        "pop" | "decorative" => ("Bangers", 400),
        "design" => ("Passion One", 400),
        "rounded" | "textbook" | "reisho" => ("Comic Neue", 400),
        _ => return None,
    })
}
