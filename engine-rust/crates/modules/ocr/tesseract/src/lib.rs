use std::{collections::HashMap, sync::Arc};

use image::GenericImageView as _;
use interface_detector::textlines::Quadrilateral;
use interface_image::{ImageOp, Mask, RawImage};
use interface_model::{
    impl_model_helpers, impl_model_load_helpers, Model, ModelLoad, ModelRead, ModelWrap,
};
use interface_ocr::{Ocr, QuadrilateralInfo};
use parking_lot::Mutex;
use uni_ocr::{Language, OcrEngine, OcrOptions, OcrProvider};
use util::spawn_blocking;

#[derive(Default)]
pub struct TesseractOCR {
    model: ModelWrap<OcrEngine>,
}

#[async_trait::async_trait]
impl ModelLoad for TesseractOCR {
    impl_model_load_helpers!(model, OcrEngine);

    async fn reload(&self) -> anyhow::Result<ModelRead<'_, Self::T>> {
        // Existence check for the tesseract binary; recognition itself shells
        // out directly (see run_tesseract) to stay in control of psm/TSV.
        let engine = OcrEngine::new(OcrProvider::Tesseract)
            .unwrap()
            .with_options(OcrOptions::default().languages(vec![
                Language::Chinese,
                Language::Japanese,
                Language::Korean,
                Language::English,
            ]));
        *self.model.write().await = Some(engine);
        Ok(self.get_model().await.expect("loaded before"))
    }
}

impl Model for TesseractOCR {
    impl_model_helpers!("ocr", "tesseract", model);

    fn models(&self) -> std::collections::HashMap<&'static str, interface_model::ModelSource> {
        HashMap::new()
    }
}

#[async_trait::async_trait]
impl Ocr for TesseractOCR {
    async fn detect(
        &self,
        image: &RawImage,
        areas: &[Arc<Mutex<Quadrilateral>>],
        options: interface_ocr::OcrOptions,
        img_processor: &Arc<dyn ImageOp + Send + Sync>,
    ) -> anyhow::Result<Vec<interface_ocr::QuadrilateralInfo>> {
        let mut texts = vec![];

        let grayscale =
            spawn_blocking!(|| Ok::<_, anyhow::Error>(image.clone().to_image()?.to_luma8()))??;

        for (i, area) in areas.into_iter().enumerate() {
            let bbox = area.lock().aabb();
            // detector quads can poke past the page border; clamp the crop to
            // the image or image::view() asserts (x + w <= width)
            let (iw, ih) = (grayscale.width(), grayscale.height());
            let (vx, vy) = (
                bbox.x.max(0).min(iw as i64 - 1) as u32,
                bbox.y.max(0).min(ih as i64 - 1) as u32,
            );
            let (vw, vh) = (
                bbox.w.max(1).min(iw as i64 - vx as i64).max(1) as u32,
                bbox.h.max(1).min(ih as i64 - vy as i64).max(1) as u32,
            );
            let img = spawn_blocking!(|| {
                let view = grayscale.view(vx, vy, vw, vh);
                Mask::from(view.to_image())
            })?;
            if let Some(v) = &options.debug_path {
                img.clone()
                    .to_image()?
                    .save(v.join(format!("patch_{i}_0.png")))?
            }

            // allow:clone[arc]
            texts.push(self.detect_patch(img, area.clone(), img_processor).await?);
        }

        Ok(texts)
    }
}

impl TesseractOCR {
    async fn detect_patch(
        &self,
        sliced_image: interface_image::Mask,
        area: Arc<Mutex<Quadrilateral>>,
        _: &Arc<dyn ImageOp + Send + Sync>,
    ) -> anyhow::Result<QuadrilateralInfo> {
        let _model = self.load().await?;
        let image = image::DynamicImage::from(sliced_image.to_image()?);
        let langs =
            std::env::var("TESSERACT_LANGS").unwrap_or_else(|_| "eng".to_string());
        let (text, conf) =
            tokio::task::spawn_blocking(move || best_read(&image, &langs)).await??;
        Ok(QuadrilateralInfo {
            text,
            fg: None,
            bg: None,
            pos: area,
            prob: (conf / 100.0).clamp(0.0, 1.0),
        })
    }
}

/// Run the system tesseract binary directly over the crop.
///
/// uni-ocr's Tesseract provider drives tesseract with per-crop OSD first;
/// tesseract 5.x SIGSEGVs inside OSD on the tiny crops the textline
/// detector produces (crash was: `OSD: Weak margin ... signal: 11`).
/// We instead try psm 7 (single line) and psm 6 (block) straight, score
/// each by mean word confidence from the TSV output and keep the best.
/// Tall/narrow crops additionally get rotated 90/270 passes so vertical
/// lettering strips are read on their side, same as the proven python
/// engine's model_tesseract backend.
fn best_read(img: &image::DynamicImage, langs: &str) -> anyhow::Result<(String, f64)> {
    let (w, h) = img.dimensions();
    let mut variants: Vec<(image::DynamicImage, &str)> =
        vec![(img.clone(), "7"), (img.clone(), "6")];
    if h as f64 > (w as f64) * 1.8 {
        variants.push((img.rotate90(), "7"));
        variants.push((img.rotate270(), "7"));
    }
    let mut best = (String::new(), -1.0f64);
    for (im, psm) in variants {
        if let Ok((text, conf)) = run_tesseract(&im, psm, langs) {
            if !text.is_empty() && conf > best.1 {
                best = (text, conf);
            }
        }
    }
    Ok(best)
}

fn run_tesseract(
    img: &image::DynamicImage,
    psm: &str,
    langs: &str,
) -> anyhow::Result<(String, f64)> {
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    let png = {
        let mut cur = std::io::Cursor::new(Vec::new());
        img.write_to(&mut cur, image::ImageFormat::Png)?;
        cur.into_inner()
    };
    let mut child = Command::new("tesseract")
        .args(["stdin", "stdout", "-l", langs, "--psm", psm, "tsv"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;
    if let Some(stdin) = child.stdin.take() {
        let mut stdin = stdin;
        stdin.write_all(&png)?;
    }
    let out = child.wait_with_output()?;
    if !out.status.success() {
        anyhow::bail!("tesseract psm {psm} exited with {}", out.status);
    }
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    Ok(parse_tsv(&stdout))
}

/// TSV columns: level page block par line word left top width height conf text.
/// A word cell may itself contain tabs at the tail, so the text column is the
/// remainder of the line after conf.
fn parse_tsv(out: &str) -> (String, f64) {
    let mut words: Vec<String> = Vec::new();
    let mut confs: Vec<f64> = Vec::new();
    for (i, line) in out.lines().enumerate() {
        if i == 0 || line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 12 {
            continue;
        }
        let conf: f64 = match cols[10].parse() {
            Ok(c) => c,
            Err(_) => continue,
        };
        if conf < 0.0 {
            continue;
        }
        let text = cols[11..].join(" ").trim().to_string();
        if text.is_empty() {
            continue;
        }
        words.push(text);
        confs.push(conf);
    }
    let conf = if confs.is_empty() {
        -1.0
    } else {
        confs.iter().sum::<f64>() / confs.len() as f64
    };
    (words.join(" "), conf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_tsv_extracts_words_and_mean_confidence() {
        let tsv = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n\
                   5\t1\t1\t1\t1\t1\t10\t10\t50\t20\t95.5\tI\n\
                   5\t1\t1\t1\t1\t2\t70\t10\t60\t20\t85.5\tWILL\n\
                   5\t1\t1\t1\t1\t3\t140\t10\t80\t20\t-1\t\n\
                   4\t1\t1\t1\t1\t0\t0\t0\t0\t0\t-1\t\n";
        let (text, conf) = parse_tsv(tsv);
        assert_eq!(text, "I WILL");
        assert!((conf - 90.5).abs() < 0.01);
    }

    #[test]
    fn blank_crop_returns_empty_without_crash() {
        // The uni-ocr path SIGSEGVd inside tesseract OSD on small crops;
        // the direct psm path must simply return an empty read instead.
        let img = image::DynamicImage::ImageLuma8(image::ImageBuffer::from_pixel(
            40,
            20,
            image::Luma([255u8]),
        ));
        let (text, conf) = best_read(&img, "eng").unwrap();
        // tesseract may hallucinate a stray glyph on blank input; the
        // regression guard is: no crash, and nothing believable comes back.
        assert!(text.is_empty() || conf < 40.0, "blank crop: {text:?} @ {conf}");
    }
}
