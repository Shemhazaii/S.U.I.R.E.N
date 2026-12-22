// HTTP-backed OCR provider for the MASTER text recognizer (MMOCR 1.x).
//
// The engine itself stays ONNX-only; MASTER is not ONNX-exportable, so
// recognition runs in a small Python sidecar (see tools/master-ocr).
// This crate crops each detected textline and POSTs it to the sidecar.
//
// Sidecar URL: env MASTER_OCR_URL (default http://127.0.0.1:8899/ocr)
use std::{sync::Arc, time::Duration};

use image::GenericImageView as _;
use interface_detector::textlines::Quadrilateral;
use interface_image::{ImageOp, Mask, RawImage};
use interface_model::{
    impl_model_helpers, impl_model_load_helpers, Model, ModelLoad, ModelRead, ModelWrap,
};
use interface_ocr::{Ocr, QuadrilateralInfo};
use parking_lot::Mutex;
use util::spawn_blocking;

#[derive(Default)]
pub struct MasterOcr {
    model: ModelWrap<reqwest::Client>,
}

#[async_trait::async_trait]
impl ModelLoad for MasterOcr {
    impl_model_load_helpers!(model, reqwest::Client);

    async fn reload(&self) -> anyhow::Result<ModelRead<'_, Self::T>> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()?;
        *self.model.write().await = Some(client);
        Ok(self.get_model().await.expect("loaded before"))
    }
}

impl Model for MasterOcr {
    impl_model_helpers!("ocr", "master", model);

    fn models(&self) -> std::collections::HashMap<&'static str, interface_model::ModelSource> {
        Default::default()
    }
}

#[async_trait::async_trait]
impl Ocr for MasterOcr {
    async fn unload(&self) {
        interface_model::Model::unload(self).await;
    }
    async fn detect(
        &self,
        image: &RawImage,
        areas: &[Arc<Mutex<Quadrilateral>>],
        options: interface_ocr::OcrOptions,
        img_processor: &Arc<dyn ImageOp + Send + Sync>,
    ) -> anyhow::Result<Vec<QuadrilateralInfo>> {
        let mut texts = vec![];

        let grayscale =
            spawn_blocking!(|| Ok::<_, anyhow::Error>(image.clone().to_image()?.to_luma8()))??;

        for (i, area) in areas.into_iter().enumerate() {
            let bbox = area.lock().aabb();
    // small margin: detector aabbs clip ascenders/serifs and MASTER reads
    // edge-touched glyphs worse (bench: +4px margin => CRYSTAL/KANDOR clean)
    let bbox = interface_detector::textlines::BBox { x: bbox.x - 4, y: bbox.y - 4, w: bbox.w + 8, h: bbox.h + 8 };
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

            texts.push(self.detect_patch(img, area.clone()).await?);
        }

        Ok(texts)
    }
}

impl MasterOcr {
    async fn detect_patch(
        &self,
        sliced_image: interface_image::Mask,
        area: Arc<Mutex<Quadrilateral>>,
    ) -> anyhow::Result<QuadrilateralInfo> {
        let client = self.load().await?;
        let png = {
            let img = image::DynamicImage::from(sliced_image.to_image()?);
            let mut cur = std::io::Cursor::new(Vec::new());
            img.write_to(&mut cur, image::ImageFormat::Png)?;
            cur.into_inner()
        };
        let url = std::env::var("MASTER_OCR_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:8899/ocr".to_string());
        let part = reqwest::multipart::Part::bytes(png)
            .file_name("crop.png")
            .mime_str("image/png")?;
        let form = reqwest::multipart::Form::new().part("image", part);
        let resp: serde_json::Value = client
            .post(&url)
            .multipart(form)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        let text = resp["text"].as_str().unwrap_or("").trim().to_string();
        let score = resp["score"].as_f64().unwrap_or(0.5).clamp(0.0, 1.0);
        Ok(QuadrilateralInfo {
            text,
            fg: None,
            bg: None,
            pos: area,
            prob: score,
        })
    }
}
