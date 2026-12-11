//! RF-DETR layout detector (mayocream/koharu-layout-highres, Apache-2.0).
//!
//! A comic-page *layout* model (RF-DETR Seg 2XL fine-tuned on
//! manga109-segmentation): it detects `text`, `onomatopoeia`, `bubble` and
//! `panel` as whole objects with instance masks — unlike DBNet, which only
//! finds textline pixels. We keep text + onomatopoeia as textlines (this
//! detector's quads are whole lettering blocks/lines the model reads as one
//! unit) and union their masks into the inpaint text-mask.
//!
//! ONNX contract (exported via `rfdetr==1.7.0` from the HF safetensors):
//!   input  [1, 3, 1920, 1920] f32, ImageNet-normalized (x/255 - mean)/std,
//!          stretched (NOT letterboxed) to a square — matches rfdetr predict()
//!   dets   [1, 300, 4] f32  normalized cx, cy, w, h
//!   labels [1, 300, 5] f32  RAW LOGITS, classes 0..3 (4th slot unused/bg)
//!   masks  [1, 300, 480, 480] f32 raw per-query mask logits (upsampled)

use std::{ops::Deref, sync::Arc};

use base_util::onnx::{new_session, Providers};

use interface_detector::{textlines::Quadrilateral, DefaultOptions, Detector};
use interface_image::{ImageOp, Interpolation, Mask, RawImageCow};
use interface_model::{
    impl_model_helpers, impl_model_load_helpers, Model, ModelLoad, ModelRead, ModelSource,
    ModelWrap,
};
use log::info;
use maplit::hashmap;
use ndarray::{s, stack, Array2, Axis};
use ort::{session::RunOptions, value::Tensor};
use ort_parallel::AsyncSessionPool;

const RES: u16 = 1920;
const MEANS: [f32; 3] = [0.485, 0.456, 0.406];
const STDS: [f32; 3] = [0.229, 0.224, 0.225];
/// Recommended per-class thresholds from the model card (sigmoid scores).
const TH_TEXT: f32 = 0.25;
const TH_ONO: f32 = 0.30;

pub struct RfDetrDetector {
    providers: Arc<Vec<Providers>>,
    model: ModelWrap<AsyncSessionPool>,
}

impl RfDetrDetector {
    pub fn new(providers: Arc<Vec<Providers>>) -> Self {
        RfDetrDetector {
            providers,
            model: Default::default(),
        }
    }
}

#[async_trait::async_trait]
impl ModelLoad for RfDetrDetector {
    impl_model_load_helpers!(model, AsyncSessionPool);

    async fn reload(&self) -> anyhow::Result<interface_model::ModelRead<'_, Self::T>> {
        let p = self.download_model("model", "model.onnx").await?;
        let s = AsyncSessionPool::commit_from_file(new_session(&self.providers)?, &p, 2)?;
        *self.model.write().await = Some(s);
        Ok(self.get_model().await.expect("set before"))
    }
}

impl Model for RfDetrDetector {
    impl_model_helpers!("detector", "rfdetr", model);

    fn models(&self) -> std::collections::HashMap<&'static str, ModelSource> {
        hashmap! {
            // weights derived from https://huggingface.co/mayocream/koharu-layout-highres
            // (Apache-2.0); ONNX is exported locally — publish a release URL here
            // before bundling. The engine only downloads on a cache miss.
            "model" => ModelSource {
                url: "https://huggingface.co/mayocream/koharu-layout-highres/resolve/main/model.safetensors",
                hash: "4ddd6b8f266134f5762872592d4a8c68a0363e72ef19b2ae8fe92a30c87c7f0a",
            }
        }
    }
}

#[inline]
fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

#[async_trait::async_trait]
impl Detector for RfDetrDetector {
    async fn infer(
        &self,
        img: RawImageCow<'_>,
        _: DefaultOptions,
        img_processor: &Arc<dyn ImageOp + Send + Sync>,
    ) -> anyhow::Result<(Vec<Quadrilateral>, Mask)> {
        let view = img.view();
        let (im_w, im_h) = (view.width as f32, view.height as f32);

        // stretch to square exactly like rfdetr's predict() (F.resize, no pad)
        let resized = img_processor.resize(view, RES, RES, Interpolation::Bilinear)?;
        let rview = resized.view();
        let nd = rview.as_ndarray()?; // [H, W, 3] u8
        let mut t = nd.permuted_axes([2, 0, 1]).mapv(|v| v as f32 / 255.0); // [3, H, W]
        for c in 0..3 {
            let (m, d) = (MEANS[c], STDS[c]);
            t.slice_mut(s![c, .., ..]).mapv_inplace(|v| (v - m) / d);
        }
        let batch = stack(Axis(0), &[t.view()])?;

        let session = self.load().await?;
        let session = session.deref();
        let opt = RunOptions::new()?;
        let tensor = Tensor::from_array(batch)?;
        let outputs = session
            .run_async(ort::inputs!["input" => tensor], &opt)
            .await?;

        let dets: ndarray::ArrayViewD<f32> = outputs["dets"].try_extract_array()?;
        let labels: ndarray::ArrayViewD<f32> = outputs["labels"].try_extract_array()?;
        let masks: ndarray::ArrayViewD<f32> = outputs["masks"].try_extract_array()?;
        let dets = dets.into_dimensionality::<ndarray::Ix3>()?;
        let labels = labels.into_dimensionality::<ndarray::Ix3>()?;
        let masks = masks.into_dimensionality::<ndarray::Ix4>()?;
        let dets = dets.index_axis(ndarray::Axis(0), 0); // [300, 4]
        let labels = labels.index_axis(ndarray::Axis(0), 0); // [300, 5]
        let masks = masks.index_axis(ndarray::Axis(0), 0); // [300, 480, 480]

        let mut quads = Vec::new();
        let mut acc = Array2::<u8>::zeros((480, 480));
        for i in 0..dets.shape()[0] {
            let l = labels.slice(s![i, ..]);
            // classes: 0 text, 1 onomatopoeia, 2 bubble, 3 panel; keep 0/1
            let (c_text, s_text) = (0usize, sigmoid(l[0]));
            let s_ono = sigmoid(l[1]);
            let (cls, score) = if s_ono > s_text { (1, s_ono) } else { (c_text, s_text) };
            let thr = if cls == 1 { TH_ONO } else { TH_TEXT };
            if score <= thr {
                continue;
            }
            let b = dets.slice(s![i, ..]);
            let (cx, cy, bw, bh) = (b[0], b[1], b[2], b[3]);
            let x1 = ((cx - bw / 2.0).clamp(0.0, 1.0) * im_w) as i64;
            let y1 = ((cy - bh / 2.0).clamp(0.0, 1.0) * im_h) as i64;
            let x2 = ((cx + bw / 2.0).clamp(0.0, 1.0) * im_w) as i64;
            let y2 = ((cy + bh / 2.0).clamp(0.0, 1.0) * im_h) as i64;
            if x2 <= x1 + 2 || y2 <= y1 + 2 {
                continue;
            }
            quads.push(Quadrilateral::new(
                vec![(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
                score as f64,
            ));
            // OR this query's instance mask into the text mask
            let m = masks.index_axis(ndarray::Axis(0), i); // [480, 480]
            for (y, row) in m.rows().into_iter().enumerate() {
                for (x, v) in row.iter().enumerate() {
                    if sigmoid(*v) > 0.5 {
                        acc[(y, x)] = 255;
                    }
                }
            }
        }
        info!("rfdetr: {} text/onomatopoeia regions detected", quads.len());

        let mask = img_processor.resize_mask(
            Mask::from(acc).view(),
            im_w as usize,
            im_h as usize,
            Interpolation::Nearest,
        )?;
        Ok((quads, mask))
    }
}
