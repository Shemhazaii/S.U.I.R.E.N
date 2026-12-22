// Baberu OCR (https://huggingface.co/genshiai-daichi/baberu-ocr, Apache-2.0)
// Japanese-manga recognizer run from the repo's official ONNX graphs:
//   vision_fp16.onnx            DINOv2 encoder: pixel_values -> vision_embeds
//   decoder_prefill_int8.onnx   KV prefill: vision_embeds + input_ids -> logits + past_*
//   decoder_step_int8.onnx      one step: input_ids + position_ids + past_k/v0..5 -> logits + past_*
// The decode replicates the published onnx_infer.py host loop exactly:
// greedy argmax with repetition_penalty 1.2 and run caps (12 consecutive
// content ids, 16 consecutive symbols such as ー), char-level vocab
// (ids 0..3 = <pad>/<bos>/<eos>/<unk>, id>=4 -> charset[id-4]).
// Models download lazily on first use (engine cache), nothing is bundled.
use std::{ops::Deref, sync::Arc};

use base_util::onnx::{commit_gpu_then_cpu, new_session, Providers};
use image::GenericImageView;
use interface_detector::textlines::Quadrilateral;
use interface_image::ImageOp;
use interface_model::{
    impl_model_helpers, impl_model_load_helpers, Model, ModelLoad, ModelRead, ModelSource,
    ModelWrap,
};
use interface_ocr::{Ocr, OcrOptions, QuadrilateralInfo};
use maplit::hashmap;
use ndarray::{Array2, Axis};
use ort::{inputs, session::RunOptions, value::Tensor};
// allow:unused-cycle
use interface_image::RawImage;
use ort_parallel::AsyncSessionPool;
use parking_lot::Mutex;
use util::spawn_blocking;

const SIDE: u16 = 224;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];
const BOS: i64 = 1;
const EOS: i64 = 2;
const MAX_NEW_TOKENS: usize = 256;
const REPETITION_PENALTY: f32 = 1.2;
const MAX_CONTENT_RUN: usize = 12;
const MAX_SYMBOL_RUN: usize = 16;
const PRESENT_NAMES: [&str; 12] = [
    "present_k0", "present_k1", "present_k2", "present_k3", "present_k4", "present_k5",
    "present_v0", "present_v1", "present_v2", "present_v3", "present_v4", "present_v5",
];

struct Vocab {
    charset: Vec<String>,
    content_ids: Vec<bool>,
}

impl Vocab {
    fn load(path: &str) -> anyhow::Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let charset: Vec<String> = serde_json_from(&raw)?;
        let content_ids = charset
            .iter()
            .map(|s| {
                let mut it = s.chars();
                match (it.next(), it.next()) {
                    (Some(c), None) => {
                        !matches!(c, 'ー' | 'ｰ' | '〜' | '~')
                            && (c.is_alphabetic() || c.is_numeric())
                    }
                    _ => false,
                }
            })
            .collect();
        Ok(Self { charset, content_ids })
    }
    fn charset_len(&self) -> usize {
        self.charset.len()
    }
    fn is_content(&self, id: usize) -> bool {
        self.content_ids.get(id).copied().unwrap_or(false)
    }
    fn decode(&self, toks: &[i64]) -> String {
        toks.iter()
            .filter_map(|&t| {
                let i = t as usize;
                i.checked_sub(4).and_then(|j| self.charset.get(j))
                    .map(|s| s.as_str())
            })
            .collect()
    }
}

fn serde_json_from(raw: &str) -> anyhow::Result<Vec<String>> {
    Ok(serde_json::from_str(raw)?)
}

pub struct BaberuModels {
    vis: AsyncSessionPool,
    pre: AsyncSessionPool,
    stp: AsyncSessionPool,
    vocab: Vocab,
}

pub struct BaberuOCR {
    models: ModelWrap<BaberuModels>,
    providers: Arc<Vec<Providers>>,
}

impl BaberuOCR {
    pub fn new(providers: Arc<Vec<Providers>>) -> Self {
        Self {
            models: Default::default(),
            providers,
        }
    }
}

#[async_trait::async_trait]
impl ModelLoad for BaberuOCR {
    impl_model_load_helpers!(models, BaberuModels);

    async fn reload(&self) -> anyhow::Result<ModelRead<'_, Self::T>> {
        let vis = self.download_model("vision", "vision_fp16.onnx").await?;
        let pre = self.download_model("prefill", "decoder_prefill_int8.onnx").await?;
        let stp = self.download_model("step", "decoder_step_int8.onnx").await?;
        let voc = self.download_model("vocab", "vocab.json").await?;

        let mk = |p: std::path::PathBuf| -> anyhow::Result<AsyncSessionPool> {
            Ok(commit_gpu_then_cpu(&self.providers, &p, |prov| {
                AsyncSessionPool::commit_from_file(new_session(prov)?, &p, 2).map_err(anyhow::Error::from)
            })?)
        };
        let models = BaberuModels {
            vis: mk(vis)?,
            pre: mk(pre)?,
            stp: mk(stp)?,
            vocab: Vocab::load(&voc.to_string_lossy())?,
        };
        *self.models.write().await = Some(models);
        Ok(ModelRead::new(self.models.read().await))
    }
}

#[async_trait::async_trait]
impl Model for BaberuOCR {
    impl_model_helpers!("ocr", "baberu", models);

    fn models(&self) -> std::collections::HashMap<&'static str, ModelSource> {
        hashmap! {
            "vision" => ModelSource { url: "https://huggingface.co/genshiai-daichi/baberu-ocr/resolve/main/onnx/vision_fp16.onnx", hash: "12dd22685ea75c0da3166be9dc3c2622a21d99a9919320d9192702f388e55e5c" },
            "prefill" => ModelSource { url: "https://huggingface.co/genshiai-daichi/baberu-ocr/resolve/main/onnx/decoder_prefill_int8.onnx", hash: "187a59cb61d3870f1f97c9eb027eb34ff19d023fba801cda113a13870be0b724" },
            "step" => ModelSource { url: "https://huggingface.co/genshiai-daichi/baberu-ocr/resolve/main/onnx/decoder_step_int8.onnx", hash: "46640b0b3db77f0f0eef660bbe5dc9126a5e0fb49eb2786b2edba7b0371d9769" },
            "vocab" => ModelSource { url: "https://huggingface.co/genshiai-daichi/baberu-ocr/resolve/main/tokenizer/vocab.json", hash: "681de4eb83154a397af49e2ddae4705041b12a22e16fe00860b829e889e5f47c" },
        }
    }
}

impl BaberuOCR {
    async fn detect_patch(
        &self,
        image: interface_image::RawImage,
        area: Arc<Mutex<Quadrilateral>>,
        img_processor: &Arc<dyn ImageOp + Send + Sync>,
    ) -> anyhow::Result<QuadrilateralInfo> {
        let models = self.load().await?;
        let models = models.deref();

        // resize whole crop to 224x224 + ImageNet normalize (DINOv2 preprocessor)
        let view = image.view();
        let resized = img_processor.resize(view, SIDE, SIDE, interface_image::Interpolation::Bilinear)?;
        let batch = spawn_blocking!(move || {
            let nd = resized.as_ndarray()?; // [H, W, 3] u8
            let mut t = nd.permuted_axes([2, 0, 1]).mapv(|v| v as f32 / 255.0); // [3, H, W]
            for c in 0..3 {
                t.slice_mut(ndarray::s![c, .., ..])
                    .mapv_inplace(|v| (v - MEAN[c]) / STD[c]);
            }
            Ok::<_, anyhow::Error>(ndarray::stack(Axis(0), &[t.view()])?) // [1, 3, 224, 224]
        })??;
        let t = Tensor::from_array(batch)?;

        let opt = RunOptions::new()?;
        let vis_out = models.vis.run_async(inputs! { "pixel_values" => t }, &opt).await?;

        let mut pf_out = models
            .pre
            .run_async(
                inputs! {
                    "vision_embeds" => &vis_out[0],
                    "input_ids" => Tensor::from_array(Array2::from_elem((1, 1), BOS))?,
                },
                &opt,
            )
            .await?;

        let pf_logits = pf_out["logits"].try_extract_array::<f32>()?;
        let mut pos = pf_logits.shape()[1] as i64; // vision_embeds tokens + bos
        let mut logits = pf_logits.slice(ndarray::s![0, -1, ..]).to_owned();
        drop(pf_logits);
        // take the KV cache out as owned values so `prev` outputs don't borrow
        // the next iteration's inputs
        let mut present: Vec<ort::value::DynValue> = PRESENT_NAMES
            .iter()
            .map(|n| pf_out.remove(*n).ok_or_else(|| anyhow::anyhow!("prefill missing {n}")))
            .collect::<anyhow::Result<_>>()?;
        drop(pf_out);

        let mut toks: Vec<i64> = vec![];
        let mut seq = vec![BOS];

        while toks.len() < MAX_NEW_TOKENS {
            // repetition penalty over every token emitted so far
            for &tid in &seq {
                let idx = tid as usize;
                if idx >= logits.len() {
                    continue;
                }
                let s = logits[idx];
                logits[idx] = if s < 0.0 { s * REPETITION_PENALTY } else { s / REPETITION_PENALTY };
            }
            // run caps: the published decode forbids >12 identical content ids or
            // >16 identical symbol ids in a row by masking the argmax
            let last = *toks.last().unwrap_or(&0);
            let cap = if last >= 4 && models.vocab.is_content((last - 4) as usize) {
                MAX_CONTENT_RUN
            } else if last > 3 {
                MAX_SYMBOL_RUN
            } else {
                0
            };
            if cap > 0 {
                let mut run = 0usize;
                for &t2 in toks.iter().rev() {
                    if t2 == last {
                        run += 1;
                    } else {
                        break;
                    }
                }
                if run >= cap {
                    logits[last as usize] = f32::NEG_INFINITY;
                }
            }
            let nxt = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as i64)
                .unwrap_or(EOS);
            if nxt == EOS {
                break;
            }
            toks.push(nxt);
            seq.push(nxt);

            let mut next = models
                .stp
                .run_async(
                    inputs! {
                        "input_ids" => Tensor::from_array(Array2::from_elem((1, 1), nxt))?,
                        "position_ids" => Tensor::from_array(Array2::from_elem((1, 1), pos))?,
                        "past_k0" => &present[0], "past_k1" => &present[1], "past_k2" => &present[2],
                        "past_k3" => &present[3], "past_k4" => &present[4], "past_k5" => &present[5],
                        "past_v0" => &present[6], "past_v1" => &present[7], "past_v2" => &present[8],
                        "past_v3" => &present[9], "past_v4" => &present[10], "past_v5" => &present[11],
                    },
                    &opt,
                )
                .await?;
            let lg = next["logits"].try_extract_array::<f32>()?;
            let owned = lg.slice(ndarray::s![0, -1, ..]).to_owned();
            drop(lg);
            let mut p2 = Vec::with_capacity(12);
            for n in PRESENT_NAMES {
                p2.push(
                    next.remove(n)
                        .ok_or_else(|| anyhow::anyhow!("step missing {n}"))?,
                );
            }
            // outputs borrow the fed KV; release them before swapping the cache
            drop(next);
            present = p2;
            logits = owned;
            pos += 1;
        }

        let text = models.vocab.decode(&toks);
        Ok(QuadrilateralInfo {
            text,
            fg: None,
            bg: None,
            pos: area,
            prob: 1.0,
        })
    }
}

#[async_trait::async_trait]
impl Ocr for BaberuOCR {
    async fn unload(&self) {
        interface_model::Model::unload(self).await;
    }
    async fn detect(
        &self,
        image: &interface_image::RawImage,
        areas: &[Arc<Mutex<Quadrilateral>>],
        options: OcrOptions,
        img_processor: &Arc<dyn ImageOp + Send + Sync>,
    ) -> anyhow::Result<Vec<QuadrilateralInfo>> {
        let mut texts = vec![];
        let rgb = spawn_blocking!(|| Ok::<_, anyhow::Error>(image.clone().to_image()?.to_rgb8()))??;

        for (i, area) in areas.iter().enumerate() {
            let bbox = area.lock().aabb();
            // clamp crop to the page or image::view() asserts
            let (iw, ih) = (rgb.width(), rgb.height());
            let (vx, vy) = (
                bbox.x.max(0).min(iw as i64 - 1) as u32,
                bbox.y.max(0).min(ih as i64 - 1) as u32,
            );
            let (vw, vh) = (
                bbox.w.max(1).min(iw as i64 - vx as i64).max(1) as u32,
                bbox.h.max(1).min(ih as i64 - vy as i64).max(1) as u32,
            );
            let arr = spawn_blocking!(|| {
                let view = rgb.view(vx, vy, vw, vh);
                let img = view.to_image();
                Ok::<_, anyhow::Error>(ndarray::Array3::from_shape_vec(
                    (img.height() as usize, img.width() as usize, 3),
                    img.into_raw(),
                )?)
            })??;
            let img = RawImage::from(arr);
            if let Some(v) = &options.debug_path {
                img.clone().to_image()?.save(v.join(format!("patch_{i}_0.png")))?;
            }
            texts.push(self.detect_patch(img, area.clone(), img_processor).await?);
        }
        Ok(texts)
    }
}
