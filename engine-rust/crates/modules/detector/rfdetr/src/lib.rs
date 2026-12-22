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
//!   input  [1, 3, RES, RES] f32, ImageNet-normalized (x/255 - mean)/std,
//!          stretched (NOT letterboxed) to a square — matches rfdetr predict()
//!   dets   [1, 300, 4] f32  normalized cx, cy, w, h
//!   labels [1, 300, 5] f32  RAW LOGITS, classes 0..3 (4th slot unused/bg)
//!   masks  [1, 300, RES/4, RES/4] f32 raw per-query mask logits (upsampled)
//!
//! Two resolutions are wired: 1152 (CPU, always available) and 1920 via the
//! TensorRT fp16 EP (measured on an RTX 5060 8 GB: 0.2 s/page vs 4 s, peak
//! 2.7 GB VRAM, strictly tighter masks and +2 more onomatopoeia found on a
//! busy page). The CUDA EP cannot run 1920: ONNX decomposes SDPA into QK^T
//! matmuls whose activation buffer is 15.8 GB. TRT fuses the attention, so
//! 1920 fits. Load order: TRT fp16 @1920 when the provider libs + model are
//! present, otherwise CPU @1152. Set SUIREN_RFDETR_TRT=0 to force CPU.

use std::{
    ops::Deref,
    sync::{
        atomic::{AtomicU16, Ordering},
        Arc,
    },
};

use base_util::{
    onnx::{new_session, new_trt_fp16_session, Providers},
    project::root_path,
};

use interface_detector::{textlines::Quadrilateral, DefaultOptions, Detection, Detector};
use interface_image::{ImageOp, Interpolation, Mask, RawImageCow};
use interface_model::{
    impl_model_helpers, impl_model_load_helpers, Model, ModelLoad, ModelRead, ModelSource,
    ModelWrap,
};
use log::{info, warn};
use maplit::hashmap;
use ndarray::{s, stack, Array2, Axis};
use ort::{session::RunOptions, value::Tensor};
use ort_parallel::AsyncSessionPool;

/// CPU session resolution — always available (unfused-attention ONNX safe).
const RES_CPU: u16 = 1152;
/// TensorRT fp16 session resolution (needs the TRT EP + 1920 export).
const RES_TRT: u16 = 1920;
const MEANS: [f32; 3] = [0.485, 0.456, 0.406];
const STDS: [f32; 3] = [0.229, 0.224, 0.225];
/// Recommended per-class thresholds from the model card (sigmoid scores).
const TH_TEXT: f32 = 0.25;
const TH_ONO: f32 = 0.30;
/// Acceptance for the `bubble` class whose instance mask feeds the editor's
/// balloon outlines. Higher than text/ono on purpose: a stray whole-page or
/// body-shaped "bubble" is worse than no outline (the renderer falls back to
/// the light-region heuristic for that block).
const TH_BUBBLE: f32 = 0.40;
/// Acceptance for the `panel` class; instance masks feed the place-aware
/// cleanup cascade (rings clip inside a panel, windows never cross one).
const TH_PANEL: f32 = 0.40;

pub struct RfDetrDetector {
    providers: Arc<Vec<Providers>>,
    model: ModelWrap<AsyncSessionPool>,
    /// Resolution of the currently loaded session (input square + mask grid).
    res: AtomicU16,
}

impl RfDetrDetector {
    pub fn new(providers: Arc<Vec<Providers>>) -> Self {
        RfDetrDetector {
            providers,
            model: Default::default(),
            res: AtomicU16::new(RES_CPU),
        }
    }
}

#[async_trait::async_trait]
impl ModelLoad for RfDetrDetector {
    impl_model_load_helpers!(model, AsyncSessionPool);

    async fn reload(&self) -> anyhow::Result<interface_model::ModelRead<'_, Self::T>> {
        // Prefer the 1920px TensorRT fp16 session: ~20x faster than the CPU
        // session and measurably better (strictly tighter text masks, more
        // onomatopoeia found). The TRT builder is created BEFORE downloading
        // the 176 MB export so machines without the TRT provider libs (e.g.
        // the Windows build) never fetch it. The pool holds ONE session: a
        // TRT execution context pins ~2.7 GB VRAM, two would starve the
        // translator. Set SUIREN_RFDETR_TRT=0 to force the CPU session.
        if !std::env::var("SUIREN_RFDETR_TRT").is_ok_and(|v| v.eq_ignore_ascii_case("0")) {
            let cache = root_path().join("models").join("cache").join("trt");
            // Probe the EP first (a SessionBuilder is not Send, so it must
            // not be held across the download await; the probe's builder is
            // dropped immediately).
            if new_trt_fp16_session(&cache).is_ok() {
                match self.download_model("model_trt", "model_1920.onnx").await {
                    Ok(p) => {
                        std::fs::create_dir_all(&cache).ok();
                        // First run builds the TRT engine for this GPU (~2-3
                        // min, logged by TRT itself); afterwards ORT just
                        // deserializes the cached engine (~2 s).
                        let built = (|| -> anyhow::Result<AsyncSessionPool> {
                            Ok(AsyncSessionPool::commit_from_file(new_trt_fp16_session(&cache)?, &p, 1)?)
                        })();
                        match built {
                            Ok(s) => {
                                self.res.store(RES_TRT, Ordering::Relaxed);
                                info!(
                                    "rfdetr: TensorRT fp16 session @{}px (engine cache {})",
                                    RES_TRT,
                                    cache.display()
                                );
                                *self.model.write().await = Some(s);
                                return Ok(self.get_model().await.expect("set before"));
                            }
                            Err(e) => {
                                warn!("rfdetr: TRT engine build failed ({e:#}); falling back to CPU @{}px", RES_CPU)
                            }
                        }
                    }
                    Err(e) => {
                        warn!("rfdetr: {}px model unavailable ({e:#}); falling back to CPU @{}px", RES_TRT, RES_CPU)
                    }
                }
            } else {
                info!("rfdetr: TensorRT EP unavailable; using CPU @{}px", RES_CPU)
            }
        }
        let p = self.download_model("model", "model.onnx").await?;
        // CPU session on purpose at 1152. Without the TRT EP the exported
        // graph decomposes SDPA into QK^T matmuls: ~6 GB VRAM at 1152 and
        // a 15.8 GB activation buffer at 1920 (measured 2026-12-13, 8 GB
        // card) — CUDA is not an option for either ONNX resolution here.
        // 1920 accuracy requires TRT's fused attention (see module docs).
        let s = AsyncSessionPool::commit_from_file(new_session(&[])?, &p, 2)
            .map_err(|e| anyhow::anyhow!(
                "rfdetr: GPU (TensorRT) session unavailable AND the CPU fallback model is unusable ({e:#}). \
                 RF-DETR on this machine requires the TensorRT runtime pack; check the TRT log lines above. \
                 Alternatively pick DBNet as the detector in Settings."
            ))?;
        self.res.store(RES_CPU, Ordering::Relaxed);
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
                hash: "03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255",
            },
            // 1920px ONNX export of the same weights (see
            // ~/Projects/koharu-layout/onnx), published as a release asset.
            // Feeds the TensorRT fp16 path only.
            "model_trt" => ModelSource {
                url: "https://github.com/Shemhazaii/S.U.I.R.E.N/releases/download/layout-onnx-1/rfdetr-seg-2xlarge-1920.onnx",
                hash: "4ddd6b8f266134f5762872592d4a8c68a0363e72ef19b2ae8fe92a30c87c7f0a",
            },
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
        opts: DefaultOptions,
        img_processor: &Arc<dyn ImageOp + Send + Sync>,
    ) -> anyhow::Result<Detection> {
        let view = img.view();
        let (im_w, im_h) = (view.width as f32, view.height as f32);
        // Load FIRST: the first load is what picks TRT/CPU and stores `res`.
        let session = self.load().await?;
        let session = session.deref();
        let res = self.res.load(Ordering::Relaxed);

        // stretch to square exactly like rfdetr's predict() (F.resize, no pad)
        let resized = img_processor.resize(view, res, res, Interpolation::Bilinear)?;
        let rview = resized.view();
        let nd = rview.as_ndarray()?; // [H, W, 3] u8
        let mut t = nd.permuted_axes([2, 0, 1]).mapv(|v| v as f32 / 255.0); // [3, H, W]
        for c in 0..3 {
            let (m, d) = (MEANS[c], STDS[c]);
            t.slice_mut(s![c, .., ..]).mapv_inplace(|v| (v - m) / d);
        }
        let batch = stack(Axis(0), &[t.view()])?;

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
        let masks = masks.index_axis(ndarray::Axis(0), 0); // [300, 288, 288]

        let mut quads = Vec::new();
        // Koharu-style onomatopoeia controls: class gate + own threshold
        let th_ono = if opts.onomatopoeia_threshold > 0.0 {
            opts.onomatopoeia_threshold as f32
        } else {
            TH_ONO
        };
        let (mh, mw) = (masks.shape()[1], masks.shape()[2]); // 288 at res=1152
        let mut acc = Array2::<u8>::zeros((mh, mw));
        let mut bubble_acc = Array2::<u8>::zeros((mh, mw));
        // Per-query bubble masks kept separately: touching/overlapping
        // balloons must stay separate objects downstream.
        let mut bubble_insts: Vec<Array2<u8>> = Vec::new();
        let mut panel_insts: Vec<Array2<u8>> = Vec::new();
        let mut ono_acc = Array2::<u8>::zeros((mh, mw));
        for i in 0..dets.shape()[0] {
            let l = labels.slice(s![i, ..]);
            // classes: 0 text, 1 onomatopoeia, 2 bubble, 3 panel; keep 0/1 as
            // textlines. The `bubble` class mask is unioned into bubble_acc for
            // the editor's balloon outlines (Koharu-style: bubble is a
            // first-class object, not reconstructed from white regions).
            let s_text = sigmoid(l[0]);
            let s_ono = sigmoid(l[1]);
            if sigmoid(l[2]) > TH_BUBBLE {
                let bm = masks.index_axis(ndarray::Axis(0), i);
                let mut inst = Array2::<u8>::zeros((mh, mw));
                for (y, row) in bm.rows().into_iter().enumerate() {
                    for (x, v) in row.iter().enumerate() {
                        if sigmoid(*v) > 0.5 {
                            bubble_acc[(y, x)] = 255;
                            inst[(y, x)] = 255;
                        }
                    }
                }
                bubble_insts.push(inst);
            }
            if sigmoid(l[3]) > TH_PANEL {
                let pm = masks.index_axis(ndarray::Axis(0), i);
                let mut inst = Array2::<u8>::zeros((mh, mw));
                for (y, row) in pm.rows().into_iter().enumerate() {
                    for (x, v) in row.iter().enumerate() {
                        if sigmoid(*v) > 0.5 {
                            inst[(y, x)] = 255;
                        }
                    }
                }
                panel_insts.push(inst);
            }
            // The `onomatopoeia` setting gates only textline CLASSIFICATION
            // (which threshold the query is judged by). The SFX mask — the
            // source of the per-block `onomatopoeia` flag that the editor
            // uses to skip balloon outlines on lettering — is built
            // unconditionally, so SFX stays identifiable even with the SFX
            // styling pipeline switched off.
            let is_ono = s_ono > s_text && s_ono > th_ono;
            let (cls, score) = if opts.onomatopoeia && is_ono {
                (1usize, s_ono)
            } else {
                (0usize, s_text)
            };
            let thr = if cls == 1 { th_ono } else { TH_TEXT };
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
            if is_ono {
                // The onomatopoeia mask marks whole lettering regions rather
                // than glyph strokes: at mask resolution the strokes are
                // barely a pixel wide, so per-block pixel coverage would never
                // trigger. A filled box is what "this block is SFX" means.
                let (bx1, by1) = (
                    (x1 as f64 * mw as f64 / im_w as f64) as usize,
                    (y1 as f64 * mh as f64 / im_h as f64) as usize,
                );
                let (bx2, by2) = (
                    ((x2 as f64 * mw as f64 / im_w as f64) as usize).min(mw - 1),
                    ((y2 as f64 * mh as f64 / im_h as f64) as usize).min(mh - 1),
                );
                for y in by1..=by2 {
                    for x in bx1..=bx2 {
                        ono_acc[(y, x)] = 255;
                    }
                }
            }
        }
        // Same-block fragment suppression: RF-DETR queries frequently emit
        // duplicates of one lettering region (observed on job 939ea672 p8: a
        // single 2-column SFX cluster produced 3 quads — right column, the
        // union, left column — each OCR'd differently, yielding 3 text
        // blocks). Drop any quad whose area is >=NESTED contained inside a
        // higher-scoring quad; same semantics as textline-merge's
        // FRAGMENT_NESTED. SUIREN_RFDETR_NESTED=0 disables.
        let nested: f64 = std::env::var("SUIREN_RFDETR_NESTED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.8);
        let cover: f64 = std::env::var("SUIREN_RFDETR_COVER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.6);
        if (nested > 0.0 || cover > 0.0) && quads.len() > 1 {
            let rects: Vec<(i64, i64, i64, i64, f64)> = quads
                .iter()
                .map(|q| {
                    let (x1, y1, x2, y2) = q.xyxy();
                    (x1, y1, x2, y2, q.score())
                })
                .collect();
            let mut keep = vec![true; rects.len()];
            for j in 0..rects.len() {
                let aj = ((rects[j].2 - rects[j].0) * (rects[j].3 - rects[j].1)) as f64;
                if aj <= 0.0 {
                    keep[j] = false;
                    continue;
                }
                let mut dropped = false;
                for i in 0..rects.len() {
                    if i == j || !(rects[i].4 > rects[j].4) {
                        continue;
                    }
                    let ix = (rects[j].2.min(rects[i].2) - rects[j].0.max(rects[i].0)).max(0);
                    let iy = (rects[j].3.min(rects[i].3) - rects[j].1.max(rects[i].1)).max(0);
                    if nested > 0.0 && (ix * iy) as f64 / aj >= nested {
                        dropped = true;
                        break;
                    }
                }
                // Union-box garbage variant (job 169b529b p06): a low-scoring
                // query spans two higher-scoring sibling boxes (left half +
                // right half + its union all survive; the union OCR comes out
                // garbled). Suppress q when higher-scoring quads cover >=COVER
                // of q's area; grid-sampled at 4px to avoid double-counting
                // overlapping contributors.
                if !dropped && cover > 0.0 {
                    let gw = 4usize;
                    let w = ((rects[j].2 - rects[j].0) as usize / gw).max(1);
                    let h = ((rects[j].3 - rects[j].1) as usize / gw).max(1);
                    let mut cells = vec![false; w * h];
                    for &(x1, y1, x2, y2, s) in rects.iter() {
                        if s <= rects[j].4 {
                            continue;
                        }
                        let cx1 = rects[j].0.max(x1);
                        let cy1 = rects[j].1.max(y1);
                        let cx2 = rects[j].2.min(x2);
                        let cy2 = rects[j].3.min(y2);
                        if cx2 <= cx1 || cy2 <= cy1 {
                            continue;
                        }
                        let gx1 = ((cx1 - rects[j].0) as usize / gw).min(w - 1);
                        let gy1 = ((cy1 - rects[j].1) as usize / gw).min(h - 1);
                        let gx2 = ((cx2 - rects[j].0) as usize / gw).min(w);
                        let gy2 = ((cy2 - rects[j].1) as usize / gw).min(h);
                        for gy in gy1..gy2 {
                            for gx in gx1..gx2 {
                                cells[gy * w + gx] = true;
                            }
                        }
                    }
                    let cov = cells.iter().filter(|c| **c).count() as f64 / (w * h) as f64;
                    if cov >= cover {
                        dropped = true;
                    }
                }
                if dropped {
                    keep[j] = false;
                }
            }
            let dropped = keep.iter().filter(|k| !**k).count();
            if dropped > 0 {
                info!("rfdetr: suppressed {dropped} nested duplicate region(s)");
                quads = quads
                    .into_iter()
                    .zip(keep)
                    .filter_map(|(q, k)| k.then_some(q))
                    .collect();
            }
        }
        info!(
            "rfdetr: {} text/onomatopoeia regions detected, {} bubble instances, {} panel instances",
            quads.len(),
            bubble_insts.len(),
            panel_insts.len()
        );

        let mask = img_processor.resize_mask(
            Mask::from(acc).view(),
            im_w as usize,
            im_h as usize,
            Interpolation::Nearest,
        )?;
        let bubbles = img_processor.resize_mask(
            Mask::from(bubble_acc).view(),
            im_w as usize,
            im_h as usize,
            Interpolation::Nearest,
        )?;
        let onomatopoeia = img_processor.resize_mask(
            Mask::from(ono_acc).view(),
            im_w as usize,
            im_h as usize,
            Interpolation::Nearest,
        )?;
        let mut bubble_instances = Vec::with_capacity(bubble_insts.len());
        for inst in bubble_insts {
            bubble_instances.push(img_processor.resize_mask(
                Mask::from(inst).view(),
                im_w as usize,
                im_h as usize,
                Interpolation::Nearest,
            )?);
        }
        let mut panel_instances = Vec::with_capacity(panel_insts.len());
        for inst in panel_insts {
            panel_instances.push(img_processor.resize_mask(
                Mask::from(inst).view(),
                im_w as usize,
                im_h as usize,
                Interpolation::Nearest,
            )?);
        }
        Ok(Detection {
            textlines: quads,
            mask,
            bubbles: Some(bubbles),
            onomatopoeia: Some(onomatopoeia),
            bubble_instances,
            panel_instances,
            block_level_regions: true,
        })
    }
}
