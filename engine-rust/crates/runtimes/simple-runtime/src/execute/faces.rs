//! Anime-face detection (P2 character layer).
//!
//! YOLOv8 nano ONNX (`deepghs/anime_face_detection` face_detect_v1.4_n, MIT,
//! 12 MB, F1 0.94) over a letterboxed 640 input; letterbox padding is 114
//! gray like ultralytics so faces keep their aspect on tall manga pages.
//! The P1-spike audit on this box measured 16 TP / 0 FP / 2 missed (profile
//! faces) on B/W doujin pages — good enough for *suggestion* UI, never
//! auto-merge.

use std::sync::Arc;

use anyhow::anyhow;
use base_util::onnx::{all_providers, commit_gpu_then_cpu, new_session};
use interface_model::{
    impl_model_helpers, impl_model_load_helpers, Model, ModelLoad, ModelRead, ModelSource,
    ModelWrap,
};
use ndarray::Array4;
use ort::{session::RunOptions, value::Tensor};
use ort_parallel::AsyncSessionPool;

const IMGSZ: u32 = 640;
const DEFAULT_CONF: f32 = 0.278; // repo threshold.json (F1-optimal)
const NMS_IOU: f32 = 0.45;

pub struct FaceModel {
    providers: Arc<Vec<base_util::onnx::Providers>>,
    model: ModelWrap<AsyncSessionPool>,
}

impl FaceModel {
    pub fn new() -> Self {
        FaceModel {
            providers: Arc::new(all_providers()),
            model: Default::default(),
        }
    }
}

#[async_trait::async_trait]
impl ModelLoad for FaceModel {
    impl_model_load_helpers!(model, AsyncSessionPool);

    async fn reload(&self) -> anyhow::Result<ModelRead<'_, Self::T>> {
        let p = self.download_model("model", "model.onnx").await?;
        let providers = self.providers.clone();
        let path = p.clone();
        let pool = tokio::task::spawn_blocking(move || {
            commit_gpu_then_cpu(&providers, &path, |prov| {
                AsyncSessionPool::commit_from_file(new_session(prov)?, &path, 2)
                    .map_err(anyhow::Error::from)
            })
        })
        .await??;
        *self.model.write().await = Some(pool);
        Ok(self.get_model().await.expect("Model was set before"))
    }
}

impl Model for FaceModel {
    impl_model_helpers!("face", "anime-face-v1.4-n", model);

    fn models(&self) -> std::collections::HashMap<&'static str, ModelSource> {
        let mut m = std::collections::HashMap::new();
        m.insert(
            "model",
            ModelSource { url: "https://huggingface.co/deepghs/anime_face_detection/resolve/main/face_detect_v1.4_n/model.onnx", hash: "fd860b650a4377046842c3cd80d01b0b408bdfbdb4acee5759630f82c6ef04a9" },
        );
        m
    }
}

static FACE: tokio::sync::OnceCell<Arc<FaceModel>> = tokio::sync::OnceCell::const_new();

#[derive(serde::Serialize)]
pub struct FaceBox {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub score: f32,
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    if x2 <= x1 || y2 <= y1 {
        return 0.0;
    }
    let inter = (x2 - x1) * (y2 - y1);
    let ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    inter / ua
}

pub async fn detect_faces(path: &std::path::Path, min_score: Option<f32>) -> anyhow::Result<Vec<FaceBox>> {
    let conf = min_score.unwrap_or(DEFAULT_CONF).clamp(0.05, 0.95);
    let model = FACE.get_or_init(|| async { Arc::new(FaceModel::new()) }).await;

    let img = image::open(path)?.to_rgb8();
    let (ow, oh) = (img.width(), img.height());
    if ow == 0 || oh == 0 {
        return Err(anyhow!("empty image"));
    }

    // letterbox to IMGSZ, ultralytics-style pad 114
    let scale = (IMGSZ as f32 / ow as f32).min(IMGSZ as f32 / oh as f32);
    let nw = ((ow as f32) * scale).round().max(1.0) as u32;
    let nh = ((oh as f32) * scale).round().max(1.0) as u32;
    let dx = (IMGSZ - nw) / 2;
    let dy = (IMGSZ - nh) / 2;
    let resized = image::imageops::resize(&img, nw, nh, image::imageops::FilterType::Triangle);
    let mut canvas = image::RgbImage::from_pixel(IMGSZ, IMGSZ, image::Rgb([114, 114, 114]));
    image::imageops::overlay(&mut canvas, &resized, dx as i64, dy as i64);

    let mut input = Array4::<f32>::zeros((1, 3, IMGSZ as usize, IMGSZ as usize));
    for y in 0..IMGSZ {
        for x in 0..IMGSZ {
            let px = canvas.get_pixel(x, y);
            input[[0, 0, y as usize, x as usize]] = px[0] as f32 / 255.0;
            input[[0, 1, y as usize, x as usize]] = px[1] as f32 / 255.0;
            input[[0, 2, y as usize, x as usize]] = px[2] as f32 / 255.0;
        }
    }

    let session = model.load().await?;
    let opt = RunOptions::new()?;
    let outputs = session
        .run_async(ort::inputs!["images" => Tensor::from_array(input)?], &opt)
        .await?;
    let out: ndarray::ArrayViewD<f32> = outputs["output0"].try_extract_array()?;
    let dims = out.shape(); // [1, 8400, 5] or [1, 5, 8400]
    if dims.len() != 3 || dims[0] != 1 {
        return Err(anyhow!("unexpected face model output {dims:?}"));
    }
    let (rows, cols) = (dims[1], dims[2]);
    let transposed = cols == 5; // [anchors, 5]
    let (n, stride) = if transposed { (rows, cols) } else { (cols, rows) };

    let mut boxes: Vec<([f32; 4], f32)> = Vec::new();
    for i in 0..n {
        let (cx, cy, bw, bh, sc) = if transposed {
            (out[[0, i, 0]], out[[0, i, 1]], out[[0, i, 2]], out[[0, i, 3]], out[[0, i, 4]])
        } else {
            (out[[0, 0, i]], out[[0, 1, i]], out[[0, 2, i]], out[[0, 3, i]], out[[0, 4, i]])
        };
        if sc < conf || bw <= 0.0 || bh <= 0.0 {
            continue;
        }
        let mut x1 = (cx - bw / 2.0 - dx as f32) / scale;
        let mut y1 = (cy - bh / 2.0 - dy as f32) / scale;
        let mut x2 = (cx + bw / 2.0 - dx as f32) / scale;
        let mut y2 = (cy + bh / 2.0 - dy as f32) / scale;
        x1 = x1.clamp(0.0, ow as f32);
        y1 = y1.clamp(0.0, oh as f32);
        x2 = x2.clamp(0.0, ow as f32);
        y2 = y2.clamp(0.0, oh as f32);
        if x2 - x1 < 8.0 || y2 - y1 < 8.0 {
            continue;
        }
        let mut keep = true;
        for (kept, _) in boxes.iter() {
            if iou(&[x1, y1, x2, y2], kept) > NMS_IOU {
                keep = false;
                break;
            }
        }
        if keep {
            boxes.push(([x1, y1, x2, y2], sc));
        }
    }
    boxes.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    Ok(boxes
        .into_iter()
        .map(|([x1, y1, x2, y2], score)| FaceBox {
            x: x1.round() as u32,
            y: y1.round() as u32,
            w: (x2 - x1).round() as u32,
            h: (y2 - y1).round() as u32,
            score: (score * 1000.0).round() / 1000.0,
        })
        .collect())
}
