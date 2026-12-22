// Hayai v2.7 OCR (https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova, Apache-2.0)
// SigLIP2-NaFlex vision + Visual-Causal OCR decoder, run from ONNX graphs we export
// ourselves (no official ONNX exists) and verify token-for-token against the repo's
// _FastEngine reference. Graph set:
//   vision_{A16x16,B8x32,C32x8}.onnx  fixed 256-patch grids -> vis_emb[1,64,512] + depth_res[12,1,64,512]
//   prefill.onnx                      vis_emb + depth_res + 2d-mrope cos/sin -> logits_first + k0..k11,v0..v11 [1,2,65,64]
//   step.onnx                         tok + 1d cos/sin + k/v_in -> logits + k/v_out (kv seq dim grows by 1)
// The host loop replicates _FastEngine.run/decode_step: greedy argmax, stop on
// <eos>/<pad>, text-rope position of the bos is TEXT_ROPE_OFFSET, then +1 per step.
// Models download lazily on first use (engine cache), nothing is bundled.
use std::{collections::HashMap, ops::Deref, sync::Arc};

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
use ndarray::Array4;
use ort::{inputs, session::RunOptions, value::{DynValue, Tensor}};
use ort_parallel::AsyncSessionPool;
use parking_lot::Mutex;
use util::spawn_blocking;

const PATCH: usize = 16;
const MAX_NEW_TOKENS: usize = 96;
const TEXT_ROPE_OFFSET: f32 = 64.0;
const D_HEAD: usize = 64;
const ROPE_W: usize = D_HEAD / 2; // duplicated-half rope width (cos/sin table is 32 wide)
const HALF_W: usize = ROPE_W / 2; // 16 rope frequencies
const N_LAYERS: usize = 12;
const M_VIS: usize = 64; // every fixed grid downscales to 64 vision tokens

// (variant id, canvas_w, canvas_h, new-shape rows, new-shape cols) — all grids hold 256 patches
const VARIANTS: [(&str, u32, u32, usize, usize); 3] = [
    ("A16x16", 256, 256, 8, 8),
    ("B8x32", 512, 128, 4, 16),
    ("C32x8", 128, 512, 16, 4),
];

fn rope_freqs() -> [f32; HALF_W] {
    let mut f = [0.0f32; HALF_W];
    for (i, v) in f.iter_mut().enumerate() {
        *v = 1.0 / 10000f32.powf((2 * i) as f32 / (ROPE_W as f32));
    }
    f
}

/// 2d mrope table for the prefill sequence (64 vision tokens + 1 bos), width 32:
/// vision pos p -> angles [y*f, x*f]; bos (text) -> [t*f, t*f] duplicated halves,
/// exactly _compute_2d_mrope_freqs with n_text = 1 and t = TEXT_ROPE_OFFSET.
fn prefill_rope(rows: usize, cols: usize) -> (Vec<f32>, Vec<f32>) {
    let _ = rows;
    let f = rope_freqs();
    let n = M_VIS + 1;
    let mut cos = vec![0.0f32; n * ROPE_W];
    let mut sin = vec![0.0f32; n * ROPE_W];
    for p in 0..n {
        for j in 0..ROPE_W {
            let ang = if p < M_VIS {
                let (y, x) = ((p / cols) as f32, (p % cols) as f32);
                if j < HALF_W {
                    y * f[j]
                } else {
                    x * f[j - HALF_W]
                }
            } else {
                TEXT_ROPE_OFFSET * f[j % HALF_W]
            };
            cos[p * ROPE_W + j] = ang.cos();
            sin[p * ROPE_W + j] = ang.sin();
        }
    }
    (cos, sin)
}

/// classic tokenizers byte->unicode alphabet inverted to char->byte (ByteLevel decoder)
/// GPT-2 alphabet: directly-printable bytes map to themselves; the 168 other
/// bytes get code points 256, 257, ... in ascending order (byte 32 -> U+0120).
fn byte_decoder() -> HashMap<char, u8> {
    let in_ranges = |n: u32| {
        (33..=126).contains(&n) || (161..=172).contains(&n) || (174..=255).contains(&n)
    };
    let mut map = HashMap::new();
    for b in 0u32..256 {
        if in_ranges(b) {
            map.insert(char::from_u32(b).unwrap(), b as u8);
        }
    }
    let mut n = 0u32;
    for b in 0u32..256 {
        if !in_ranges(b) {
            map.insert(char::from_u32(256 + n).unwrap(), b as u8);
            n += 1;
        }
    }
    map
}

struct Vocab {
    pieces: Vec<String>,
    bos: i64,
    eos: i64,
    pad: i64,
    byte_dec: HashMap<char, u8>,
}

impl Vocab {
    fn load(path: &str) -> anyhow::Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let doc: serde_json::Value = serde_json::from_str(&raw)?;
        let mut specials: HashMap<String, i64> = HashMap::new();
        if let Some(arr) = doc.get("added_tokens").and_then(|v| v.as_array()) {
            for t in arr {
                if let (Some(c), Some(i)) = (
                    t.get("content").and_then(|v| v.as_str()),
                    t.get("id").and_then(|v| v.as_i64()),
                ) {
                    specials.insert(c.to_string(), i);
                }
            }
        }
        let vocab = doc
            .get("model")
            .and_then(|m| m.get("vocab"))
            .and_then(|v| v.as_object())
            .ok_or_else(|| anyhow::anyhow!("tokenizer.json: model.vocab missing"))?;
        let mut pieces = vec![String::new(); vocab.len()];
        for (piece, id) in vocab {
            let i = id.as_u64().unwrap_or(u64::MAX) as usize;
            if i < pieces.len() {
                pieces[i] = piece.clone();
            }
        }
        Ok(Self {
            bos: specials.get("<bos>").copied().unwrap_or(16001),
            eos: specials.get("<eos>").copied().unwrap_or(16002),
            pad: specials.get("<pad>").copied().unwrap_or(16000),
            pieces,
            byte_dec: byte_decoder(),
        })
    }
    fn decode(&self, toks: &[i64]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &t in toks {
            if t < 0 || t as usize >= self.pieces.len() {
                continue;
            }
            for ch in self.pieces[t as usize].chars() {
                match self.byte_dec.get(&ch) {
                    Some(&b) => bytes.push(b),
                    None => bytes.extend_from_slice(ch.to_string().as_bytes()),
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

struct VariantRope {
    cos: Vec<f32>,
    sin: Vec<f32>,
}

pub struct HayaiModels {
    vis: [AsyncSessionPool; 3],
    pre: AsyncSessionPool,
    stp: AsyncSessionPool,
    vocab: Vocab,
    ropes: [VariantRope; 3],
}

pub struct HayaiOCR {
    models: ModelWrap<HayaiModels>,
    providers: Arc<Vec<Providers>>,
}

impl HayaiOCR {
    pub fn new(providers: Arc<Vec<Providers>>) -> Self {
        Self {
            models: Default::default(),
            providers,
        }
    }
}

#[async_trait::async_trait]
impl ModelLoad for HayaiOCR {
    impl_model_load_helpers!(models, HayaiModels);

    async fn reload(&self) -> anyhow::Result<ModelRead<'_, Self::T>> {
        let va = self.download_model("vis_a", "vision_A16x16.onnx").await?;
        let vb = self.download_model("vis_b", "vision_B8x32.onnx").await?;
        let vc = self.download_model("vis_c", "vision_C32x8.onnx").await?;
        let pre = self.download_model("prefill", "prefill.onnx").await?;
        let stp = self.download_model("step", "step.onnx").await?;
        let tok = self.download_model("tokenizer", "tokenizer.json").await?;

        let mk = |p: std::path::PathBuf| -> anyhow::Result<AsyncSessionPool> {
            Ok(commit_gpu_then_cpu(&self.providers, &p, |prov| {
                AsyncSessionPool::commit_from_file(new_session(prov)?, &p, 2).map_err(anyhow::Error::from)
            })?)
        };
        let models = HayaiModels {
            vis: [mk(va)?, mk(vb)?, mk(vc)?],
            pre: mk(pre)?,
            stp: mk(stp)?,
            vocab: Vocab::load(&tok.to_string_lossy())?,
            ropes: VARIANTS.map(|(_, _, _, r, c)| {
                let (cos, sin) = prefill_rope(r, c);
                VariantRope { cos, sin }
            }),
        };
        *self.models.write().await = Some(models);
        Ok(ModelRead::new(self.models.read().await))
    }
}

#[async_trait::async_trait]
impl Model for HayaiOCR {
    impl_model_helpers!("ocr", "hayai", models);

    fn models(&self) -> HashMap<&'static str, ModelSource> {
        hashmap! {
            // ONNX graphs exported by us from the Apache-2.0 upstream weights
            // (vision fp16, decoder int8-dynamic) and published as release assets;
            // tokenizer.json is fetched from the official HF repo.
            "vis_a" => ModelSource { url: "https://github.com/Shemhazaii/S.U.I.R.E.N/releases/download/hayai-onnx-1/vision_A16x16.onnx", hash: "d7fd4cf2a196921f6f4f3a8700515beb0e9e6d5ab6cb7ef9efe5f78ff2c9afd0" },
            "vis_b" => ModelSource { url: "https://github.com/Shemhazaii/S.U.I.R.E.N/releases/download/hayai-onnx-1/vision_B8x32.onnx", hash: "f46586a1b58ae3c9ee3d55a802a94ab6c5c7c74bfe20f8b66d942ca603788eea" },
            "vis_c" => ModelSource { url: "https://github.com/Shemhazaii/S.U.I.R.E.N/releases/download/hayai-onnx-1/vision_C32x8.onnx", hash: "035b2cd6a218ca4da626fe2a89586fbee4376afab9ccbde331c8aed196b0e9d8" },
            "prefill" => ModelSource { url: "https://github.com/Shemhazaii/S.U.I.R.E.N/releases/download/hayai-onnx-deq32/prefill.onnx", hash: "02b9f2592f96bed701ffde73ae06f504ef73dd662c3db4eb963a077bd329a691" },
            "step" => ModelSource { url: "https://github.com/Shemhazaii/S.U.I.R.E.N/releases/download/hayai-onnx-deq32/step.onnx", hash: "a23db920c38d5243f9df1e7538d69217996a3adc1b40e9577c6fff45dfce1bf1" },
            "tokenizer" => ModelSource { url: "https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova/resolve/main/tokenizer.json", hash: "f8a0a909c628a684fe463094614e236a8b1d3609e7770f77e7beafaf1056bf13" },
        }
    }
}

/// pick the fixed canvas by crop aspect: >=2:1 horizontal -> B, >=2:1 vertical -> C, else A
fn pick_variant(w: u32, h: u32) -> usize {
    if w >= 2 * h {
        1
    } else if h >= 2 * w {
        2
    } else {
        0
    }
}

impl HayaiOCR {
    async fn detect_patch(
        &self,
        image: interface_image::RawImage,
        w: u32,
        h: u32,
        area: Arc<Mutex<Quadrilateral>>,
        img_processor: &Arc<dyn ImageOp + Send + Sync>,
    ) -> anyhow::Result<QuadrilateralInfo> {
        let models = self.load().await?;
        let models = models.deref();

        let vi = pick_variant(w, h);
        let (_, cw, ch, _, ncols) = VARIANTS[vi];

        // aspect-preserving fit into the fixed canvas with a white letterbox
        let scale = (cw as f64 / w as f64).min(ch as f64 / h as f64);
        let fw = ((w as f64 * scale).round().max(1.0) as u32).min(cw);
        let fh = ((h as f64 * scale).round().max(1.0) as u32).min(ch);
        let ox = (cw - fw) / 2;
        let oy = (ch - fh) / 2;

        let resized = img_processor.resize(image.view(), fw as u16, fh as u16, interface_image::Interpolation::Bilinear)?;
        let batch = spawn_blocking!(move || {
            let nd = resized.as_ndarray()?; // [fh, fw, 3] u8
            let mut canvas = ndarray::Array3::<u8>::from_elem((ch as usize, cw as usize, 3), 255);
            for y in 0..fh as usize {
                for x in 0..fw as usize {
                    for c in 0..3usize {
                        canvas[[oy as usize + y, ox as usize + x, c]] = nd[[y, x, c]];
                    }
                }
            }
            // patchify: (nh, nw) grid row-major, inside-patch (16,16,3) channel-last
            let nh = ch as usize / PATCH;
            let nw = cw as usize / PATCH;
            let mut pv = ndarray::Array2::<f32>::from_elem((nh * nw, PATCH * PATCH * 3), 0.0);
            for py in 0..PATCH {
                for px in 0..PATCH {
                    for gy in 0..nh {
                        for gx in 0..nw {
                            let p = gy * nw + gx;
                            let dst = (py * PATCH + px) * 3;
                            for c in 0..3usize {
                                pv[[p, dst + c]] = canvas[[gy * PATCH + py, gx * PATCH + px, c]]
                                    as f32
                                    * (2.0 / 255.0)
                                    - 1.0;
                            }
                        }
                    }
                }
            }
            Ok::<_, anyhow::Error>(pv)
        })??;
        let t = Tensor::from_array(batch.insert_axis(ndarray::Axis(0)))?;

        let opt = RunOptions::new()?;
        let vis_out = models.vis[vi].run_async(inputs! { "pixel_values" => t }, &opt).await?;

        let rope = &models.ropes[vi];
        let pf_in_cos = ndarray::Array2::from_shape_vec((M_VIS + 1, ROPE_W), rope.cos.clone())?;
        let pf_in_sin = ndarray::Array2::from_shape_vec((M_VIS + 1, ROPE_W), rope.sin.clone())?;
        let mut pf_out = models
            .pre
            .run_async(
                inputs! {
                    "vis_emb" => &vis_out[0],
                    "depth_res" => &vis_out[1],
                    "cos" => Tensor::from_array(pf_in_cos.insert_axis(ndarray::Axis(0)))?,
                    "sin" => Tensor::from_array(pf_in_sin.insert_axis(ndarray::Axis(0)))?,
                },
                &opt,
            )
            .await?;

        let pf_logits = pf_out["logits_first"].try_extract_array::<f32>()?;
        let mut logits = ndarray::Array1::from(pf_logits.as_slice().unwrap().to_vec());

        let mut caches: Vec<Array4<f32>> = Vec::with_capacity(2 * N_LAYERS);
        for li in 0..N_LAYERS {
            for kind in ["k", "v"] {
                let name = format!("{kind}{li}");
                let v = pf_out
                    .remove(name.as_str())
                    .ok_or_else(|| anyhow::anyhow!("prefill missing {name}"))?;
                let a = v
                    .try_extract_array::<f32>()?
                    .into_dimensionality::<ndarray::Ix4>()?
                    .to_owned();
                caches.push(a);
            }
        }
        drop(pf_out);

        let v = &models.vocab;
        let argmax = |lg: &ndarray::Array1<f32>| -> i64 {
            lg.iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as i64)
                .unwrap_or(v.eos)
        };
        let mut nxt = argmax(&logits);
        let mut toks: Vec<i64> = Vec::new();
        let freqs = rope_freqs();

        for step in 1..=MAX_NEW_TOKENS {
            if nxt == v.eos || nxt == v.pad {
                break;
            }
            toks.push(nxt);
            if step == MAX_NEW_TOKENS {
                break;
            }
            // 1d text rope at t = TEXT_ROPE_OFFSET + step, width 32 (duplicated halves)
            let t = (step as f32) + TEXT_ROPE_OFFSET;
            let mut cs = vec![0.0f32; ROPE_W];
            let mut sn = vec![0.0f32; ROPE_W];
            for j in 0..ROPE_W {
                let ang = t * freqs[j % HALF_W];
                cs[j] = ang.cos();
                sn[j] = ang.sin();
            }

            let mut ins: Vec<(String, DynValue)> = Vec::with_capacity(3 + 2 * N_LAYERS);
            ins.insert(
                0,
                (
                    "sin".to_string(),
                    Tensor::from_array(ndarray::Array3::from_shape_vec((1, 1, ROPE_W), sn)?)?.into(),
                ),
            );
            ins.insert(
                0,
                (
                    "cos".to_string(),
                    Tensor::from_array(ndarray::Array3::from_shape_vec((1, 1, ROPE_W), cs)?)?.into(),
                ),
            );
            ins.insert(
                0,
                (
                    "tok".to_string(),
                    Tensor::from_array(ndarray::Array1::from_elem(1, nxt))?.into(),
                ),
            );
            for li in 0..N_LAYERS {
                ins.push((
                    format!("k_in{li}"),
                    Tensor::from_array(std::mem::take(&mut caches[2 * li]))?.into(),
                ));
                ins.push((
                    format!("v_in{li}"),
                    Tensor::from_array(std::mem::take(&mut caches[2 * li + 1]))?.into(),
                ));
            }

            let mut next = models.stp.run_async(ins, &opt).await?;
            let lg = next["logits"].try_extract_array::<f32>()?;
            let owned: ndarray::Array1<f32> = ndarray::Array1::from(lg.as_slice().unwrap().to_vec());
            drop(lg);
            for li in 0..N_LAYERS {
                for (off, kind) in [(0usize, "k_out"), (1, "v_out")] {
                    let name = format!("{kind}{li}");
                    let arr = next
                        .remove(name.as_str())
                        .ok_or_else(|| anyhow::anyhow!("step missing {name}"))?;
                    caches[2 * li + off] = arr
                        .try_extract_array::<f32>()?
                        .into_dimensionality::<ndarray::Ix4>()?
                        .to_owned();
                }
            }
            drop(next);
            logits = owned;
            nxt = argmax(&logits);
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
impl Ocr for HayaiOCR {
    async fn unload(&self) {
        // Drop the 5 TRT session pools (vis x3 + prefill + step) so the
        // translator stage gets their VRAM; next detect reloads from the
        // engine cache (~1-2 s per the ModelLoad::load path).
        *self.models.write().await = None;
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
            let img = interface_image::RawImage::from(arr);
            if let Some(v) = &options.debug_path {
                img.clone().to_image()?.save(v.join(format!("patch_{i}_0.png")))?;
            }
            texts.push(self.detect_patch(img, vw, vh, area.clone(), img_processor).await?);
        }
        Ok(texts)
    }
}
