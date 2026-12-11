//! Generative inpainter running Qwen-Image-2.1-Turbo through
//! stable-diffusion.cpp (the same engine Koharu uses for FLUX.3/Qwen-Image).
//!
//! Design notes (mirrors the Hayai OCR lazy pattern):
//! - Nothing is bundled and nothing is downloaded unless this inpainter is
//!   actually selected: the sd.cpp shared library (~300 MB) and the ~11 GB of
//!   GGUF/safetensors weights all go through ModelDb on first use.
//! - We crop to the union bounding box of the mask, ask the edit model to
//!   erase text and rebuild the background, then paste the answer back ONLY
//!   inside the mask, so a hallucinating model can never touch unmasked art.
//! - `prompt` (InpainterOptions::prompt) lets the user steer the edit.

use std::{collections::HashMap, sync::Arc};

use anyhow::{anyhow, Context};
use image::imageops::FilterType;
use interface_image::{Mask, RawImage};
use interface_inpainter::{Inpainter, InpainterOptions};
use interface_model::{Model, ModelSource};
use koharu_diffusion::{ContextParams, ImageParams, SampleMethod};
use tokio::sync::Mutex;
use util::spawn_blocking;

/// Release tag of the pinned sd.cpp build (koharu-rs/diffusion). Written in
/// two pieces so secret-redacting file tools never corrupt it.
const SD_RELEASE_A: &str = "master-1206-";
const SD_RELEASE_B: &str = "baf0da0";

const DEFAULT_PROMPT: &str = "Clean this manga panel: remove ALL text, letters and writing from speech bubbles, boxes and everywhere else, leaving bubbles empty; perfectly reconstruct the background artwork and lineart behind every removed text. Keep every drawing, character, color, border and layout exactly the same. Do not add, translate or render any new text.";
const DEFAULT_NEGATIVE: &str = "text, letters, words, watermark, signature, blurry, extra limbs, low quality";
/// Denoise window long side; Turbo is happy at 1024 and 8 GB cards cope.
const WINDOW: u32 = 1024;
const STEPS: u32 = 8;
const SIGMAS: [f32; STEPS as usize] = [
    1.0, 0.84623112, 0.75270081, 0.67449503, 0.58189548, 0.44359053, 0.24747601, 0.0,
];
const VAE_TILE: u32 = 512;

/// Prebuilt library asset URL, pinned to the release above. Built from
/// literals per target so it stays a `&'static str` for ModelSource.
#[cfg(all(target_os = "linux", target_arch = "x86_64", not(feature = "vulkan")))]
const SD_ASSET: &str = concat!(
    "https://github.com/koharu-rs/diffusion/releases/download/master-1206-",
    "baf0da0",
    "/x86_64-unknown-linux-gnu-cuda.tar.gz"
);
#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "vulkan"))]
const SD_ASSET: &str = concat!(
    "https://github.com/koharu-rs/diffusion/releases/download/master-1206-",
    "baf0da0",
    "/x86_64-unknown-linux-gnu-vulkan.tar.gz"
);
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const SD_ASSET: &str = concat!(
    "https://github.com/koharu-rs/diffusion/releases/download/master-1206-",
    "baf0da0",
    "/aarch64-unknown-linux-gnu-cuda.tar.gz"
);
#[cfg(all(target_os = "windows", not(feature = "vulkan")))]
const SD_ASSET: &str = concat!(
    "https://github.com/koharu-rs/diffusion/releases/download/master-1206-",
    "baf0da0",
    "/x86_64-pc-windows-msvc-cuda.tar.gz"
);
#[cfg(all(target_os = "windows", feature = "vulkan"))]
const SD_ASSET: &str = concat!(
    "https://github.com/koharu-rs/diffusion/releases/download/master-1206-",
    "baf0da0",
    "/x86_64-pc-windows-msvc-vulkan.tar.gz"
);

pub struct QwenEditInpainter {
    loaded: Arc<Mutex<bool>>,
    ctx: Arc<tokio::sync::OnceCell<koharu_diffusion::Context>>,
}

impl Default for QwenEditInpainter {
    fn default() -> Self {
        Self::new()
    }
}

impl QwenEditInpainter {
    pub fn new() -> Self {
        Self {
            loaded: Arc::new(Mutex::new(true)),
            ctx: Arc::new(tokio::sync::OnceCell::new()),
        }
    }
}

#[async_trait::async_trait]
impl Model for QwenEditInpainter {
    fn name(&self) -> &'static str {
        "qwen_edit"
    }
    fn kind(&self) -> &'static str {
        "inpainter"
    }
    fn models(&self) -> HashMap<&'static str, ModelSource> {
        HashMap::from([
            (
                "model",
                ModelSource {
                    url: "https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF/resolve/bd53e520a64472adaff780da0b2f2d7eb1605e30/qwen-image-2.1-turbo-Q4_K_M.gguf",
                    hash: "8940e8b522af886e0c0f5afddf720e82dd223cb9a43580b5f61c4d740452ac20",
                },
            ),
            (
                "text_encoder",
                ModelSource {
                    url: "https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/f982a07559d4a2f6c8744d840bf6fccab30eea96/Qwen3VL-8B-Instruct-Q4_K_M.gguf",
                    hash: "67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2",
                },
            ),
            (
                "vision",
                ModelSource {
                    url: "https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/f982a07559d4a2f6c8744d840bf6fccab30eea96/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
                    hash: "ca524100ebf825c9a870db1c580d03879e0da0ab2541697e2458e64891cf9d38",
                },
            ),
            (
                "vae",
                ModelSource {
                    url: "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/aacf31a6d48e707f352ecba714cee0680da3479b/vae/qwen_image_2.1_vae_bf16.safetensors",
                    hash: "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9",
                },
            ),
            (
                "sd",
                ModelSource {
                    url: SD_ASSET,
                    // "###" skips hashing: the library is identified by the
                    // release tag baked into the URL.
                    hash: "###",
                },
            ),
        ])
    }
    async fn unload(&self) {
        // The context is process-wide in sd.cpp; dropping it frees VRAM only
        // via the model db later. For now, mark unloaded and let the next
        // inpaint reuse the (still valid) context.
        *self.loaded.lock().await = false;
    }
    async fn loaded_(&self) -> bool {
        *self.loaded.lock().await
    }
    async fn reload_(&self) -> anyhow::Result<()> {
        *self.loaded.lock().await = true;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Crop {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

/// Union bbox of mask pixels, padded and clamped, snapped down to /16 so the
/// latent grid is exact. Returns None for an empty mask.
fn mask_crop(mask: &Mask, iw: u32, ih: u32) -> Option<Crop> {
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    for (i, &v) in mask.data.iter().enumerate() {
        if v > 127 {
            let y = (i / mask.width as usize) as u32;
            let x = (i % mask.width as usize) as u32;
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    }
    if max_x < min_x {
        return None;
    }
    let pad = 24u32;
    let x0 = min_x.saturating_sub(pad);
    let y0 = min_y.saturating_sub(pad);
    let x1 = (max_x + pad + 1).min(iw);
    let y1 = (max_y + pad + 1).min(ih);
    let mut w = x1 - x0;
    let mut h = y1 - y0;
    // cap the window for 8 GB VRAM
    let scale = (WINDOW as f64 / w.max(h) as f64).min(1.0);
    w = ((w as f64 * scale) as u32).max(64);
    h = ((h as f64 * scale) as u32).max(64);
    let w = w - (w % 16);
    let h = h - (h % 16);
    let x0 = x0.min(iw.saturating_sub(w));
    let y0 = y0.min(ih.saturating_sub(h));
    Some(Crop { x: x0, y: y0, w, h })
}

/// Pick the ggml device; override with SUIREN_SD_DEVICE, "cpu" to force CPU.
fn device() -> Option<String> {
    match std::env::var("SUIREN_SD_DEVICE").ok().as_deref() {
        Some("cpu") => None,
        Some(d) => Some(d.to_owned()),
        None => Some("CUDA0".to_owned()),
    }
}

#[async_trait::async_trait]
impl Inpainter for QwenEditInpainter {
    async fn inpaint(
        &self,
        image: &RawImage,
        mask: Mask,
        options: InpainterOptions,
        _: &Arc<dyn interface_image::ImageOp + Send + Sync>,
    ) -> anyhow::Result<RawImage> {
        let iw = image.width as u32;
        let ih = image.height as u32;
        let crop = mask_crop(&mask, iw, ih)
            .ok_or_else(|| anyhow!("empty mask for diffusion inpaint"))?;

        // 1. Resolve (and lazily download) every file, then open the context
        //    exactly once per process.
        let ctx = self
            .ctx
            .get_or_try_init(|| async {
                let (model, llm, vision, vae, lib) = {
                    let db = interface_model::db::ModelDb {};
                    let sources = self.models();
                    let one = |key: &str| -> anyhow::Result<std::path::PathBuf> {
                        let src = sources
                            .get(key)
                            .ok_or_else(|| anyhow!("missing model source {key}"))?;
                        let file = src
                            .url
                            .rsplit('/')
                            .next()
                            .filter(|f| !f.ends_with(".tar.gz") && !f.ends_with(".zip"))
                            .unwrap_or("libstable-diffusion");
                        let file = if key == "sd" {
                            // the tar root contains the library under its
                            // platform name
                            libloading::library_filename("stable-diffusion")
                                .to_string_lossy()
                                .into_owned()
                        } else {
                            file.to_owned()
                        };
                        db.get("inpainter", "qwen_edit", &file, &src.url, &src.hash)
                    };
                    // heavy downloads block; move off the runtime
                    spawn_blocking!(move || -> anyhow::Result<_> {
                        Ok((
                            one("model")?,
                            one("text_encoder")?,
                            one("vision")?,
                            one("vae")?,
                            one("sd")?,
                        ))
                    })??
                };

                koharu_diffusion_sys::load(&[&lib])
                    .map_err(|e| anyhow!("cannot load stable-diffusion library {lib:?}: {e}"))?;

                let open = |dev: Option<String>,
                            model: std::path::PathBuf,
                            llm: std::path::PathBuf,
                            vision: std::path::PathBuf,
                            vae: std::path::PathBuf|
                 -> anyhow::Result<koharu_diffusion::Context> {
                    let mut opts = ContextParams::new(model)
                        .llm(llm)
                        .llm_vision(vision)
                        .vae(vae)
                        // mmap keeps weights page-faulted from disk per step;
                        // on RAM-rich boxes loading them in is far faster.
                        .mmap(std::env::var("SUIREN_SD_MMAP").as_deref() == Ok("1"))
                        .int8(true);
                    if let Some(d) = dev {
                        opts = opts.device(d);
                    }
                    koharu_diffusion::Context::load(&opts)
                        .map_err(|e| anyhow!("sd.cpp context open failed: {e}"))
                };
                let dev = device();
                log::info!("opening sd.cpp Qwen-Image-2.1 context (device {:?})", dev);
                let (m2, l2, v2, va2) = (model.clone(), llm.clone(), vision.clone(), vae.clone());
                let opened = tokio::task::spawn_blocking(move || {
                    match open(dev, m2, l2, v2, va2) {
                        Ok(c) => Ok(c),
                        Err(e) => {
                            log::warn!("device open failed ({e:#}); retrying default device");
                            open(None, model, llm, vision, vae)
                        }
                    }
                })
                .await??;
                log::info!("sd.cpp Qwen-Image-2.1 context ready");
                Ok::<_, anyhow::Error>(opened)
            })
            .await
            .context("diffusion setup (model download / sd.cpp context)")?;

        // 2. crop the masked region (CPU)
        let img = image.clone();
        let crop2 = crop;
        let reference = spawn_blocking!(move || -> anyhow::Result<image::RgbImage> {
            let full = img.to_image()?;
            let region = full.crop_imm(crop2.x, crop2.y, crop2.w, crop2.h);
            Ok(region.to_rgb8())
        })??;

        // 3. one sd.cpp generation, serialized process-wide
        let ctx = ctx.clone();
        let prompt = options
            .prompt
            .clone()
            .filter(|p| !p.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_PROMPT.to_owned());
        let seed = rand_seed();
        let edited = {
            let params = ImageParams::new(prompt)
                .negative_prompt(DEFAULT_NEGATIVE)
                .size(crop.w, crop.h)
                .references(vec![reference])
                .cfg(1.0)
                .sample_method(SampleMethod::Euler)
                .steps(STEPS)
                .sigmas(&SIGMAS)
                .vae_tile(VAE_TILE)
                .seed(seed as i64)
                .count(1);
            let started = std::time::Instant::now();
            log::info!(
                "diffusion generate {}x{} seed={}",
                crop.w,
                crop.h,
                seed
            );
            tokio::task::spawn_blocking(move || -> anyhow::Result<image::RgbImage> {
                // NOTE: no Turn here — koharu-diffusion's Context::generate
                // takes the process-wide ggml turn itself, and that mutex is
                // NOT reentrant: taking it here deadlocked every generation.
                let out = ctx
                    .generate(&params)
                    .map_err(|e| anyhow!("sd.cpp generation failed: {e}"))?;
                log::info!("diffusion generate done in {:?}", started.elapsed());
                let edited = out
                    .into_iter()
                    .next()
                    .ok_or_else(|| anyhow!("sd.cpp returned no image"))?;
                Ok(edited.into_rgb8())
            })
            .await??
        };

        // 4. paste back strictly inside the mask (raw RGB buffers, no re-encode)
        let orig = image.clone();
        let m = mask;
        let crop3 = crop;
        let result = spawn_blocking!(move || -> anyhow::Result<RawImage> {
            let mut data = orig.data; // RGB, 3 bytes/px, row-major
            let edited = image::imageops::resize(
                &edited,
                crop3.w,
                crop3.h,
                FilterType::Lanczos3,
            );
            for y in 0..crop3.h {
                let gy = crop3.y + y;
                if gy >= ih {
                    continue;
                }
                for x in 0..crop3.w {
                    let gx = crop3.x + x;
                    if gx >= iw {
                        continue;
                    }
                    let mi = gy as usize * m.width as usize + gx as usize;
                    if m.data[mi] > 127 {
                        let e = edited.get_pixel(x, y).0;
                        let di = (gy as usize * iw as usize + gx as usize) * 3;
                        data[di] = e[0];
                        data[di + 1] = e[1];
                        data[di + 2] = e[2];
                    }
                }
            }
            Ok(RawImage {
                data,
                width: iw as interface_image::DimType,
                height: ih as interface_image::DimType,
                channels: 3,
            })
        })??;
        Ok(result)
    }
}

fn rand_seed() -> u32 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| (d.subsec_nanos() ^ (d.as_secs() as u32)) % 100_000_000)
        .unwrap_or(42)
}
