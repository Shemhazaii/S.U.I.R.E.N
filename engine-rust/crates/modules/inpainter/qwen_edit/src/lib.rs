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
/// Page-space context kept around each mask component's window.
const CONTEXT: u32 = 128;
/// More components than this: fall back to one union pass (cost ceiling).
const MAX_WINDOWS: usize = 12;
const STEPS: u32 = 8;
const SIGMAS: [f32; STEPS as usize] = [
    1.0, 0.84623112, 0.75270081, 0.67449503, 0.58189548, 0.44359053, 0.24747601, 0.0,
];
const VAE_TILE: u32 = 512;
// The uncensored Omni fine-tune is a full (non-distilled) Qwen-Image-2.1.
// The 8-step turbo schedule under-guides it so badly that added content is
// ignored outright (empirically: fails even at "red apple"); it needs the
// classifier-free path on the default flow schedule.
const FULL_STEPS: u32 = 28;
const FULL_CFG: f32 = 3.5;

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
    /// Cleared by release_weights to hand VRAM back (sd_ctx_free runs when
    /// the last clone drops); the next inpaint call reloads it (~seconds).
    ctx: Arc<Mutex<Option<koharu_diffusion::Context>>>,
    /// Which transformer the context actually loaded.
    uncensored: Arc<std::sync::atomic::AtomicBool>,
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
            ctx: Arc::new(Mutex::new(None)),
            uncensored: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }

    /// Fetch every weight (diffusion + text encoder + vision + VAE + the
    /// sd.cpp library) through ModelDb without opening a context, so a job
    /// submitted later does not stall on first-use downloads. Idempotent:
    /// ModelDb::get returns immediately for files already present. Blocking —
    /// callers must run this off the async runtime (spawn_blocking).
    pub fn preload_weights(&self) -> anyhow::Result<()> {
        let db = interface_model::db::ModelDb {};
        let sources = self.models();
        for (key, src) in &sources {
            let file = src
                .url
                .rsplit('/')
                .next()
                .filter(|f| !f.ends_with(".tar.gz") && !f.ends_with(".zip"))
                .unwrap_or("libstable-diffusion")
                .to_string();
            let file = if *key == "sd" {
                libloading::library_filename("stable-diffusion")
                    .to_string_lossy()
                    .into_owned()
            } else {
                file
            };
            log::info!("qwen_edit prefetch: {key} -> {file}");
            db.get("inpainter", "qwen_edit", &file, &src.url, &src.hash)
                .with_context(|| format!("qwen_edit prefetch failed for {key}"))?;
        }
        Ok(())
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
                "model_uncensored",
                ModelSource {
                    url: "https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized/resolve/79d823a994650dd1d9ba3222f2950a4cc088570a/qwen-image-2.1-step90000-Q4_K_M.gguf",
                    hash: "05be65dea694885d0e81e783b172e68cf8d6a36a1143f778138df31f0cc81c3d",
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

/// One generation window per bar GROUP: inflate by CONTEXT, merge overlaps, cap
/// component count (else one union box). Each window keeps its own scale later
/// — a whole-page mask union must never be crushed into one 1024px latent, that
/// turned faces into blank hallucinations at page scale.
#[cfg(test)]
mod tests {
    use super::*;
    use interface_image::Mask;

    fn bars(w: usize, h: usize, rects: &[(usize, usize, usize, usize)]) -> Mask {
        let mut data = vec![0u8; w * h];
        for &(x0, y0, x1, y1) in rects {
            for y in y0..y1 {
                for x in x0..x1 {
                    data[y * w + x] = 255;
                }
            }
        }
        Mask {
            width: w as u16,
            height: h as u16,
            data,
        }
    }

    #[test]
    fn a_bar_stack_is_one_window_when_grouped() {
        // two bars 26px apart (gap) on a 300x300 page
        let m = bars(300, 300, &[(100, 100, 140, 106), (100, 132, 140, 138)]);
        let solo = mask_windows(&m, 300, 300, 0, 0);
        let grouped = mask_windows(&m, 300, 300, 0, 32);
        assert_eq!(solo.len(), 2, "ungrouped: one window per bar");
        assert_eq!(grouped.len(), 1, "group_px=32 merges a 26px gap");
        let c = &grouped[0];
        assert!(
            c.x <= 100 && c.y <= 100 && c.x + c.w >= 140 && c.y + c.h >= 138,
            "grouped window must still cover both bars, got {:?}",
            (c.x, c.y, c.w, c.h)
        );
    }

    #[test]
    fn distant_bars_stay_in_separate_windows() {
        let m = bars(400, 400, &[(20, 20, 60, 26), (300, 300, 340, 306)]);
        assert_eq!(mask_windows(&m, 400, 400, 0, 32).len(), 2);
    }

    #[test]
    fn context_pads_the_group_box_and_clamps_to_the_page() {
        let m = bars(100, 100, &[(0, 0, 20, 6)]);
        let c = &mask_windows(&m, 100, 100, 40, 0)[0];
        assert_eq!(c.x, 0);
        assert_eq!(c.y, 0);
        assert_eq!(c.w, 60);
        assert_eq!(c.h, 46);
    }
}

fn mask_windows(mask: &Mask, iw: u32, ih: u32, context: u32, group_px: u32) -> Vec<Crop> {
    let w = mask.width as usize;
    let h = mask.height as usize;
    let on = |i: usize| mask.data[i] > 127;
    // Grow the mask by group_px/2 px (multi-source BFS layers), label the grown
    // set, then take the bbox of the ORIGINAL mask pixels inside each label:
    // a stack of bars (or a broken ring of bars) becomes ONE region instead of
    // one region per bar. Mirrors the GROUP_DISTANCE grouping in the Koharu
    // fork's decensor stage; 0 keeps the old per-component windows.
    let r = (group_px / 2).min(32);
    let mut grown = vec![false; w * h];
    let mut frontier: Vec<usize> = Vec::new();
    for i in 0..(w * h) {
        if on(i) {
            grown[i] = true;
            frontier.push(i);
        }
    }
    if frontier.is_empty() {
        return Vec::new();
    }
    for _ in 0..r {
        let mut next: Vec<usize> = Vec::new();
        for &p in &frontier {
            let px = (p % w) as isize;
            let py = (p / w) as isize;
            for (dx, dy) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                let nx = px + dx;
                let ny = py + dy;
                if nx < 0 || ny < 0 || nx as usize >= w || ny as usize >= h {
                    continue;
                }
                let ni = ny as usize * w + nx as usize;
                if !grown[ni] {
                    grown[ni] = true;
                    next.push(ni);
                }
            }
        }
        frontier = next;
        if frontier.is_empty() {
            break;
        }
    }
    let mut seen = vec![false; w * h];
    let mut stack: Vec<usize> = Vec::new();
    let mut boxes: Vec<(u32, u32, u32, u32)> = Vec::new(); // x0,y0,x1,y1
    for sy in 0..h {
        for sx in 0..w {
            let si = sy * w + sx;
            if seen[si] || !grown[si] {
                continue;
            }
            seen[si] = true;
            stack.push(si);
            let mut min_x = u32::MAX;
            let mut min_y = u32::MAX;
            let mut max_x = 0u32;
            let mut max_y = 0u32;
            while let Some(p) = stack.pop() {
                let px = (p % w) as u32;
                let py = (p / w) as u32;
                if on(p) {
                    min_x = min_x.min(px);
                    min_y = min_y.min(py);
                    max_x = max_x.max(px);
                    max_y = max_y.max(py);
                }
                for (dx, dy) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                    let nx = px as isize + dx;
                    let ny = py as isize + dy;
                    if nx < 0 || ny < 0 || nx as usize >= w || ny as usize >= h {
                        continue;
                    }
                    let ni = ny as usize * w + nx as usize;
                    if !seen[ni] && grown[ni] {
                        seen[ni] = true;
                        stack.push(ni);
                    }
                }
            }
            if min_x == u32::MAX {
                continue; // grown pixels only, no mask pixel in this group
            }
            boxes.push((
                min_x.saturating_sub(context),
                min_y.saturating_sub(context),
                (max_x + context + 1).min(iw),
                (max_y + context + 1).min(ih),
            ));
        }
    }
    if boxes.is_empty() {
        return Vec::new();
    }
    // merge overlapping windows, but only while the merged box still fits one
    // generation window — unbounded chaining re-merged the whole page into a
    // single 1200px crop, defeating the per-component strategy
    loop {
        let mut merged: Vec<(u32, u32, u32, u32)> = Vec::new();
        let mut changed = false;
        for b in boxes.drain(..) {
            let mut b = b;
            let mut i = 0;
            while i < merged.len() {
                let o = merged[i];
                if b.0 < o.2 && o.0 < b.2 && b.1 < o.3 && o.1 < b.3 {
                    let nb = (b.0.min(o.0), b.1.min(o.1), b.2.max(o.2), b.3.max(o.3));
                    if (nb.2 - nb.0).max(nb.3 - nb.1) <= WINDOW {
                        b = nb;
                        merged.remove(i);
                        changed = true;
                    } else {
                        i += 1;
                    }
                } else {
                    i += 1;
                }
            }
            merged.push(b);
        }
        boxes = merged;
        if !changed {
            break;
        }
    }
    if boxes.len() > MAX_WINDOWS {
        boxes = vec![boxes.iter().fold(
            (u32::MAX, u32::MAX, 0, 0),
            |a, &b| (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3)),
        )];
    }
    boxes
        .into_iter()
        .map(|(x, y, x1, y1)| {
            let x = x.min(iw.saturating_sub(1));
            let y = y.min(ih.saturating_sub(1));
            Crop {
                x,
                y,
                w: (x1.saturating_sub(x)).max(16).min(iw - x),
                h: (y1.saturating_sub(y)).max(16).min(ih - y),
            }
        })
        .collect()
}

/// Separable 3x3 average; used to feather a window's paste alpha.
fn box_blur(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut tmp = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let (mut s, mut n) = (0f32, 0f32);
            for dx in [-1isize, 0, 1] {
                let xx = x as isize + dx;
                if xx >= 0 && (xx as usize) < w {
                    s += src[y * w + xx as usize];
                    n += 1.0;
                }
            }
            tmp[y * w + x] = s / n;
        }
    }
    let mut dst = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let (mut s, mut n) = (0f32, 0f32);
            for dy in [-1isize, 0, 1] {
                let yy = y as isize + dy;
                if yy >= 0 && (yy as usize) < h {
                    s += tmp[yy as usize * w + x];
                    n += 1.0;
                }
            }
            dst[y * w + x] = s / n;
        }
    }
    dst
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
    async fn release_weights(&self) {
        let mut slot = self.ctx.lock().await;
        if slot.take().is_some() {
            log::info!("qwen_edit: sd.cpp context released (VRAM handed back)");
        }
    }
    async fn inpaint(
        &self,
        image: &RawImage,
        mask: Mask,
        options: InpainterOptions,
        _: &Arc<dyn interface_image::ImageOp + Send + Sync>,
    ) -> anyhow::Result<RawImage> {
        let iw = image.width as u32;
        let ih = image.height as u32;
        let windows = mask_windows(
            &mask,
            iw,
            ih,
            options.context.unwrap_or(CONTEXT),
            options.group_px.unwrap_or(0),
        );
        if windows.is_empty() {
            return Err(anyhow!("empty mask for diffusion inpaint"));
        }

        // 1. Resolve (and lazily download) every file, then open the context
        //    exactly once per process.
        // The first diffusion call decides the transformer variant for the
        // whole process (sd.cpp contexts are process-wide; swapping weights
        // at runtime does not reliably free VRAM). Later calls with a
        // different variant reuse what is loaded and log it.
        let want_uncensored = options.variant.as_deref() == Some("uncensored")
            || std::env::var("SUIREN_QWEN_VARIANT").as_deref() == Ok("uncensored");
        let model_key = if want_uncensored {
            "model_uncensored"
        } else {
            "model"
        };
        let mut slot = self.ctx.lock().await;
        if slot.is_some()
            && want_uncensored != self.uncensored.load(std::sync::atomic::Ordering::Relaxed)
        {
            log::warn!(
                "qwen_edit: variant {:?} requested but process already loaded the other transformer",
                options.variant
            );
        }
        let ctx = match slot.as_ref() {
            Some(c) => c.clone(),
            None => {
                let opened = async move {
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
                            one(model_key)?,
                            one("text_encoder")?,
                            one("vision")?,
                            one("vae")?,
                            one("sd")?,
                        ))
                    })??
                };
                self.uncensored
                    .store(want_uncensored, std::sync::atomic::Ordering::Relaxed);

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
                }
                .await
                .context("diffusion setup (model download / sd.cpp context)")?;
                *slot = Some(opened.clone());
                opened
            }
        };
        drop(slot);

        // 2. per-window loop: each window keeps its own scale (small regions
        //    stay near 1:1), references the CURRENT output (earlier windows'
        //    repairs included as context), and pastes back only inside its
        //    mask with a feathered alpha so edges stop reading as jagged cuts.
        let ctx = ctx.clone();
        let prompt = options
            .prompt
            .clone()
            .filter(|p| !p.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_PROMPT.to_owned());
        let seed_base = rand_seed();
        let m = std::sync::Arc::new(mask);
        let n_windows = windows.len();
        log::info!("diffusion inpaint: {n_windows} window(s)");
        let mut out = image.clone();
        for (n, crop) in windows.into_iter().enumerate() {
            let scale = (WINDOW as f64 / crop.w.max(crop.h) as f64).min(1.0);
            let gw = (((crop.w as f64 * scale) as u32) / 16 * 16).max(64);
            let gh = (((crop.h as f64 * scale) as u32) / 16 * 16).max(64);

            let img = out.clone();
            let reference = spawn_blocking!(move || -> anyhow::Result<image::RgbImage> {
                let full = img.to_image()?;
                let region = full.crop_imm(crop.x, crop.y, crop.w, crop.h);
                Ok(region.to_rgb8())
            })??;

            // sd.cpp generation, serialized process-wide
            let seed = seed_base.wrapping_add(n as u32);
            let base = ImageParams::new(prompt.clone())
                .negative_prompt(
                    options
                        .negative
                        .clone()
                        .filter(|n| !n.trim().is_empty())
                        .unwrap_or_else(|| DEFAULT_NEGATIVE.to_owned()),
                )
                .size(gw, gh)
                .references(vec![reference]);
            let params = if self.uncensored.load(std::sync::atomic::Ordering::Relaxed) {
                base.cfg(FULL_CFG)
                    .sample_method(SampleMethod::Euler)
                    .steps(FULL_STEPS)
                    .vae_tile(VAE_TILE)
                    .seed(seed as i64)
                    .count(1)
            } else {
                base.cfg(1.0)
                    .sample_method(SampleMethod::Euler)
                    .steps(STEPS)
                    .sigmas(&SIGMAS)
                    .vae_tile(VAE_TILE)
                    .seed(seed as i64)
                    .count(1)
            };
            let started = std::time::Instant::now();
            log::info!(
                "diffusion generate {}/{}: {}x{} (crop {}x{} @ {},{}) seed={}",
                n + 1,
                n_windows,
                gw,
                gh,
                crop.w,
                crop.h,
                crop.x,
                crop.y,
                seed
            );
            let ctx = ctx.clone();
            let edited = tokio::task::spawn_blocking(move || -> anyhow::Result<image::RgbImage> {
                // NOTE: no Turn here — koharu-diffusion's Context::generate
                // takes the process-wide ggml turn itself, and that mutex is
                // NOT reentrant: taking it here deadlocked every generation.
                let out = ctx
                    .generate(&params)
                    .map_err(|e| anyhow!("sd.cpp generation failed: {e}"))?;
                let edited = out
                    .into_iter()
                    .next()
                    .ok_or_else(|| anyhow!("sd.cpp returned no image"))?;
                Ok(edited.into_rgb8())
            })
            .await??;
            log::info!(
                "diffusion window {}/{} done in {:?}",
                n + 1,
                n_windows,
                started.elapsed()
            );

            let prev = out;
            let m = m.clone();
            out = spawn_blocking!(move || -> anyhow::Result<RawImage> {
                let edited = image::imageops::resize(
                    &edited,
                    crop.w,
                    crop.h,
                    FilterType::Lanczos3,
                );
                let aw = crop.w as usize;
                let ah = crop.h as usize;
                let mut alpha = vec![0f32; aw * ah];
                for y in 0..ah {
                    let gy = (crop.y as usize + y).min(ih as usize - 1);
                    for x in 0..aw {
                        let gx = (crop.x as usize + x).min(iw as usize - 1);
                        alpha[y * aw + x] =
                            if m.data[gy * m.width as usize + gx] > 127 { 1.0 } else { 0.0 };
                    }
                }
                for _ in 0..2 {
                    alpha = box_blur(&alpha, aw, ah);
                }
                let mut data = prev.data; // RGB, 3 bytes/px, row-major
                for y in 0..crop.h {
                    let gy = crop.y + y;
                    if gy >= ih {
                        continue;
                    }
                    for x in 0..crop.w {
                        let gx = crop.x + x;
                        if gx >= iw {
                            continue;
                        }
                        let a = alpha[y as usize * aw + x as usize];
                        if a <= 0.01 {
                            continue;
                        }
                        let e = edited.get_pixel(x, y).0;
                        let di = (gy as usize * iw as usize + gx as usize) * 3;
                        if a >= 0.99 {
                            data[di] = e[0];
                            data[di + 1] = e[1];
                            data[di + 2] = e[2];
                        } else {
                            for c in 0..3 {
                                data[di + c] =
                                    (data[di + c] as f32 * (1.0 - a) + e[c] as f32 * a) as u8;
                            }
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
        }
        Ok(out)
    }
}

fn rand_seed() -> u32 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| (d.subsec_nanos() ^ (d.as_secs() as u32)) % 100_000_000)
        .unwrap_or(42)
}
