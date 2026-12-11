//! Diffusion-based inpainter backed by a locally-running ComfyUI sidecar
//! running the Qwen-Image-2.1 edit graph (GGUF Q4 + w4a8 encoder).
//!
//! Design notes:
//! - The heavy stack (ComfyUI + ~12 GB of weights) is NOT bundled or
//!   downloaded by the engine. The user sets it up once via
//!   `setup_diffusion.sh`; nothing is fetched unless they choose this
//!   inpainter. Model licenses stay with the upstream repos.
//! - We crop to the union bounding box of the mask (rounded to 16 px),
//!   upload it, ask the edit model to erase text and rebuild the
//!   background, then paste the answer back ONLY inside the mask, so a
//!   hallucinating model can never touch unmasked art.
//! - `prompt` (InpainterOptions::prompt) lets the user steer the edit.

use std::{collections::HashMap, sync::Arc, time::Duration};

use anyhow::{anyhow, bail, Context};
use image::{ImageFormat, ImageReader};
use interface_image::{Mask, RawImage};
use interface_inpainter::{Inpainter, InpainterOptions};
use interface_model::Model;
use tokio::sync::Mutex;
use util::spawn_blocking;

const DEFAULT_BASE_URL: &str = "http://127.0.0.1:8188";
const DEFAULT_PROMPT: &str = "Clean this manga panel: remove ALL text, letters and writing from speech bubbles, boxes and everywhere else, leaving bubbles empty; perfectly reconstruct the background artwork and lineart behind every removed text. Keep every drawing, character, color, border and layout exactly the same. Do not add, translate or render any new text.";
const DEFAULT_NEGATIVE: &str = "text, letters, words, watermark, signature, blurry, extra limbs, low quality";
const MAX_DIM: u32 = 1216;
const STEPS: u32 = 20;
const POLL_SECS: u64 = 3;
const DEADLINE_SECS: u64 = 900;

pub struct QwenEditInpainter {
    base_url: String,
    loaded: Arc<Mutex<bool>>,
}

impl Default for QwenEditInpainter {
    fn default() -> Self {
        Self::new()
    }
}

impl QwenEditInpainter {
    pub fn new() -> Self {
        let base_url = std::env::var("SUIREN_COMFY_URL")
            .unwrap_or_else(|_| DEFAULT_BASE_URL.to_owned())
            .trim_end_matches('/')
            .to_owned();
        Self {
            base_url,
            loaded: Arc::new(Mutex::new(true)),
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
    fn models(&self) -> HashMap<&'static str, interface_model::ModelSource> {
        // External sidecar owns the weights; nothing for ModelDb to manage.
        HashMap::new()
    }
    async fn unload(&self) {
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
    // cap the canvas for 8 GB VRAM
    let scale = (MAX_DIM as f64 / w.max(h) as f64).min(1.0);
    w = ((w as f64 * scale) as u32).max(64);
    h = ((h as f64 * scale) as u32).max(64);
    let w = w - (w % 16);
    let h = h - (h % 16);
    let x0 = x0.min(iw.saturating_sub(w));
    let y0 = y0.min(ih.saturating_sub(h));
    Some(Crop { x: x0, y: y0, w, h })
}

fn build_graph(image_name: &str, prompt: &str, negative: &str, seed: u32) -> serde_json::Value {
    serde_json::json!({
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "qwen_image_2.1-Q4_K.gguf"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_8b_w4a8.safetensors", "type": "qwen_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
        "4": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "5": {"class_type": "TextEncodeQwenImage21", "inputs": {
            "clip": "2", "image": "4", "vae": "3",
            "prompt": prompt, "negative_prompt": negative, "resolution": MAX_DIM
        }},
        "6": {"class_type": "KSampler", "inputs": {
            "model": "1", "positive": ["5", 0], "negative": ["5", 1], "latent_image": ["5", 2],
            "seed": seed, "steps": STEPS, "cfg": 1.0,
            "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0
        }},
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": "3"}},
        "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": "suiren"}}
    })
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

        // 1. crop + resize the page region, encode PNG (CPU work)
        let png = {
            let img = image.clone();
            spawn_blocking!(move || -> anyhow::Result<Vec<u8>> {
                let full = img.to_image()?;
                let cropped = full
                    .crop_imm(crop.x, crop.y, crop.w, crop.h)
                    .resize_exact(crop.w, crop.h, image::imageops::FilterType::Lanczos3);
                let mut buf = Vec::new();
                cropped.write_to(&mut std::io::Cursor::new(&mut buf), ImageFormat::Png)?;
                Ok(buf)
            })??
        };

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .context("http client")?;
        let base = self.base_url.clone();

        // 2. upload crop
        let part = reqwest::multipart::Part::bytes(png)
            .file_name("suiren_crop.png")
            .mime_str("image/png")
            .context("multipart")?;
        let form = reqwest::multipart::Form::new().part("image", part);
        let up: serde_json::Value = client
            .post(format!("{base}/upload/image"))
            .multipart(form)
            .send()
            .await
            .map_err(|e| {
                anyhow!("diffusion sidecar unreachable at {base} (start ComfyUI / setup_diffusion.sh): {e}")
            })?
            .error_for_status()
            .context("upload/image failed")?
            .json()
            .await
            .context("upload/image json")?;
        let image_name = up["name"]
            .as_str()
            .ok_or_else(|| anyhow!("upload/image returned no name: {up}"))?
            .to_owned();

        // 3. queue the edit graph
        let prompt = options
            .prompt
            .clone()
            .filter(|p| !p.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_PROMPT.to_owned());
        let graph = build_graph(&image_name, &prompt, DEFAULT_NEGATIVE, rand_seed());
        let resp: serde_json::Value = client
            .post(format!("{base}/prompt"))
            .json(&serde_json::json!({"prompt": graph, "client_id": "suiren"}))
            .send()
            .await
            .context("POST /prompt")?
            .error_for_status()
            .context("comfy rejected the graph (check ComfyUI log / GGUF node install)")?
            .json()
            .await
            .context("/prompt json")?;
        let prompt_id = resp["prompt_id"]
            .as_str()
            .ok_or_else(|| anyhow!("no prompt_id in /prompt response: {resp}"))?
            .to_owned();
        log::info!("diffusion inpaint queued on comfy: {prompt_id}");

        // 4. poll history
        let start = std::time::Instant::now();
        let output = loop {
            tokio::time::sleep(Duration::from_secs(POLL_SECS)).await;
            let hist: serde_json::Value = client
                .get(format!("{base}/history/{prompt_id}"))
                .send()
                .await
                .context("GET /history")?
                .json()
                .await
                .context("history json")?;
            if let Some(entry) = hist.get(&prompt_id) {
                let status = &entry["status"];
                if status["completed"].as_bool() == Some(false) {
                    bail!("diffusion job failed on comfy: {status}");
                }
                if let Some(img) = entry["outputs"]["images"].get(0) {
                    break img.clone();
                }
            }
            if start.elapsed() > Duration::from_secs(DEADLINE_SECS) {
                bail!("diffusion inpaint timed out after {DEADLINE_SECS}s");
            }
        };

        // 5. fetch the decoded image
        let q = format!(
            "{base}/view?filename={}&subfolder={}&type=output",
            output["filename"].as_str().unwrap_or_default(),
            output["subfolder"].as_str().unwrap_or_default()
        );
        let bytes = client
            .get(&q)
            .send()
            .await
            .context("GET /view")?
            .error_for_status()
            .context("view failed")?
            .bytes()
            .await
            .context("view bytes")?;
        let edited = ImageReader::new(std::io::Cursor::new(bytes.to_vec()))
            .with_guessed_format()
            .context("guess edited format")?
            .decode()
            .context("decode edited")?;

        // 6. paste back strictly inside the mask (raw RGB buffers, no re-encode)
        let orig = image.clone();
        let m = mask;
        let crop2 = crop.clone();
        let result = spawn_blocking!(move || -> anyhow::Result<RawImage> {
            let mut data = orig.data; // RGB, 3 bytes/px, row-major
            let region = edited.resize_exact(
                crop2.w,
                crop2.h,
                image::imageops::FilterType::Lanczos3,
            );
            let editable = region.to_rgb8();
            for y in 0..crop2.h {
                let gy = crop2.y + y;
                if gy >= ih {
                    continue;
                }
                for x in 0..crop2.w {
                    let gx = crop2.x + x;
                    if gx >= iw {
                        continue;
                    }
                    let mi = gy as usize * m.width as usize + gx as usize;
                    if m.data[mi] > 127 {
                        let e = editable.get_pixel(x, y).0;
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
