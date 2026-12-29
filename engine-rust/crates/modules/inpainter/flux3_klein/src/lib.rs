//! Generative inpainter running FLUX.3 Image Klein (5.6B distilled) through
//! stable-diffusion.cpp. It ports the flux2_klein module's recipe (reference-
//! conditioned full-strength generation on the masked crop, paste-back inside
//! the mask) onto the newer model, which is BFL's first open-weights model
//! DESIGNED for instruction editing (up to 10 reference images natively).
//!
//! Differences from the flux2_klein module, all deliberate:
//! - No LoRA. Norian's bar-removal LoRA is trained on FLUX.2-klein-9B; its
//!   per-tensor deltas target flux2 tensor names and cannot load onto the
//!   flux3 architecture (sd.cpp merges LoRAs by exact tensor-name match). FLUX
//!   3 is therefore tested plain: per AtomicChat's measurements the DiT has no
//!   refusal mechanism at all, and whether plain FLUX.3 removes censor bars
//!   cleanly is an empirical question for our eval set, not a filter problem.
//! - 16 steps instead of 8: the upstream sd.cpp model card pins the distilled
//!   Klein at 16 steps CFG 1.0 euler. No pinned custom sigmas: the flux3
//!   scheduler keeps the model's own flow-shift (upstream 6.93) instead of the
//!   Flux2Scheduler table the flux2 run pins.
//! - Much lighter weights than the 9B it complements: Q4_K-class transformer
//!   (~3.7 GB) + Qwen3-VL-4B encoder (~3.7 GB) vs ~11 GB for FLUX.2-klein-9B.
//!   The FLUX.2 VAE is reused unchanged — FLUX.3 officially runs on it, and
//!   BFL's shipped ae.safetensors is byte-identical to the flux2-vae we pin.
//! - No llm_vision / mmproj: references condition the transformer through the
//!   VAE latent path (sd.cpp `-r`), exactly like the flux2 module; the VL
//!   encoder is only the text conditioner.
//! - Weights come from AtomicChat's GGUF repo (imatrix "AD" quant rungs, the
//!   best quality-per-byte at these sizes; the sha256 pins are HF's LFS oids).
//! - Same etiquette as the other diffusion modules: one sd.cpp context per
//!   process, ModelDb lazy download on first use, `release_weights()` frees
//!   the context at the end of every inpaint call (8 GB card rule: no
//!   long-lived GPU runtime across stage boundaries).

use std::{collections::HashMap, path::PathBuf, sync::Arc};

use anyhow::{anyhow, Context};
use image::imageops::FilterType;
use interface_image::{Mask, RawImage};
use interface_inpainter::{Inpainter, InpainterOptions};
use interface_model::{Model, ModelSource};
use suiren_diffusion::{ContextParams, ImageParams, SampleMethod, VaeFormat};
use tokio::sync::Mutex;
use util::spawn_blocking;

/// Release tag of the pinned sd.cpp build (koharu-rs/diffusion). Written in
/// two pieces so secret-redacting file tools never corrupt it. Same build as
/// qwen_edit/flux2_klein: FLUX.3 support lives in the same library (upstream
/// merged it in PR #2143, before this build tag).
const SD_RELEASE_A: &str = "master-1206-";
const SD_RELEASE_B: &str = "baf0da0";

/// Urakatsu's BLACK_PROMPT, kept as the default bar instruction so the
/// decensor class selection (black vs white prompt) behaves identically
/// across flux2_klein and flux3_klein backends.
const DEFAULT_PROMPT: &str = "Remove the black censor bars.";
/// Urakatsu's WHITE_PROMPT, the other censor class; callers select the class
/// by passing it through InpainterOptions::prompt.
pub const WHITE_PROMPT: &str = "Remove the white censor bars.";

/// Denoise window long side; same ~1 MP window budget as flux2_klein — the
/// smaller transformer makes windows no larger, only cheaper.
const WINDOW: u32 = 1024;
/// Page-space context kept around each mask component's window.
const CONTEXT: u32 = 128;
/// More components than this: fall back to one union pass (cost ceiling).
const MAX_WINDOWS: usize = 12;
/// Upstream's distilled-Klein recipe: 16 euler steps at CFG 1.0.
const STEPS: u32 = 16;
/// The distilled Klein runs CFG 1; above 1 sd.cpp also runs the negative
/// pass, about doubling the time.
const TEXT_CFG: f32 = 1.0;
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

pub struct Flux3KleinInpainter {
    loaded: Arc<Mutex<bool>>,
    /// Cleared by release_weights to hand VRAM back (sd_ctx_free runs when
    /// the last clone drops); the next inpaint call reloads it (~seconds).
    /// One sd.cpp context at a time, same as the qwen_edit/flux2_klein
    /// modules — they must never hold contexts side by side.
    ctx: Arc<Mutex<Option<suiren_diffusion::Context>>>,
}

impl Default for Flux3KleinInpainter {
    fn default() -> Self {
        Self::new()
    }
}

impl Flux3KleinInpainter {
    pub fn new() -> Self {
        Self {
            loaded: Arc::new(Mutex::new(true)),
            ctx: Arc::new(Mutex::new(None)),
        }
    }
}

#[async_trait::async_trait]
impl Model for Flux3KleinInpainter {
    fn name(&self) -> &'static str {
        "flux3_klein"
    }
    fn kind(&self) -> &'static str {
        "inpainter"
    }
    fn models(&self) -> HashMap<&'static str, ModelSource> {
        HashMap::from([
            (
                // AtomicChat's imatrix ("AD") Q4_K transformer, 3.7 GB. The
                // 8 GB card budget that made us pick Q4_K_M for the 9B makes
                // this rung an even easier fit; Q5_K/Q8_0 rungs exist in the
                // repo for bigger cards. URL revision-pinned to the repo sha.
                "model",
                ModelSource {
                    url: "https://huggingface.co/AtomicChat/FLUX-3-Image-Klein-GGUF/resolve/b88bc03edf40e24846eaf7270b2ba9c2a9a1637f/FLUX-3-Image-Klein-AD-Q4_K.gguf",
                    hash: "94f36a35a004a5913b214c4adc56b4dc9416634a0db6769468bd7df9b2a4a042",
                },
            ),
            (
                // FLUX.3's text conditioner: Qwen3-VL-4B (NOT the Qwen3-8B
                // used by flux2_klein). The AD-Q6_K rung: the encoder runs
                // once per window while the transformer runs 16 steps, and
                // AtomicChat's measurements show quantizing the encoder down
                // to Q4 moves the pictures more than the model quant does.
                "text_encoder",
                ModelSource {
                    url: "https://huggingface.co/AtomicChat/FLUX-3-Image-Klein-GGUF/resolve/b88bc03edf40e24846eaf7270b2ba9c2a9a1637f/text_encoders/Qwen3-VL-4B-Instruct-AD-Q6_K.gguf",
                    hash: "d90535adc3adaf7fe161d802a4e6580e545a074ec562a16342f0dfad4c058a11",
                },
            ),
            (
                // FLUX.2's VAE — docs/models/flux3.md: "FLUX.3 Image Klein
                // uses a FLUX.3 diffusion transformer, the FLUX.2 VAE". BFL's
                // own ae.safetensors for FLUX.3 is byte-identical (same
                // sha256) to this Comfy-Org copy, so we reuse the flux2 pin.
                "vae",
                ModelSource {
                    url: "https://huggingface.co/Comfy-Org/Flux-2-Klein-9B/resolve/1138ce884c8e977cdacacbe779784fec4426bb3f/split_files/vae/flux2-vae.safetensors",
                    hash: "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3",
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

/// One generation window per mask component (or per GROUP when group_px is
/// set): inflate by CONTEXT, merge overlaps, cap component count (else one
/// union box). Each window keeps its own scale later — a whole-page mask
/// union must never be crushed into one 1024px latent, that turned faces
/// into blank hallucinations at page scale. Ported verbatim from
/// flux2_klein (same windowing law for every diffusion inpainter).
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

    #[test]
    fn model_files_are_named_from_their_urls() {
        let sources = Flux3KleinInpainter::new().models();
        let files: Vec<String> = sources
            .iter()
            .map(|(key, src)| db_file(key, src.url))
            .collect();
        assert!(files.contains(&"FLUX-3-Image-Klein-AD-Q4_K.gguf".to_owned()));
        assert!(files.contains(&"Qwen3-VL-4B-Instruct-AD-Q6_K.gguf".to_owned()));
        assert!(files.contains(&"flux2-vae.safetensors".to_owned()));
        // the sd.cpp tarball lands under the platform library name instead
        let sd = db_file("sd", sources["sd"].url);
        assert!(sd.contains("stable-diffusion"), "library name got {sd}");
        let mut sorted = files.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), files.len(), "ModelDb file names must not collide");
    }

    #[test]
    fn prompt_is_kept_verbatim_and_the_black_bar_default_applies() {
        assert_eq!(pick_prompt(Some(WHITE_PROMPT.to_owned())), WHITE_PROMPT);
        assert_eq!(pick_prompt(Some("  ".to_owned())), DEFAULT_PROMPT);
        assert_eq!(pick_prompt(None), DEFAULT_PROMPT);
    }

    #[test]
    fn windows_are_scaled_onto_the_16px_grid() {
        // a page-sized crop shrinks to the 1024 long side, grid-truncated
        assert_eq!(fit_size(1600, 1200), (1024, 768));
        // a small crop stays near 1:1 but never below one 16px grid block
        assert_eq!(fit_size(50, 30), (64, 64));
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

/// Urakatsu's resize-to-1MP + 16px-grid truncation, in qwen_edit's shape:
/// shrink the window to at most WINDOW on the long side, then floor onto the
/// FLUX.2 VAE/patchifier grid (GRID = 16) — FLUX.3 runs on that same VAE.
fn fit_size(w: u32, h: u32) -> (u32, u32) {
    let scale = (WINDOW as f64 / w.max(h) as f64).min(1.0);
    let gw = (((w as f64 * scale) as u32) / 16 * 16).max(64);
    let gh = (((h as f64 * scale) as u32) / 16 * 16).max(64);
    (gw, gh)
}

/// InpainterOptions::prompt is the instruction for this window and is kept
/// verbatim; blank or absent falls back to the black-bar default.
fn pick_prompt(prompt: Option<String>) -> String {
    prompt
        .filter(|p| !p.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_PROMPT.to_owned())
}

/// The name ModelDb stores a source under: the URL basename for weight files,
/// and the platform library name for the sd.cpp tarball (whose root holds the
/// .so/.dll under that name).
fn db_file(key: &str, url: &str) -> String {
    if key == "sd" {
        return libloading::library_filename("stable-diffusion")
            .to_string_lossy()
            .into_owned();
    }
    url.rsplit('/')
        .next()
        .filter(|f| !f.ends_with(".tar.gz") && !f.ends_with(".zip"))
        .unwrap_or("libstable-diffusion")
        .to_owned()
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
impl Inpainter for Flux3KleinInpainter {
    async fn release_weights(&self) {
        let mut slot = self.ctx.lock().await;
        if slot.take().is_some() {
            log::info!("flux3_klein: sd.cpp context released (VRAM handed back)");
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
        //    exactly once per process. One sd.cpp context at a time (same
        //    etiquette as qwen_edit/flux2_klein): callers release one
        //    module's weights before opening the other's, and this holds
        //    only its own. InpainterOptions::variant is ignored: one pinned
        //    distilled transformer, no variants yet.
        let mut slot = self.ctx.lock().await;
        let ctx = match slot.as_ref() {
            Some(c) => c.clone(),
            None => {
                let opened = async move {
                    let (model, llm, vae, lib) = {
                        let db = interface_model::db::ModelDb {};
                        let sources = self.models();
                        let one = |key: &str| -> anyhow::Result<PathBuf> {
                            let src = sources
                                .get(key)
                                .ok_or_else(|| anyhow!("missing model source {key}"))?;
                            let file = db_file(key, src.url);
                            db.get("inpainter", "flux3_klein", &file, &src.url, &src.hash)
                        };
                        // heavy downloads block; move off the runtime
                        spawn_blocking!(move || -> anyhow::Result<_> {
                            Ok((one("model")?, one("text_encoder")?, one("vae")?, one("sd")?))
                        })??
                    };

                    suiren_diffusion_sys::load(&[&lib])
                        .map_err(|e| anyhow!("cannot load stable-diffusion library {lib:?}: {e}"))?;

                    let open = |dev: Option<String>,
                                model: PathBuf,
                                llm: PathBuf,
                                vae: PathBuf|
                     -> anyhow::Result<suiren_diffusion::Context> {
                        let mut opts = ContextParams::new(model)
                            .llm(llm)
                            // FLUX.2's VAE (FLUX.3's official companion).
                            .vae(vae)
                            .vae_format(VaeFormat::Flux2)
                            // mmap keeps weights page-faulted from disk per step;
                            // on RAM-rich boxes loading them in is far faster.
                            .mmap(std::env::var("SUIREN_SD_MMAP").as_deref() == Ok("1"))
                            // Q4_K already quantizes the transformer; int8
                            // covers the layers sd.cpp requantizes, the same
                            // policy as the other diffusion modules.
                            .int8(true);
                        if let Some(d) = dev {
                            opts = opts.device(d);
                        }
                        suiren_diffusion::Context::load(&opts)
                            .map_err(|e| anyhow!("sd.cpp context open failed: {e}"))
                    };
                    let dev = device();
                    log::info!("opening sd.cpp FLUX.3-klein context (device {:?})", dev);
                    let (m2, l2, va2) = (model.clone(), llm.clone(), vae.clone());
                    let opened = tokio::task::spawn_blocking(move || match open(dev, m2, l2, va2) {
                        Ok(c) => Ok(c),
                        Err(e) => {
                            log::warn!("device open failed ({e:#}); retrying default device");
                            open(None, model, llm, vae)
                        }
                    })
                    .await??;
                    log::info!("sd.cpp FLUX.3-klein context ready");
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
        let prompt = pick_prompt(options.prompt.clone());
        // No default negative unlike qwen_edit: at CFG 1 sd.cpp never runs
        // the negative pass, so an invented one only wastes prompt space.
        let negative = options
            .negative
            .clone()
            .filter(|n| !n.trim().is_empty());
        let seed_base = rand_seed();
        let m = std::sync::Arc::new(mask);
        let n_windows = windows.len();
        log::info!("diffusion inpaint: {n_windows} window(s)");
        let mut out = image.clone();
        for (n, crop) in windows.into_iter().enumerate() {
            let (gw, gh) = fit_size(crop.w, crop.h);

            let img = out.clone();
            let reference = spawn_blocking!(move || -> anyhow::Result<image::RgbImage> {
                let full = img.to_image()?;
                let region = full.crop_imm(crop.x, crop.y, crop.w, crop.h);
                Ok(region.to_rgb8())
            })??;

            // sd.cpp generation, serialized process-wide. Full-strength
            // txt2img on the crop with the crop as its reference: no
            // init_image and no strength — FLUX.3 edit conditioning (up to
            // 10 refs natively); the crop context is what makes the model
            // continue the art instead of inventing a new panel.
            let seed = seed_base.wrapping_add(n as u32);
            let mut params = ImageParams::new(prompt.clone())
                .size(gw, gh)
                .references(vec![reference])
                .cfg(TEXT_CFG)
                .sample_method(SampleMethod::Euler)
                .steps(STEPS)
                // No pinned sigmas (unlike the flux2 run): the flux3
                // scheduler keeps the model's own flow-shift (upstream 6.93).
                .vae_tile(VAE_TILE)
                .seed(seed as i64)
                .count(1);
            if let Some(neg) = &negative {
                params = params.negative_prompt(neg.clone());
            }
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
                // NOTE: no Turn here — suiren-diffusion's Context::generate
                // takes the process-wide ggml turn itself, and that mutex is
                // NOT reentrant: taking it here deadlocked every generation.
                let out = ctx
                    .generate(&params)
                    .map_err(|e| anyhow!("sd.cpp generation failed: {e:#}"))?;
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
