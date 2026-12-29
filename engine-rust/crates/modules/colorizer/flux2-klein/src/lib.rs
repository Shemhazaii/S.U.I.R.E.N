//! FLUX.2-klein-base-9B + thedeoxen manga-colorization-by-reference LoRA.
//!
//! The fixed coloring pairing (never swap it for another model):
//! base `black-forest-labs/FLUX.2-klein-base-9B` (Q4_K_M GGUF from
//! unsloth/FLUX.2-klein-base-9B-GGUF) with the RefControl-family LoRA
//! `thedeoxen/FLUX.2-klein-9B-manga-colorization-by-reference-LORA`
//! (`manga_colorization.safetensors`, trigger `mngclranm`, card weight
//! 0.8-1.0). The LoRA consumes exactly TWO images — the B/W page as the
//! first, ONE colored reference board as the second — so projects with
//! many references compose them into a single board upstream, never N
//! separate model inputs.
//!
//! Runtime is the SAME sd.cpp stack as the flux2_klein inpainter: same
//! pinned `libstable-diffusion.so`, same Qwen3-8B text encoder and
//! flux2 VAE, same `int8(true)` CUDA policy (the accepted 8 GB-card
//! configuration). Weights resolve through ModelDb under
//! `models/inpainter/flux2_klein/` — deliberately the inpainter's folder,
//! so the four shared files (TE, VAE, sd lib, plus nothing else) are the
//! SAME on-disk files, never a second multi-GB copy. Only the base
//! transformer GGUF and the color LoRA are new files in that folder.
//!
//! Accepted baseline recipe (bench V6, see the repo docs): undistilled
//! base, Euler, ~20 steps at CFG 5.0, LoRA at full strength, NO pinned
//! sigmas (the base keeps its own flow schedule — the 8-step ladder and
//! distilled-28-step variants belong to the DISTILLED model the inpainter
//! uses, not this one). Generation sizes stay 16-aligned and modest; the
//! caller (simple-runtime) crops per panel and composites, this module
//! only ever sees crop + board.

use std::{collections::HashMap, path::PathBuf, sync::Arc};

use anyhow::{anyhow, Context};
use async_trait::async_trait;
use interface_colorizer::{ColorizeOptions, Colorizer};
use interface_image::RawImage;
use interface_model::{Model, ModelSource};
use suiren_diffusion::{ContextParams, ImageParams, Lora, SampleMethod, VaeFormat};
use tokio::sync::Mutex;
use util::spawn_blocking;

// Linux CUDA build links CUDA 13 runtime libs; AppImage packaging bundles
// them. Same pinned tarball (and "###" skip-hash rule) as the inpainter.
#[cfg(all(target_os = "linux", not(feature = "vulkan")))]
const SD_ASSET: &str = concat!(
    "https://github.com/koharu-rs/diffusion/releases/download/master-1206-",
    "baf0da0",
    "/x86_64-unknown-linux-gnu-cuda.tar.gz"
);
#[cfg(all(target_os = "linux", feature = "vulkan"))]
const SD_ASSET: &str = concat!(
    "https://github.com/koharu-rs/diffusion/releases/download/master-1206-",
    "baf0da0",
    "/x86_64-unknown-linux-gnu-vulkan.tar.gz"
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

pub struct Flux2KleinColorizer {
    loaded: Arc<Mutex<bool>>,
    /// One sd.cpp context process-wide, same etiquette as every diffusion
    /// module here: only one module holds a context at a time, and it is
    /// released when the coloring job ends to hand VRAM back on an 8 GB
    /// card. Dropping the last clone runs sd_ctx_free.
    ctx: Arc<Mutex<Option<suiren_diffusion::Context>>>,
    lora: Arc<Mutex<Option<PathBuf>>>,
}

impl Default for Flux2KleinColorizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Flux2KleinColorizer {
    pub fn new() -> Self {
        Self {
            loaded: Arc::new(Mutex::new(true)),
            ctx: Arc::new(Mutex::new(None)),
            lora: Arc::new(Mutex::new(None)),
        }
    }
}

#[async_trait]
impl Model for Flux2KleinColorizer {
    fn name(&self) -> &'static str {
        // ModelDb folder is shared with the inpainter on purpose (see the
        // module docs); this name only labels logs.
        "flux2_klein_color"
    }
    fn kind(&self) -> &'static str {
        "colorizer"
    }
    fn models(&self) -> HashMap<&'static str, ModelSource> {
        HashMap::from([
            (
                // The UNDISTILLED base — the LoRA is trained on it (its
                // front-matter base_model is FLUX.2-klein-base-9B). The
                // inpainter's distilled klein GGUF stays in this folder
                // untouched; it is simply not listed here.
                "base_model",
                ModelSource {
                    url: "https://huggingface.co/unsloth/FLUX.2-klein-base-9B-GGUF/resolve/62ede6c5d20015b63112603ae59b556ca75f5bc9/flux-2-klein-base-9b-Q4_K_M.gguf",
                    hash: "e251d3b2dcd7a2b954754763252a388f0c8fcb992fc5b243d041aa97a3c81668",
                },
            ),
            (
                "color_lora",
                ModelSource {
                    url: "https://huggingface.co/thedeoxen/FLUX.2-klein-9B-manga-colorization-by-reference-LORA/resolve/f12718f072b6f3d0067c5bccedc5a479bf518685/manga_colorization.safetensors",
                    hash: "1206d0e28425e7a5323231e6501a65f5b64dcf7b1108e0749e8cb9f40e1c7ff8",
                },
            ),
            (
                // Identical pins to the inpainter module — same URL, same
                // hash, so ModelDb recognizes the files already on disk.
                "text_encoder",
                ModelSource {
                    url: "https://huggingface.co/unsloth/Qwen3-8B-GGUF/resolve/a6adef130ffb23ddaf1a62fec9dced968c9bc482/Qwen3-8B-Q4_K_M.gguf",
                    hash: "120307ba529eb2439d6c430d94104dabd578497bc7bfe7e322b5d9933b449bd4",
                },
            ),
            (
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
                    hash: "###",
                },
            ),
        ])
    }
    async fn unload(&self) {
        let mut slot = self.ctx.lock().await;
        if slot.take().is_some() {
            *self.loaded.lock().await = false;
            log::info!("flux2_klein_colorizer: sd.cpp context released (VRAM handed back)");
        }
    }
    async fn loaded_(&self) -> bool {
        *self.loaded.lock().await
    }
    async fn reload_(&self) -> anyhow::Result<()> {
        *self.loaded.lock().await = true;
        Ok(())
    }
}

/// ModelDb stores sources under the URL basename; the sd library tarball
/// unpacks to the platform lib name next to the weights (same rule as the
/// inpainter module).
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

/// Pick the ggml device; override with SUIREN_SD_DEVICE, "cpu" to force CPU.
fn device() -> Option<String> {
    match std::env::var("SUIREN_SD_DEVICE").ok().as_deref() {
        Some("cpu") => None,
        Some(d) => Some(d.to_owned()),
        None => Some("CUDA0".to_owned()),
    }
}

/// Long-side cap for the generation canvas, 512..=2048 (default 1152).
fn grid_cap() -> u32 {
    std::env::var("SUIREN_COLOR_MAX_SIDE")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|v| (512..=2048).contains(v))
        .unwrap_or(1152)
}

fn fit_size_at(w: u32, h: u32, cap: u32) -> (u32, u32) {
    let scale = (cap as f64 / w.max(h) as f64).min(1.0);
    let (mut fw, mut fh) = (
        (w as f64 * scale).round().max(16.0) as u32,
        (h as f64 * scale).round().max(16.0) as u32,
    );
    fw = fw.div_ceil(16) * 16;
    fh = fh.div_ceil(16) * 16;
    (fw, fh)
}

/// Floor of free VRAM required before a klein canvas is handed to sd.cpp
/// (SUIREN_COLOR_MIN_FREE_MIB overrides; 0 disables the guard).
const COLOR_MIN_FREE_MIB: u64 = 1200;

fn min_free_mib() -> u64 {
    std::env::var("SUIREN_COLOR_MIN_FREE_MIB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(COLOR_MIN_FREE_MIB)
}

/// Free VRAM on the first CUDA device, or None when it cannot be asked
/// (no nvidia-smi, non-NVIDIA box) — the guard then stays out of the way
/// rather than blocking work.
fn free_vram_mib() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()?
        .trim()
        .parse::<u64>()
        .ok()
}

/// Poll the card until `floor` MiB are free, up to ~15 s. A stage teardown
/// needs a second to land, and sd.cpp's own abort at the bottom of the card
/// is not catchable — waiting is the only cheap protection.
async fn wait_for_free_vram(floor: u64) -> Option<u64> {
    let mut last = None;
    for attempt in 0..6u32 {
        let free = tokio::task::spawn_blocking(free_vram_mib)
            .await
            .unwrap_or(None);
        match free {
            None => return None,
            Some(free) => {
                if free >= floor {
                    return Some(free);
                }
                last = Some(free);
                if attempt < 5 {
                    log::info!(
                        "klein coloring: only {free} MiB free, waiting for the card to clear ({}/6)",
                        attempt + 1
                    );
                    tokio::time::sleep(std::time::Duration::from_secs(3)).await;
                }
            }
        }
    }
    last
}

/// Whether a generation failure came from the allocator — the only kind a
/// smaller canvas can fix. sd.cpp reports these as ggml ERROR lines plus a
/// status reason, e.g. "ggml_backend_cuda_alloc_buffer: ... out of memory",
/// "failed to reserve graph buffers", "flux segment ... workspace allocation".
fn is_alloc_failure(text: &str) -> bool {
    let t = text.to_ascii_lowercase();
    t.contains("out of memory")
        || t.contains("alloc")
        || t.contains("reserve")
        || t.contains("graph buffer")
        || t.contains("workspace")
        || t.contains("cuda")
}

/// Round generation sizes up to the 16-aligned latent grid; cap the long
/// side so the latent + activations fit an 8 GB card alongside the
/// requantized weights (the caller feeds panel-sized crops, rarely near
/// the cap; whole-page runs shrink instead of dying).
fn fit_size(w: u32, h: u32) -> (u32, u32) {
    // One input image survived 1536 on the 8 GB card; the reference pass
    // feeds TWO full-context images (page + board) and CFG doubles the
    // branch activations — 1536 then OOM-aborts inside ggml CUDA alloc
    // (core: ggml_cuda_error -> pool_vmm::alloc). Cap the two-image
    // canvas; SUIREN_COLOR_MAX_SIDE lets bigger cards open up.
    fit_size_at(w, h, grid_cap())
}

#[async_trait]
impl Colorizer for Flux2KleinColorizer {
    async fn colorize(
        &self,
        _image: &RawImage,
        _options: &ColorizeOptions,
    ) -> anyhow::Result<RawImage> {
        Err(anyhow!(
            "flux2_klein coloring is reference-conditioned: call colorize_with_reference \
             with a colored reference board (the LoRA's second input)"
        ))
    }

    async fn colorize_with_reference(
        &self,
        image: &RawImage,
        references: &[RawImage],
        options: &ColorizeOptions,
    ) -> anyhow::Result<RawImage> {
        let reference = references
            .first()
            .ok_or_else(|| anyhow!("flux2_klein coloring needs exactly one composed reference board"))?;
        if references.len() > 1 {
            log::warn!(
                "flux2_klein coloring: {} references given, only the first (composed board) is consumed",
                references.len()
            );
        }

        // 0. The card must have room before sd.cpp is handed anything. At the
        //    bottom of an 8 GB card sd.cpp does NOT return an error: it
        //    aborts inside cublasCreate ("CUDA error: the resource allocation
        //    failed", ggml-cuda.cu:114) and the whole engine process dies —
        //    uncatchable, and until the desktop supervisor existed it took the
        //    whole app's model layer with it. Measure, wait briefly, refuse
        //    politely instead of aborting.
        let floor = min_free_mib();
        if floor > 0 {
            if let Some(free) = wait_for_free_vram(floor).await {
                if free < floor {
                    return Err(anyhow!(
                        "klein coloring needs at least {floor} MiB free on the GPU, only {free} MiB is available — \
                         let the running stages finish (or close the other GPU user) and retry"
                    ));
                }
            }
        }

        // 1. Resolve weights once per process, then keep the context until
        //    unload. Downloads and context-open are blocking → off-runtime.
        let mut slot = self.ctx.lock().await;
        let (ctx, lora) = match slot.as_ref() {
            Some(c) => {
                let lora = self
                    .lora
                    .lock()
                    .await
                    .clone()
                    .ok_or_else(|| anyhow!("color LoRA path lost with the context"))?;
                (c.clone(), lora)
            }
            None => {
                let (opened, lora) = async {
                    let (base, llm, vae, lora, lib) = {
                        let db = interface_model::db::ModelDb {};
                        let sources = self.models();
                        let one = |key: &str| -> anyhow::Result<PathBuf> {
                            let src = sources
                                .get(key)
                                .ok_or_else(|| anyhow!("missing model source {key}"))?;
                            let file = db_file(key, src.url);
                            // Shared folder with the inpainter: never a
                            // second copy of the TE/VAE/sd files.
                            db.get("inpainter", "flux2_klein", &file, &src.url, &src.hash)
                        };
                        spawn_blocking!(move || -> anyhow::Result<_> {
                            Ok((
                                one("base_model")?,
                                one("text_encoder")?,
                                one("vae")?,
                                one("color_lora")?,
                                one("sd")?,
                            ))
                        })??
                    };

                    suiren_diffusion_sys::load(&[&lib])
                        .map_err(|e| anyhow!("cannot load stable-diffusion library {lib:?}: {e}"))?;

                    let open = |dev: Option<String>,
                                base: PathBuf,
                                llm: PathBuf,
                                vae: PathBuf|
                     -> anyhow::Result<suiren_diffusion::Context> {
                        let mut opts = ContextParams::new(base)
                            .llm(llm)
                            .vae(vae)
                            .vae_format(VaeFormat::Flux2)
                            .mmap(std::env::var("SUIREN_SD_MMAP").as_deref() == Ok("1"))
                            .int8(true);
                        if let Some(d) = dev {
                            opts = opts.device(d);
                        }
                        suiren_diffusion::Context::load(&opts)
                            .map_err(|e| anyhow!("sd.cpp context open failed: {e}"))
                    };
                    let dev = device();
                    log::info!("opening sd.cpp FLUX.2-klein-BASE-9B coloring context (device {:?})", dev);
                    let (b2, l2, va2) = (base.clone(), llm.clone(), vae.clone());
                    let opened = tokio::task::spawn_blocking(move || match open(dev.clone(), b2, l2.clone(), va2.clone()) {
                        Ok(c) => Ok(c),
                        Err(e) => {
                            log::warn!("device open failed ({e:#}); retrying default device");
                            open(None, base, llm, vae)
                        }
                    })
                    .await??;
                    log::info!("sd.cpp FLUX.2-klein-base-9B coloring context ready");
                    Ok::<_, anyhow::Error>((opened, lora))
                }
                .await
                .context("diffusion setup (model download / sd.cpp context)")?;
                *self.lora.lock().await = Some(lora.clone());
                *slot = Some(opened.clone());
                (opened, lora)
            }
        };
        drop(slot);

        // 2. Target + board as RGB. The grid is chosen per attempt in (4).
        let to_rgb = |img: &RawImage| -> anyhow::Result<image::RgbImage> {
            image::RgbImage::from_raw(img.width as u32, img.height as u32, img.data.clone())
                .ok_or_else(|| anyhow!("bad image buffer {}x{}", img.width, img.height))
        };
        let target0 = to_rgb(image)?;
        let board0 = to_rgb(reference)?;

        // 3. Generate. The card's trigger first; an empty caller prompt is
        //    not an option — the LoRA stops working when the trigger is
        //    missing (bar-LoRA lesson: free-form prompts weaken it).
        let prompt = if options.prompt.trim().is_empty() {
            "mngclranm".to_owned()
        } else {
            options.prompt.trim().to_owned()
        };
        if !prompt.to_ascii_lowercase().contains("mngclranm") {
            log::warn!("flux2_klein coloring: prompt does not contain the mngclranm trigger");
        }
        let seed = if options.seed != 0 {
            options.seed
        } else {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| (d.subsec_nanos() as i64) ^ (d.as_secs() as i64 * 1000))
                .unwrap_or(42)
        };
        let weight = options.lora_weight.clamp(0.0, 2.0);
        let steps = if options.steps == 0 { 20 } else { options.steps };
        let cfg = if options.cfg <= 0.0 { 5.0 } else { options.cfg };

        // 4. Generate, with a shrink ladder. A whole-page two-image pass
        //    wants a ~5 GB contiguous ggml graph buffer on a card with 8 GB
        //    TOTAL (measured 7197 MiB peak at 832x1152), and unloading the
        //    pipeline's ONNX/TensorRT sessions does not reliably give that
        //    memory back to the driver — their CUDA arenas stay claimed by
        //    the process (measured: 2382 MiB still held after the hand-back,
        //    sd.cpp then died reserving 3938 MiB with 3927 MiB free). So an
        //    allocator refusal retries on a smaller canvas instead of
        //    failing the page: the caller re-fits the render back to the
        //    crop either way, and every shrink is logged with sd.cpp's
        //    reason. Pin one size with SUIREN_COLOR_MAX_SIDE.
        let first = grid_cap();
        let mut caps = vec![first];
        caps.extend(
            [1024u32, 896, 768, 640, 512]
                .into_iter()
                .filter(|c| *c < first),
        );
        let mut last_err: Option<anyhow::Error> = None;
        for cap in caps {
            let (gw, gh) = fit_size_at(image.width as u32, image.height as u32, cap);
            // A failed big attempt can leave the card under the floor as
            // well, so re-measure per attempt: skipping is cheap, the abort
            // is not recoverable.
            if floor > 0 {
                let free = tokio::task::spawn_blocking(free_vram_mib)
                    .await
                    .unwrap_or(None);
                if let Some(free) = free.filter(|f| *f < floor) {
                    let msg =
                        format!("{free} MiB free is below the {floor} MiB floor for a {gw}x{gh} canvas");
                    log::warn!("flux2_klein colorize: {msg}");
                    last_err = Some(anyhow!(msg));
                    continue;
                }
            }
            let board = {
                let board = board0.clone();
                tokio::task::spawn_blocking(move || {
                    image::imageops::resize(&board, gw, gh, image::imageops::FilterType::Lanczos3)
                })
                .await?
            };
            let mut params = ImageParams::new(prompt.clone())
                .size(gw, gh)
                // The edited model consumes ALL input images through
                // `references`: card ordering is image 1 = the black-and-white
                // page being colored, image 2 = the composed color reference.
                // Passing only the board makes klein "edit" the reference and
                // repaint it — the page never conditions the generation.
                .references(vec![target0.clone(), board])
                .cfg(cfg as f32)
                .sample_method(SampleMethod::Euler)
                .steps(steps)
                // No pinned sigmas: the UNDISTILLED base keeps its own flow
                // schedule (the inpainter's 8-sigma ladder is distilled-model
                // policy and produced washed-out color here in the bench).
                .lora(Lora {
                    path: lora.clone(),
                    multiplier: weight as f32,
                    is_high_noise: false,
                })
                .vae_tile(512)
                .seed(seed)
                .count(1);
            if let Some(neg) = std::env::var("SUIREN_COLOR_NEGATIVE").ok().filter(|v| !v.trim().is_empty()) {
                params = params.negative_prompt(neg);
            }

            log::info!(
                "flux2_klein colorize {gw}x{gh} steps={steps} cfg={cfg} lora={weight} seed={seed}"
            );
            let started = std::time::Instant::now();
            let ctx2 = ctx.clone();
            let attempt = tokio::task::spawn_blocking(move || -> anyhow::Result<image::DynamicImage> {
                // NOTE: no Turn here — Context::generate takes the process-wide
                // ggml turn itself and its mutex is NOT reentrant.
                let out = ctx2
                    .generate(&params)
                    // `{e:#}` so sd.cpp's own reason (a ggml CUDA alloc failure,
                    // for instance) reaches the UI instead of the bare wrapper.
                    .map_err(|e| anyhow!("sd.cpp generation failed: {e:#}"))?;
                out.into_iter()
                    .next()
                    .ok_or_else(|| anyhow!("sd.cpp returned no image"))
            })
            .await?;
            match attempt {
                Ok(out) => {
                    log::info!("flux2_klein colorize done in {:?}", started.elapsed());
                    let rgb = out.into_rgb8();
                    return Ok(RawImage {
                        data: rgb.into_raw(),
                        width: gw as u16,
                        height: gh as u16,
                        channels: 3,
                    });
                }
                Err(e) => {
                    let text = format!("{e:#}");
                    // An allocator refusal dies at the graph-buffer reserve,
                    // i.e. within seconds, and sd.cpp leaves the status
                    // reason EMPTY for it (the ggml detail only reaches the
                    // log), so the message alone cannot decide: treat a
                    // failure inside the first minute as "this canvas does
                    // not fit the card" and retry smaller. Anything that
                    // survives into sampling and then fails is a real error
                    // and propagates unchanged.
                    let took = started.elapsed();
                    if !(is_alloc_failure(&text) || took.as_secs() < 60) {
                        return Err(e);
                    }
                    log::warn!(
                        "flux2_klein colorize {gw}x{gh} was refused after {took:?}, retrying on a smaller canvas: {text}"
                    );
                    last_err = Some(e);
                }
            }
        }
        Err(last_err.expect("the ladder always attempts at least one size"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_stay_on_the_16_grid_and_capped() {
        assert_eq!(fit_size(900, 1300), (800, 1152));
        assert_eq!(fit_size(2000, 2800), (832, 1152));
        assert_eq!(fit_size(1000, 1000), (1008, 1008));
        assert_eq!(fit_size(8, 8), (16, 16));
    }

    #[test]
    fn model_files_do_not_collide() {
        let c = Flux2KleinColorizer::new();
        let mut names: Vec<String> = c
            .models()
            .iter()
            .map(|(k, s)| db_file(k, s.url))
            .collect();
        names.sort();
        let unique = names.len();
        names.dedup();
        assert_eq!(unique, names.len(), "ModelDb file names must not collide");
    }
}
