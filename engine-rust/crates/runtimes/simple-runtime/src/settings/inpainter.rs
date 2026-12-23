use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use strum_macros::EnumIter;

#[derive(
    Serialize, Deserialize, Default, EnumIter, Hash, PartialEq, Eq, Copy, Clone, JsonSchema, Debug,
)]
pub enum Inpainter {
    /// Adaptive routing (docs/adaptive-inpaint-routing.md): the router
    /// resolves the model + cascade per call and records why it chose them
    /// (`6_route.json` on the pipeline path). P2 policy = LaMa Large with the
    /// full model-free cascade; per-region classification and evaluation-
    /// driven escalation land in P3+. Manual picks below always win.
    Auto,
    LamaAot,
    /// LaMa Large — quality pick, user default since 2026-12.
    #[default]
    LamaLarge,
    LamaMpe,
    /// Diffusion edit model via external ComfyUI sidecar (Qwen-Image-2.1)
    QwenEdit,
    /// FLUX.2-klein-9B censor-bar decensor via sd.cpp (bar LoRA, 8 steps)
    Flux2Klein,
    /// FLUX.3 Image Klein (5.6B distilled editor) via sd.cpp: same masked-
    /// crop reference recipe, 16 steps CFG 1, NO LoRA (none exists for this
    /// architecture yet) and ~7 GB of weights vs ~11 GB for the 9B.
    Flux3Klein,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct InpainterSettings {
    /// Inpainting model to use
    pub inpainter: Inpainter,
    /// Size of image used for inpainting (too large will result in OOM)
    pub inpainting_size: u16,
    /// If no ai is used for inpainting than use this color
    pub inpaint_color: [u8; 3],
    /// this is not the mask that is given to the inpainter, but what part of the inpainted image should be extracted(overlayed on the orignal image)
    pub mask: Mask,
    /// Fill lettering on flat paper or smooth gradients without the inpainting
    /// model (tiered cleanup). Only regions whose surroundings
    /// are busy still go to the model; a page whose every region is easy skips
    /// the model entirely.
    #[serde(default = "tiered_cleanup_default")]
    pub tiered_cleanup: bool,
    /// Extra text instruction for prompt-capable (diffusion) inpainters;
    /// LaMa variants ignore it.
    #[serde(default)]
    pub prompt: Option<String>,
    /// Weight variant of the chosen model. Only QwenEdit has one today
    /// ("uncensored" = chatrlabs Omni weights); diffusion inpainters with a
    /// single pinned model (FLUX.2-klein) and LaMa ignore it.
    #[serde(default)]
    pub variant: Option<String>,
    /// Run the inpainting model in page-scale windows around the masked regions
    /// instead of one whole-page resized pass. Windows merge when
    /// they touch; if they would not be cheaper than a page pass, the page pass
    /// is used anyway.
    #[serde(default = "windowed_inpaint_default")]
    pub windowed_inpaint: bool,
    /// Koharu's generative-fill shape: with an edit model (Qwen-Edit / FLUX),
    /// run the windowed path instead of one page pass, and keep each redrawn
    /// window whole rather than only its masked pixels. Off by default — the
    /// diffusion sidecars cost minutes per window. Requires layout instances
    /// (windows are clamped to panel objects before the model touches them).
    #[serde(default = "edit_windows_default")]
    pub edit_windows: bool,
}

fn tiered_cleanup_default() -> bool {
    true
}

fn windowed_inpaint_default() -> bool {
    true
}

fn edit_windows_default() -> bool {
    false
}
#[derive(Serialize, Deserialize, JsonSchema, Default)]
pub enum Mask {
    /// The detected mask needs to be refined to remove artifacts when inpainting. Its alsmost a perfect match to the actual letters, but does contain some noise
    Mask,
    /// The refined mask is used for inpainting, but a bit more dilated & without the noise
    #[default]
    RefinedMask,
    /// this is cuts out the parts which are in both mask and refined mask(filters noise)
    Both,
}

impl Default for InpainterSettings {
    fn default() -> Self {
        Self {
            inpainter: Default::default(),
            inpainting_size: 2048,
            inpaint_color: [255; 3],
            mask: Default::default(),
            prompt: None,
            variant: None,
            tiered_cleanup: true,
            windowed_inpaint: true,
            edit_windows: false,
        }
    }
}
