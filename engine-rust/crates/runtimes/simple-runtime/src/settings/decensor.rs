use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug, JsonSchema)]
#[serde(default)]
/// Pre-pipeline censor-bar removal (decensor): heuristic detection of stacked
/// solid black bars, then a diffusion edit-model pass that redraws what they
/// cover. Runs before detection so OCR/inpaint never see bar pixels.
pub struct DecensorSettings {
    /// Master switch; off keeps pages untouched.
    pub enabled: bool,
    /// Which diffusion model redraws the bars. `Flux2Klein` runs
    /// FLUX.2-klein-9B with the bar-removal LoRA at 8 full-strength steps
    /// (Urakatsu's recipe) and measured >= `QwenEdit` on every decensor
    /// control (2026-12-14 A/B), so it is the default; `QwenEdit` stays
    /// selectable for installs that skip the ~11 GB on-demand FLUX weights.
    /// Only one sd.cpp context can be resident at a time, so the stage hands
    /// VRAM back when it finishes and the lettering inpainter loads its own
    /// model afterwards.
    pub backend: crate::settings::Inpainter,
    /// Load the uncensored Qwen-Image fine-tune for the job's diffusion
    /// context (needed for the model to actually redraw censored anatomy).
    pub use_uncensored: bool,
    /// Edit instruction; the engine's decensor default is used when empty.
    pub prompt: Option<String>,
    /// Instruction for PAPER-WHITE censor strokes (the white-stroke detector
    /// finds bars no dark-bar prompt describes); engine default when empty.
    pub white_prompt: Option<String>,
    /// Negative instruction override; engine default when empty.
    pub negative: Option<String>,
    /// Cost ceiling: at most this many stacked bar regions per page are
    /// redrawn (largest regions win).
    pub max_regions: usize,
    /// How far the repaint mask reaches past the detected bar pixels.
    pub dilate_px: u32,
    /// Page-space context kept around each bar stack in the edit window.
    /// Wider context lets the model continue lineart/tone instead of
    /// filling white (the close-up failure mode).
    pub window_context: u32,
    /// Gap (page px) under which separate bars are sent to the model as ONE
    /// crop. 0 sends every bar as its own window (more calls, and the model
    /// never sees the whole stack it has to continue).
    pub bar_group_px: u32,
    /// Use the Er0mangaSeg ONNX segmentor (models/er0manga/) instead of the
    /// stacked-bar heuristic; falls back to the heuristic when the model is
    /// missing or fails.
    pub seg_model: bool,
    /// Class-1 probability cutoff for the segmentor mask.
    pub seg_threshold: f64,
    /// Also repaint mosaic/pixelation censoring (`seg_mosaic` detector).
    /// Off by default: it fires on some uncensored screentone fields and only
    /// catches fine mosaics reliably.
    pub seg_mosaic: bool,
}

impl Default for DecensorSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            // FLUX.2-klein is the default (measured >= QwenEdit on all
            // controls, 2026-12-14); its weights stay a ~11 GB on-demand
            // download, QwenEdit is the no-download fallback.
            backend: crate::settings::Inpainter::Flux2Klein,
            use_uncensored: true,
            prompt: None,
            white_prompt: None,
            negative: None,
            max_regions: 12,
            dilate_px: 6,
            window_context: 288,
            // 32 px mirrors the gap the Koharu fork's decensor stage uses to
            // group a bar stack into one crop; measured on the GT set that is
            // the difference between ~12 single-bar windows and a few stacks.
            bar_group_px: 32,
            // Segmentor on by default: on a 37-page / 37-bar-cluster set it
            // finds 0.38-0.46 of the clusters vs 0.05 for the stacked-bar
            // heuristic (still heuristic-only when the model is missing).
            seg_model: true,
            // 0.35 measured best on the 37-page set: recall 0.41 vs 0.38 at
            // 0.5 with the same false-positive area (0.0037 vs 0.0036).
            seg_threshold: 0.35,
            seg_mosaic: false,
        }
    }
}
