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
    /// Load the uncensored Qwen-Image fine-tune for the job's diffusion
    /// context (needed for the model to actually redraw censored anatomy).
    pub use_uncensored: bool,
    /// Edit instruction; the engine's decensor default is used when empty.
    pub prompt: Option<String>,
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
            use_uncensored: true,
            prompt: None,
            negative: None,
            max_regions: 12,
            dilate_px: 6,
            window_context: 288,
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
