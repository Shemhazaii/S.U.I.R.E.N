use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use strum_macros::EnumIter;

#[derive(
    Serialize, Deserialize, Default, EnumIter, Hash, PartialEq, Eq, Copy, Clone, JsonSchema, Debug,
)]
pub enum Colorizer {
    #[default]
    MangaLight,
    /// FLUX.2-klein-base-9B + thedeoxen manga-colorization-by-reference
    /// LoRA (trigger `mngclranm`). Reference-conditioned: the colored
    /// character/outfit board is the second model input, so per-object
    /// colors (hair, uniform, tie...) follow the project profiles instead
    /// of the model's own palette guesses. Minutes per page, not seconds.
    Flux2Klein,
}

#[derive(Serialize, Deserialize, Default, Clone, JsonSchema)]
#[serde(default)]
pub struct ColorizationSettings {
    /// Paint black-and-white pages in color. None = off; the colorizer runs
    /// after the inpainter, on the cleaned lettering-free page, before the
    /// translated text is drawn.
    pub colorizer: Option<Colorizer>,
    /// Working size in pixels, as the side of a square of the same area as
    /// the page. The model learned at 512; colors drift as it grows.
    pub size: Option<u32>,
    /// Keep the page's solid ink over the color.
    pub keep_ink: Option<bool>,
    /// Match the generated colors to the nearest already-colored page of the
    /// same job (a colored cover, a hand-tinted page) so skin tones, paper
    /// tint and lighting stay consistent chapter-wide. On by default; pages
    /// without any colored sibling color freely.
    pub use_reference: Option<bool>,
    // ---- Flux2Klein-only knobs (ignored by MangaLight) ----
    /// LoRA multiplier; the model card recommends 0.8-1.0, default 1.0.
    pub lora_weight: Option<f64>,
    /// Sampling steps (accepted baseline: 20 on the undistilled base).
    pub steps: Option<u32>,
    /// Classifier-free guidance (accepted baseline: 5.0).
    pub cfg: Option<f64>,
    /// Reproducible seeds; None = random per run (recorded in the job).
    pub seed: Option<i64>,
    /// Color the panel interiors one at a time (rfdetr panel masks) and
    /// composite inside panel borders — the accepted V6 recipe. On by
    /// default for Flux2Klein; off colors the whole page in one pass.
    pub panels: Option<bool>,
    /// Cross-panel identity chain: the first panel's render becomes the
    /// reference for the later panels (project board stays the anchor's
    /// reference). On by default with `panels`.
    pub chain_ref: Option<bool>,
    /// Engine-relative paths of reference images (already-cropped boards,
    /// colored pages). Consumed by the reference-guided colorizer only;
    /// several paths are composed into ONE board, never fed as N images.
    #[serde(default)]
    pub reference_paths: Vec<String>,
    /// Prompt handed to the reference LoRA (must carry the `mngclranm`
    /// trigger; the service prompt builder derives it from the verified
    /// character/outfit profiles). None = bare trigger.
    pub prompt: Option<String>,
}
