use interface_image::RawImage;
use interface_model::Model;

/// Options carried per call (models are built once at startup, settings
/// arrive with every job).
#[derive(Debug, Clone)]
pub struct ColorizeOptions {
    /// Working size in pixels, as the side of a square of the same area as
    /// the page. Models learn at a fixed size; colors drift as it grows.
    pub size: u32,
    /// Restore the page's solid ink over the model's result, keeping lines
    /// sharp no matter how soft the model drew them.
    pub keep_ink: bool,
    // ---- reference-guided (Flux2Klein) knobs; ignored without a reference ----
    /// Prompt text; the reference LoRA expects the `mngclranm` trigger
    /// first, followed by any profile-derived color instructions.
    pub prompt: String,
    /// LoRA multiplier (model card: 0.8-1.0).
    pub lora_weight: f64,
    /// Sampling steps (accepted baseline on the undistilled base: 20).
    pub steps: u32,
    /// Classifier-free guidance (accepted baseline: 5.0).
    pub cfg: f64,
    /// Generation seed; 0 = pick a random one.
    pub seed: i64,
}

impl Default for ColorizeOptions {
    fn default() -> Self {
        Self {
            size: 512,
            keep_ink: true,
            prompt: String::new(),
            lora_weight: 1.0,
            steps: 20,
            cfg: 5.0,
            seed: 0,
        }
    }
}

#[async_trait::async_trait]
pub trait Colorizer: Model {
    /// Paint a black-and-white page in color. Callers pass the cleaned,
    /// lettering-free page so the model never colors text.
    async fn colorize(
        &self,
        image: &RawImage,
        options: &ColorizeOptions,
    ) -> anyhow::Result<RawImage>;

    /// Reference-guided coloring: `references` are colored images the
    /// model should map character/outfit colors from. The default just
    /// ignores them — models without a reference input (manga-light)
    /// stay honest about what they actually consume.
    async fn colorize_with_reference(
        &self,
        image: &RawImage,
        references: &[RawImage],
        options: &ColorizeOptions,
    ) -> anyhow::Result<RawImage> {
        let _ = references;
        self.colorize(image, options).await
    }
}
