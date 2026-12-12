use interface_detector::{DefaultOptions, PreprocessorOptions};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use strum_macros::EnumIter;

#[derive(
    Serialize, Deserialize, Default, EnumIter, Hash, PartialEq, Eq, Copy, Clone, JsonSchema, Debug,
)]
pub enum Detector {
    #[default]
    DBNet,
    // DBNetConvNext,
    Paddle,
    Ctd,
    /// RF-DETR comic-layout model: whole-object text/onomatopoeia/bubble/
    /// panel detection (Apache-2.0 koharu-layout-highres ONNX).
    RfDetr,
}

#[derive(Serialize, Deserialize, Default, JsonSchema)]
#[serde(default)]
pub struct DetectorSettings {
    /// Text detector used for creating a text mask from an image, DO NOT use craft for manga, it\'s not designed for it
    pub detector: Detector,
    /// General Options to apply before detection
    pub preprocessor: PreprocessorOptions,
    /// Detector specific options
    pub options: DefaultOptions,
    /// SFX fallback: when the primary pass finds NO text areas on a page,
    /// rerun the same detector at lowered thresholds to catch hand-drawn
    /// sound effects/onomatopoeia, keeping only dense-ink text-sized
    /// candidates. Gated to zero-area pages, so normal pages pay nothing.
    #[serde(default = "sfx_pass_default")]
    pub sfx_pass: bool,
    /// SFX style-match: onomatopoeia-flagged blocks get their lettering
    /// re-typeset in a bundled face chosen by the font-style classifier.
    /// false = they follow the global font like every other block.
    #[serde(default = "sfx_style_default")]
    pub sfx_style: bool,
    /// Koharu-style review gate: detected areas whose detector confidence
    /// sits BELOW this value are not masked/OCR'd/translated — the original
    /// art survives and the area is emitted as a placeholder TextBlock
    /// (skip_translate, empty text) so a human can handle it in the editor.
    /// 0.0 = disabled (everything auto-lettered, legacy behavior).
    #[serde(default)]
    pub review_below: f32,
    // todo: skip mask generation
}

fn sfx_pass_default() -> bool {
    true
}

fn sfx_style_default() -> bool {
    true
}
