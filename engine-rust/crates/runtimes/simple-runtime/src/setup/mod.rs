mod detector;
mod colorizer;
mod inpainter;
mod ocr;
mod translator;
mod upscaler;
pub use detector::DetectorType;
pub use detector::Detectors;
use interface_translator::LangIdDetector;
pub use upscaler::UpscalerType;
pub use upscaler::Upscalers;

use crate::settings::Detector;
use crate::settings::Inpainter;
use crate::settings::Translator;
use crate::settings::Upscaler;
use crate::settings::OCR;
use crate::setup::colorizer::{ColorizerType, Colorizers};
use crate::settings::Colorizer;
use crate::setup::inpainter::InpainterType;
use crate::setup::inpainter::Inpainters;
use crate::setup::ocr::OCRs;
use crate::setup::ocr::OcrType;
use crate::setup::translator::TranslatorType;
use crate::setup::translator::Translators;

pub struct Models {
    upscalers: Upscalers,
    detectors: Detectors,
    ocrs: OCRs,
    translators: Translators,
    inpainters: Inpainters,
    colorizers: Colorizers,
    pub lang_detector: LangIdDetector,
    /// (source, translation) pairs from pages translated so far in the
    /// current job — the cross-page terminology reference.
    pub translation_history: Vec<(String, String)>,
    /// Last BYOK overrides used for the CustomOpenAi translator, so
    /// post-passes (proofread) can build a translator with the same config.
    pub(crate) custom_openai_cfg: custom_openai::CustomOpenAiConfig,
}

impl Models {
    /// Hand every GPU-resident stage session back to the driver. Stage loads
    /// are lazy, so the next stage just pays a reload; this exists for the
    /// diffusion passes that need the whole card — flux2-klein at page scale
    /// measured 7197 MiB of an 8151 MiB RTX 5060 on this box, and the run
    /// that failed asked ggml for a 5085 MiB graph buffer with only
    /// 4010 MiB free because the pipeline's stages were still resident.
    pub async fn release_stage_gpu(&self) {
        for detector in self.detectors.all() {
            detector.unload().await;
        }
        for ocr in self.ocrs.all() {
            ocr.unload().await;
        }
        for inpainter in self.inpainters.all() {
            inpainter.release_weights().await;
        }
        for upscaler in self.upscalers.all() {
            upscaler.unload().await;
        }
    }

    /// Start the cross-page context fresh (per page-editor rerun, and at the
    /// start of every folder job).
    pub fn reset_translation_history(&mut self) {
        self.translation_history.clear();
    }
    pub fn get_upscaler(&self, upscaler: Upscaler) -> &UpscalerType {
        self.upscalers.get(upscaler)
    }
    pub fn get_detector(&self, detector: Detector) -> &DetectorType {
        self.detectors.get(detector)
    }
    pub fn get_ocr(&self, ocr: OCR) -> &OcrType {
        self.ocrs.get(ocr)
    }
    pub fn get_translator(&mut self, translator: Translator) -> &mut TranslatorType {
        self.translators.get(translator)
    }
    pub fn get_translator_opt(&mut self, translator: Translator) -> Option<&mut TranslatorType> {
        self.translators.try_get(translator)
    }
    pub fn has_translator(&self, translator: Translator) -> bool {
        self.translators.has(translator)
    }
    pub async fn set_custom_openai(
        &mut self,
        base: Option<String>,
        key: Option<String>,
        model: Option<String>,
    ) -> anyhow::Result<()> {
        self.custom_openai_cfg = custom_openai::CustomOpenAiConfig {
            base_url: base.clone(),
            api_key: key.clone(),
            model: model.clone(),
        };
        self.translators.set_custom_openai(base, key, model).await
    }
    pub fn get_inpainter(&self, inpainter: Inpainter) -> &InpainterType {
        self.inpainters.get(inpainter)
    }
    pub fn get_colorizer(&self, colorizer: Colorizer) -> &ColorizerType {
        self.colorizers.get(colorizer)
    }
    pub async fn new(
        max_batch_size_upscaler: usize,
        max_batch_size_ocr: usize,
        fast: bool,
        cuda: bool,
    ) -> Self {
        //TODO: providers based on input
        Models {
            lang_detector: LangIdDetector::new().unwrap(),
            detectors: Detectors::new(),
            upscalers: Upscalers::new(max_batch_size_upscaler, fast),
            inpainters: Inpainters::new(),
            colorizers: Colorizers::new(),
            ocrs: OCRs::new(max_batch_size_ocr),
            translators: Translators::new(cuda).await,
            translation_history: Vec::new(),
            custom_openai_cfg: Default::default(),
        }
    }
}
