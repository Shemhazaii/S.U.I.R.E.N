use interface_ocr::QuadrilateralInfo;
use log::{debug, info};
use textline_merge::TextBlock;

use crate::{
    settings::{OCRSettings, TranslatorSettings},
    setup::Models,
};

impl Models {
    pub fn run_textline_merge(
        &self,
        textlines: &[QuadrilateralInfo],
        width: u16,
        height: u16,
        config: &OCRSettings,
        config2: &TranslatorSettings,
        edges: Option<&textline_merge::BalloonEdges>,
    ) -> anyhow::Result<Vec<TextBlock>> {
        assert!(!textlines.is_empty());
        info!("Run Textline Merge: {} textlines in", textlines.len());
        let blocks = textline_merge::dispatch_main(
            textlines,
            width,
            height,
            config.post_processing.min_text_length,
            config.post_processing.prob,
            config2.filter_lang.iter().map(|v| v.0).collect(),
            &config.post_processing.filter_text,
            &self.lang_detector,
            edges,
        )?;
        info!("Textline Merge: {} blocks out", blocks.len());
        for b in &blocks {
            debug!(
                "  block {} lines font~{} text={:?}",
                b.lines.len(),
                b.font_size,
                b.text.chars().take(30).collect::<String>()
            );
        }
        Ok(blocks)
    }
}
