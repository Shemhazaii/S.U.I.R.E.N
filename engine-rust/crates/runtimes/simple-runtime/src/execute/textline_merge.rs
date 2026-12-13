use interface_ocr::QuadrilateralInfo;
use log::{debug, info};
use textline_merge::TextBlock;

use crate::{
    settings::{OCRSettings, TranslatorSettings},
    setup::Models,
};

/// Tag each OCR line with the block-level detector area it was recognized
/// from (OCR backends like Hayai reuse the detector's `Arc<Mutex<..>>` for
/// `pos`, so identity is pointer equality). Lines an OCR backend rebuilt
/// (fresh Arc) get unique ids — treated as separate blocks. `None` when the
/// detector is line-level (DBNet & friends): geometric merging stays as-is.
pub(crate) fn detector_regions(
    block_level: bool,
    areas: &[std::sync::Arc<parking_lot::Mutex<interface_detector::textlines::Quadrilateral>>],
    textlines: &[QuadrilateralInfo],
) -> Option<Vec<u32>> {
    if !block_level {
        return None;
    }
    let mut next = areas.len() as u32;
    Some(
        textlines
            .iter()
            .map(|t| match areas.iter().position(|a| std::sync::Arc::ptr_eq(a, &t.pos)) {
                Some(i) => i as u32,
                None => {
                    let id = next;
                    next += 1;
                    id
                }
            })
            .collect(),
    )
}

impl Models {
    pub fn run_textline_merge(
        &self,
        textlines: &[QuadrilateralInfo],
        width: u16,
        height: u16,
        config: &OCRSettings,
        config2: &TranslatorSettings,
        edges: Option<&textline_merge::BalloonEdges>,
        regions: Option<&[u32]>,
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
            regions,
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
