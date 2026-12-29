use std::{collections::HashMap, sync::Arc};

use base_util::onnx::all_providers;
use strum::IntoEnumIterator;

use crate::settings::Inpainter;
pub type InpainterType = Box<dyn interface_inpainter::Inpainter + Send + Sync>;

pub struct Inpainters(HashMap<Inpainter, InpainterType>);
impl Inpainters {
    pub fn get(&self, inpainter: Inpainter) -> &InpainterType {
        self.0.get(&inpainter).expect("Inpainter not registered")
    }
    pub fn all(&self) -> impl Iterator<Item = &InpainterType> {
        self.0.values()
    }
    pub fn new() -> Self {
        let mut items = HashMap::new();
        let providers = Arc::new(all_providers());
        // lama_large & lama_mpe are FFC models: their DFT nodes have no CUDA
        // EP kernel, so the CUDA EP splits the graph (conv on GPU, FFT on
        // CPU + Memcpy stitches). Whether that beats plain CPU depends
        // entirely on window size — see the corrected note below.
        let cpu_only: Arc<Vec<base_util::onnx::Providers>> = Arc::new(Vec::new());
        // FFC (Large/Mpe) CUDA history, corrected 2212: with BOX masks and
        // 2048 windows the graph split's ~288 Memcpy nodes cost more than the
        // GPU conv saves (30-75 s/page). With the slim pixel-accurate text
        // mask, windows merge small (6 windows / 3.5MP on a busy SFX page)
        // and CUDA-split wins big: 6.0 s vs 39.9 s page CPU, output identical
        // (max diff 8/255). Default to CUDA; SUIREN_LAMA_CPU=1 forces the
        // CPU-pinned behavior for VRAM-tight setups (7B translator + TRT
        // resident).
        let lama_providers = if std::env::var("SUIREN_LAMA_CPU").is_ok() {
            cpu_only.clone()
        } else {
            providers.clone()
        };
        for key in Inpainter::iter() {
            let inpainter = match key {
                // Virtual model id: resolved to a real model by
                // execute::route::selector::resolve_model before any get().
                Inpainter::Auto => continue,
                Inpainter::LamaAot => {
                    // allow:clone
                    Box::new(lama_aot::LamaLargeInpainter::new(providers.clone())) as InpainterType
                }
                Inpainter::LamaLarge => {
                    // allow:clone
                    Box::new(lama_large::LamaLargeInpainter::new(lama_providers.clone()))
                        as InpainterType
                }
                Inpainter::LamaMpe => {
                    // allow:clone
                    Box::new(lama_mpe::LamaLargeInpainter::new(lama_providers.clone()))
                        as InpainterType
                }
                Inpainter::QwenEdit => {
                    Box::new(qwen_edit::QwenEditInpainter::new()) as InpainterType
                }
                Inpainter::Flux2Klein => {
                    Box::new(flux2_klein::Flux2KleinInpainter::new()) as InpainterType
                }
                Inpainter::Flux3Klein => {
                    Box::new(flux3_klein::Flux3KleinInpainter::new()) as InpainterType
                }
            };
            items.insert(key, inpainter);
        }
        Inpainters(items)
    }
}
