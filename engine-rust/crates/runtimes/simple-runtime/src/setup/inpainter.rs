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
    pub fn new() -> Self {
        let mut items = HashMap::new();
        let providers = Arc::new(all_providers());
        // lama_large & lama_mpe are FFC models whose aten FFT nodes have no
        // CUDA EP kernels: the CUDA EP splits the graph and stitches it back
        // with ~288 Memcpy sync nodes, which runs far SLOWER than plain CPU
        // (measured 30-75 s/page vs 4.5 s). Pin them to CPU (empty provider
        // list); lama_aot is conv-only and genuinely benefits from CUDA.
        let cpu_only: Arc<Vec<base_util::onnx::Providers>> = Arc::new(Vec::new());
        for key in Inpainter::iter() {
            let inpainter = match key {
                Inpainter::LamaAot => {
                    // allow:clone
                    Box::new(lama_aot::LamaLargeInpainter::new(providers.clone())) as InpainterType
                }
                Inpainter::LamaLarge => {
                    // allow:clone
                    Box::new(lama_large::LamaLargeInpainter::new(cpu_only.clone())) as InpainterType
                }
                Inpainter::LamaMpe => {
                    // allow:clone
                    Box::new(lama_mpe::LamaLargeInpainter::new(cpu_only.clone())) as InpainterType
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
