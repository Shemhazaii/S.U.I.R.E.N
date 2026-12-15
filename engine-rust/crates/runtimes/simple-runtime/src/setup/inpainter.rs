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
        for key in Inpainter::iter() {
            let inpainter = match key {
                Inpainter::LamaAot => {
                    // allow:clone
                    Box::new(lama_aot::LamaLargeInpainter::new(providers.clone())) as InpainterType
                }
                Inpainter::LamaLarge => {
                    // allow:clone
                    Box::new(lama_large::LamaLargeInpainter::new(providers.clone()))
                        as InpainterType
                }
                Inpainter::LamaMpe => {
                    // allow:clone
                    Box::new(lama_mpe::LamaLargeInpainter::new(providers.clone())) as InpainterType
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
