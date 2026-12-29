use std::{collections::HashMap, sync::Arc};

use base_util::onnx::all_providers;
use strum::IntoEnumIterator;

use crate::settings::Colorizer;
pub type ColorizerType = Box<dyn interface_colorizer::Colorizer + Send + Sync>;

pub struct Colorizers(HashMap<Colorizer, ColorizerType>);
impl Colorizers {
    pub fn get(&self, colorizer: Colorizer) -> &ColorizerType {
        self.0.get(&colorizer).expect("Colorizer not registered")
    }
    pub fn new() -> Self {
        let mut items = HashMap::new();
        let providers = Arc::new(all_providers());
        for key in Colorizer::iter() {
            let colorizer = match key {
                Colorizer::MangaLight => {
                    Box::new(manga_light::MangaLight::new(providers.clone())) as ColorizerType
                }
                Colorizer::Flux2Klein => {
                    Box::new(flux2_klein_colorizer::Flux2KleinColorizer::new()) as ColorizerType
                }
            };
            items.insert(key, colorizer);
        }
        Colorizers(items)
    }
}
