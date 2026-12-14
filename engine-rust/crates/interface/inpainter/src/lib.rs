use std::sync::Arc;

use interface_image::{ImageOp, Mask, RawImage};
use interface_model::Model;

#[derive(Clone)]
pub struct InpainterOptions {
    pub inpainting_size: u16,
    pub color: [u8; 3],
    /// Extra instruction for prompt-capable (diffusion) inpainters;
    /// LaMa / color ignore it.
    pub prompt: Option<String>,
    /// Override the diffusion model's default negative prompt; LaMa / color
    /// ignore it.
    pub negative: Option<String>,
    /// Weight variant for prompt-capable models ("uncensored" selects the
    /// uncensored fine-tune of the same architecture). First diffusion call
    /// in the process decides the loaded variant; later differing values log
    /// and reuse the loaded weights. LaMa / color ignore it.
    pub variant: Option<String>,
    /// Page-space context kept around each mask component inside the model's
    /// own window planning; diffusion models only, default is the model's.
    pub context: Option<u32>,
    /// Gap (page px) under which neighbouring mask components are treated as
    /// ONE region for window planning, so a stack of censor bars reaches the
    /// model as a single crop instead of one bar per crop. Diffusion models
    /// only; 0/None keeps per-component windows.
    pub group_px: Option<u32>,
}

impl Default for InpainterOptions {
    fn default() -> Self {
        Self {
            color: [255; 3],
            inpainting_size: 2048,
            prompt: None,
            negative: None,
            variant: None,
            context: None,
            group_px: None,
        }
    }
}

#[async_trait::async_trait]
pub trait Inpainter: Model {
    /// Free the model's GPU/RAM residency without unloading the module; the
    /// next inpaint call reloads it. Cheap for small networks, worthwhile
    /// between stages when another runtime (OCR/detection) needs the VRAM.
    async fn release_weights(&self) {}

    /// Will inpaint into image. This will change the whole image. A cutout of the image still needs to happen afterwards
    async fn inpaint(
        &self,
        image: &RawImage,
        mask: Mask,
        options: InpainterOptions,
        img_processor: &Arc<dyn ImageOp + Send + Sync>,
    ) -> anyhow::Result<RawImage>;
}

pub fn remove_mask_area(image: RawImage, mask: &Mask) -> RawImage {
    colorize_mask_area(image, mask, [0, 0, 0])
}

pub fn colorize_mask_area(mut image: RawImage, mask: &Mask, color: [u8; 3]) -> RawImage {
    assert_eq!(mask.height, image.height, "Invalid mask height");
    assert_eq!(mask.width, image.width, "Invalid mask width");
    assert_eq!(mask.data.len() * 3, image.data.len(), "Invalid mask size");
    let (r, g, b) = (color[0], color[1], color[2]);
    unsafe {
        let mask_data = mask.data.as_ptr();
        let image_data = image.data.as_mut_ptr();

        for i in 0..mask.data.len() {
            if *mask_data.add(i) > 127 {
                let offset = i * 3;
                *image_data.add(offset) = r;
                *image_data.add(offset + 1) = g;
                *image_data.add(offset + 2) = b;
            }
        }
    }
    image
}
