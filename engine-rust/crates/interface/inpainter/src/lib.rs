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
    // The reference LaMa servers (manga-image-translator, Koharu) never hand
    // the model a black hole: they pre-erase with cv2 INPAINT_TELEA. A black
    // fill poisons FFC's global features on small holes over mid-gray art —
    // Large then saturates its output to flat white (255 const) around white
    // swooshes/gutters. TELEA smears the surrounding colors into the hole, so
    // LaMa refines gray→gray instead of pasting white.
    // SUIREN_LAMA_FILL=black restores the old flat-black pre-fill for A/B.
    let black = std::env::var("SUIREN_LAMA_FILL").map(|v| v == "black").unwrap_or(false);
    if !black {
        if let Some(data) = telea_erase(&image, mask) {
            return RawImage { data, width: image.width, height: image.height, channels: 3 };
        }
    }
    colorize_mask_area(image, mask, [0, 0, 0])
}

fn telea_erase(image: &RawImage, mask: &Mask) -> Option<Vec<u8>> {
    use opencv::{core, prelude::*};
    let (w, h) = (image.width as usize, image.height as usize);
    if mask.width as usize != w || mask.height as usize != h || mask.data.len() != w * h {
        return None;
    }
    let mut src = core::Mat::zeros(h as i32, w as i32, core::CV_8UC3).ok()?.to_mat().ok()?;
    let mut msk = core::Mat::zeros(h as i32, w as i32, core::CV_8UC1).ok()?.to_mat().ok()?;
    // Freshly allocated single-block Mats are contiguous (tiered_fill pattern).
    unsafe {
        std::ptr::copy_nonoverlapping(image.data.as_ptr(), src.data_mut(), image.data.len());
        std::ptr::copy_nonoverlapping(mask.data.as_ptr(), msk.data_mut(), mask.data.len());
    }
    let mut dst = core::Mat::default();
    // Same radius the reference servers use (cv2.inpaint(..., 3, TELEA)).
    opencv::photo::inpaint(&src, &msk, &mut dst, 3.0, opencv::photo::INPAINT_TELEA).ok()?;
    if dst.rows() != h as i32 || dst.cols() != w as i32 || dst.channels() != 3 {
        return None;
    }
    let p = dst.data();
    if p.is_null() {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts(p as *const u8, w * h * 3) }.to_vec())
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
