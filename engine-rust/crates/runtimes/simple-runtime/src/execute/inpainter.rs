use std::sync::Arc;

use interface_image::{Mask, RawImage};
use interface_inpainter::InpainterOptions;
use log::info;
use util::spawn_blocking;

use crate::{
    execute::ImageProcessor,
    settings::{self, InpainterSettings},
    setup::Models,
};

impl Models {
    pub async fn run_inpainter(
        &self,
        img: &RawImage,
        original_mask: Mask,
        mask: Mask,
        config: &InpainterSettings,
        ip: &ImageProcessor,
    ) -> anyhow::Result<(RawImage, Mask)> {
        info!("Run Inpainter: {:?}", config.inpainter);
        let mask_ = spawn_blocking!(|| match config.mask {
            settings::Mask::Mask => original_mask,
            settings::Mask::RefinedMask => mask.clone(),
            settings::Mask::Both => ip.mask_func(original_mask, mask.clone(), |f, s| {
                if f > 128 && s > 128 {
                    255
                } else {
                    0
                }
            }),
        })?;
        let plan = if config.tiered_cleanup {
            let p = spawn_blocking!(|| crate::execute::tiered_fill::plan_cleanup(img, &mask))?;
            info!(
                "Tiered cleanup: {} region(s) filled without the model, {} left to it",
                p.easy, p.hard_count
            );
            Some(p)
        } else {
            None
        };

        let inpainted = match plan {
            Some(p) if p.hard_count == 0 => p.base,
            plan => {
                let model_mask = match &plan {
                    Some(p) => p.hard.clone(),
                    None => mask,
                };
                let inpainted = self
                    .get_inpainter(config.inpainter)
                    .inpaint(
                        img,
                        model_mask,
                        InpainterOptions {
                            inpainting_size: config.inpainting_size,
                            color: config.inpaint_color,
                        },
                        &ip,
                    )
                    .await?;
                match plan {
                    // Keep the tier fills; take model pixels only for the hard regions.
                    Some(p) => {
                        let mut out = p.base;
                        for (i, pixel) in out.data.chunks_mut(3).enumerate() {
                            if p.hard.data[i] > 127 {
                                pixel.copy_from_slice(&inpainted.data[i * 3..i * 3 + 3]);
                            }
                        }
                        out
                    }
                    None => inpainted,
                }
            }
        };

        Ok((inpainted, mask_))
    }
}
