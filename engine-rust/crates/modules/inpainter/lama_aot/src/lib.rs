use std::{ops::Deref, sync::Arc};

use base_util::onnx::{new_session, Providers};
use interface_image::{ImageOp, Interpolation, Mask, RawImage, RawImageCow};
use interface_inpainter::{Inpainter, InpainterOptions};
use interface_model::{
    impl_model_helpers, impl_model_load_helpers, Model, ModelLoad, ModelRead, ModelSource,
    ModelWrap,
};
use maplit::hashmap;
use ndarray::{ArrayView4, Axis};
use ort::{inputs, session::RunOptions, value::Tensor};
use ort_parallel::AsyncSessionPool;
use util::{
    lama::{lama_add_border, lama_resize_image},
    spawn_blocking,
};

pub struct LamaLargeInpainter {
    model: ModelWrap<AsyncSessionPool>,
    providers: Arc<Vec<Providers>>,
}

impl LamaLargeInpainter {
    pub fn new(providers: Arc<Vec<Providers>>) -> Self {
        Self {
            model: Default::default(),
            providers,
        }
    }
}

#[async_trait::async_trait]
impl ModelLoad for LamaLargeInpainter {
    impl_model_load_helpers!(model, AsyncSessionPool);

    async fn reload(&self) -> anyhow::Result<ModelRead<'_, Self::T>> {
        let p = self.download_model("model", "model.onnx").await?;
        let model = Some(AsyncSessionPool::commit_from_file(
            new_session(&self.providers)?,
            &p,
            10,
        )?);
        *self.model.write().await = model;
        Ok(self.get_model().await.expect("load model before"))
    }
}
impl Model for LamaLargeInpainter {
    impl_model_helpers!("inpainter", "lama_aot", model);

    fn models(&self) -> std::collections::HashMap<&'static str, interface_model::ModelSource> {
        hashmap! {"model" => ModelSource{ url: "https://github.com/frederik-uni/manga-image-translator-rust/releases/download/lama_aot/model.onnx", hash: "###" }}
    }
}

/// Context kept around each masked lettering inside an inpaint window
/// (Koharu `windows.rs` CONTEXT).
const WINDOW_CONTEXT: u16 = 256;
/// Overlap between split tiles when one window exceeds the model's side.
const TILE_OVERLAP: u16 = 256;

/// A window the model repaints, page coordinates, exclusive end.
#[derive(Clone, Copy, Debug)]
struct Window {
    x0: u16,
    y0: u16,
    x1: u16,
    y1: u16,
}

/// Plan page-scale windows over the mask: connected components -> grown
/// boxes -> merged overlaps. A window no wider/taller than the model's
/// side needs NO downscale, so the model repaints at the page's own scale.
/// (A whole page fitted to one megapixel blurs glyph reconstruction —
/// Koharu learned the same and windows its inpainter; see windows.rs.)
fn plan_windows(mask: &Mask, side: u16) -> Vec<Window> {
    let (w, h) = (mask.width as usize, mask.height as usize);
    // 4-connected component AABBs over mask pixels.
    let mut seen = vec![false; w * h];
    let mut boxes: Vec<(usize, usize, usize, usize)> = Vec::new(); // x0,y0,x1,y1 excl
    let mut stack: Vec<usize> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if seen[i] || mask.data[i] < 127 {
                continue;
            }
            let (mut x0, mut y0, mut x1, mut y1) = (x, y, x + 1, y + 1);
            stack.push(i);
            seen[i] = true;
            while let Some(p) = stack.pop() {
                let (py, px) = (p / w, p % w);
                x0 = x0.min(px);
                y0 = y0.min(py);
                x1 = x1.max(px + 1);
                y1 = y1.max(py + 1);
                for (dy, dx) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                    let (ny, nx) = (py as isize + dy, px as isize + dx);
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                        continue;
                    }
                    let q = ny as usize * w + nx as usize;
                    if !seen[q] && mask.data[q] >= 127 {
                        seen[q] = true;
                        stack.push(q);
                    }
                }
            }
            boxes.push((x0, y0, x1, y1));
        }
    }
    // Grow by context and clamp.
    let ctx = WINDOW_CONTEXT as usize;
    let mut rects: Vec<(usize, usize, usize, usize)> = boxes
        .into_iter()
        .map(|(x0, y0, x1, y1)| {
            (
                x0.saturating_sub(ctx),
                y0.saturating_sub(ctx),
                (x1 + ctx).min(w),
                (y1 + ctx).min(h),
            )
        })
        .collect();
    // Merge overlapping rects until stable (few components per page).
    loop {
        let mut merged = false;
        'outer: for i in 0..rects.len() {
            for j in (i + 1)..rects.len() {
                let (a, b) = (rects[i], rects[j]);
                if a.0 < b.2 && b.0 < a.2 && a.1 < b.3 && b.1 < a.3 {
                    let m = (
                        a.0.min(b.0),
                        a.1.min(b.1),
                        a.2.max(b.2),
                        a.3.max(b.3),
                    );
                    rects[i] = m;
                    rects.swap_remove(j);
                    merged = true;
                    break 'outer;
                }
            }
        }
        if !merged {
            break;
        }
    }
    // Split anything past the model side into overlapping tiles.
    let side = side as usize;
    let ov = TILE_OVERLAP as usize;
    let step = side.saturating_sub(ov).max(1);
    let mut windows = Vec::new();
    for (x0, y0, x1, y1) in rects {
        let xs: Vec<usize> = if x1 - x0 <= side {
            vec![x0]
        } else {
            let mut v = Vec::new();
            let mut x = x0;
            while x < x1 {
                v.push(x);
                if x + side >= x1 {
                    break;
                }
                x += step;
            }
            v
        };
        let ys: Vec<usize> = if y1 - y0 <= side {
            vec![y0]
        } else {
            let mut v = Vec::new();
            let mut y = y0;
            while y < y1 {
                v.push(y);
                if y + side >= y1 {
                    break;
                }
                y += step;
            }
            v
        };
        for &wx0 in &xs {
            for &wy0 in &ys {
                windows.push(Window {
                    x0: wx0 as u16,
                    y0: wy0 as u16,
                    x1: (wx0 + side).min(x1) as u16,
                    y1: (wy0 + side).min(y1) as u16,
                });
            }
        }
    }
    windows
}

fn crop_image(image: &RawImage, win: Window) -> RawImage {
    let ch = image.channels as usize;
    let sw = image.width as usize;
    let w = (win.x1 - win.x0) as usize;
    let h = (win.y1 - win.y0) as usize;
    let mut data = Vec::with_capacity(w * h * ch);
    for y in (win.y0 as usize)..(win.y1 as usize) {
        let row = y * sw * ch + (win.x0 as usize) * ch;
        data.extend_from_slice(&image.data[row..row + w * ch]);
    }
    RawImage {
        width: w as u16,
        height: h as u16,
        channels: image.channels,
        data,
    }
}

fn crop_mask(mask: &Mask, win: Window) -> Mask {
    let sw = mask.width as usize;
    let w = (win.x1 - win.x0) as usize;
    let h = (win.y1 - win.y0) as usize;
    let mut data = Vec::with_capacity(w * h);
    for y in (win.y0 as usize)..(win.y1 as usize) {
        let row = y * sw + (win.x0 as usize);
        data.extend_from_slice(&mask.data[row..row + w]);
    }
    Mask {
        width: w as u16,
        height: h as u16,
        data,
    }
}

#[async_trait::async_trait]
impl Inpainter for LamaLargeInpainter {
    async fn inpaint(
        &self,
        image: &interface_image::RawImage,
        mask: interface_image::Mask,
        options: InpainterOptions,
        img_processor: &Arc<dyn ImageOp + Send + Sync>,
    ) -> anyhow::Result<interface_image::RawImage> {
        if !mask.data.iter().any(|v| *v >= 127) {
            return Ok(image.clone());
        }
        if image.width.max(image.height) > options.inpainting_size {
            return self
                .inpaint_windowed(image, mask, options, img_processor)
                .await;
        }
        self.inpaint_single(image, mask, &options, img_processor)
            .await
    }
}

impl LamaLargeInpainter {
    /// One model pass; every side already fits the model (no downscale).
    async fn inpaint_single(
        &self,
        image: &interface_image::RawImage,
        mask: interface_image::Mask,
        options: &InpainterOptions,
        img_processor: &Arc<dyn ImageOp + Send + Sync>,
    ) -> anyhow::Result<interface_image::RawImage> {
        let ho = image.height;
        let wo = image.width;
        let (image, mask, w, h, new_w, new_h) = spawn_blocking!(|| {
            let (image, mask) =
                lama_resize_image(image.view(), mask, options.inpainting_size, img_processor)?;
            let mut image = image.to_owned();
            let h = image.height;
            let w = image.width;
            image = interface_inpainter::remove_mask_area(image, &mask);

            let (image, mask, new_w, new_h) = lama_add_border(image, mask, img_processor);

            let mask = mask
                .as_nd()?
                .mapv(|v| if v >= 127 { 1.0f32 } else { 0.0f32 })
                .insert_axis(Axis(0))
                .insert_axis(Axis(0));
            let image = image
                .as_ndarray()
                .unwrap()
                .permuted_axes((2, 0, 1))
                .mapv(|v| v as f32 / 255.0)
                .insert_axis(Axis(0));
            let image = Tensor::from_array(image)?;
            let mask = Tensor::from_array(mask)?;
            Ok::<_, anyhow::Error>((image, mask, w, h, new_w, new_h))
        })??;

        let model = self.load().await?;
        let model = model.deref();
        let opt = RunOptions::new()?;
        let out = model
            .run_async(inputs! {"image"=> image, "mask"=> mask}, &opt)
            .await?;
        let img = spawn_blocking!(|| {
            let out: ArrayView4<f32> = out[0].try_extract_array()?.into_dimensionality()?;
            let img_inpainted = out
                .remove_axis(Axis(0))
                .permuted_axes((1, 2, 0))
                .mapv(|v| (v * 255.0) as u8);
            let mut img_inpainted = RawImageCow::from(img_inpainted.view());
            if new_h != h || new_w != w {
                img_inpainted =
                    RawImageCow::Owned(img_processor.remove_border(img_inpainted.view(), w, h));
            }
            if h != ho || w != wo {
                img_inpainted = RawImageCow::Owned(img_processor.resize(
                    img_inpainted.view(),
                    wo,
                    ho,
                    Interpolation::Bicubic,
                )?);
            }
            Ok::<_, anyhow::Error>(img_inpainted.to_owned())
        })??;

        Ok(img)
    }

    /// Koharu-style windowed pass: repaint each window at the page's own
    /// scale, keep the result UNDER the mask only (Koharu: "LaMa's redraw
    /// is kept under the mask"), so balloon outlines and clean art outside
    /// the mask never go through the model.
    async fn inpaint_windowed(
        &self,
        image: &interface_image::RawImage,
        mask: interface_image::Mask,
        options: InpainterOptions,
        img_processor: &Arc<dyn ImageOp + Send + Sync>,
    ) -> anyhow::Result<interface_image::RawImage> {
        let windows = spawn_blocking!(|| {
            let m = mask.clone();
            Ok::<_, anyhow::Error>(plan_windows(&m, options.inpainting_size))
        })??;
        log::info!(
            "lama_aot: windowed inpaint at page scale ({} windows, page {}x{})",
            windows.len(),
            image.width,
            image.height
        );
        let mut out = image.clone();
        for win in windows {
            if win.x1 <= win.x0 || win.y1 <= win.y0 {
                continue;
            }
            let sub_img = crop_image(image, win);
            let sub_mask = crop_mask(&mask, win);
            if !sub_mask.data.iter().any(|v| *v >= 127) {
                continue;
            }
            let res = self
                .inpaint_single(&sub_img, sub_mask.clone(), &options, img_processor)
                .await?;
            let ch = out.channels as usize;
            let ow = out.width as usize;
            let sw = res.width as usize;
            let hh = (win.y1 - win.y0) as usize;
            let ww = (win.x1 - win.x0) as usize;
            for y in 0..hh {
                for x in 0..ww {
                    if sub_mask.data[y * ww + x] < 127 {
                        continue;
                    }
                    let s = (y * sw + x) * ch;
                    if s + ch > res.data.len() {
                        continue;
                    }
                    let d = ((win.y0 as usize + y) * ow + (win.x0 as usize + x)) * ch;
                    if d + ch > out.data.len() {
                        continue;
                    }
                    out.data[d..d + ch].copy_from_slice(&res.data[s..s + ch]);
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use interface_image::{CpuImageProcessor, Mask, RawImage};
    use ndarray::Array2;

    use super::*;

    #[tokio::test]
    async fn test_inpaint() {
        let img = RawImage::new("./imgs/232265329-6a560438-e887-4f7f-b6a1-a61b8648f781.png")
            .expect("Failed to load image");
        let img = RawImage::from(img);
        let img_processor =
            Arc::new(CpuImageProcessor::default()) as Arc<dyn ImageOp + Send + Sync>;
        let mask: Array2<u8> = ndarray_npy::read_npy("../lama_large/mask.npy").unwrap();
        let mask = Mask::from(mask);
        let inp = LamaLargeInpainter::new(Arc::new(vec![]));
        let v = inp
            .inpaint(&Arc::new(img), mask, Default::default(), &img_processor)
            .await
            .unwrap();
        v.to_image().unwrap().save("inpainted.png").unwrap()
    }
}
