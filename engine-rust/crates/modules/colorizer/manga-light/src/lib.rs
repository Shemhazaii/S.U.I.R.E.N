// Manga Light Colorizer: a one-pass ONNX colorizer, ported from the
// sharky172 reference inference (see also vendor/Urakatsu's
// providers/colorization/manga_light_colorizer.py).
//
// https://huggingface.co/sharky172/manga-light-colorizer: a FastViT encoder
// and a UNet decoder guided by SAM 2.1 features of the page, as two ONNX
// graphs. The page goes in as gray at the working size, the SAM encoder
// yields two feature levels from it at 1024 square, the generator runs with
// an empty WD14 tag embedding (the release leaves WD14 off), and the result
// comes back at the size of the page.
//
// Weights: CC BY-NC-SA 4.0 — free to use, not for commercial work.
//
// Divergence (as in Urakatsu): the working size keeps the page's shape at
// about the area of a `size` square in sides of a multiple of 32, which
// draws cleaner color on long pages than squeezing into a square. The
// page's solid ink is restored over the result (keep_ink) when asked.

use std::sync::Arc;

use base_util::onnx::{new_session, Providers};
use image::{imageops::{grayscale, resize, FilterType}, ImageBuffer, Rgb};
use interface_colorizer::{ColorizeOptions, Colorizer};
use interface_image::RawImage;
use interface_model::{Model, ModelSource, ModelWrap};
use maplit::hashmap;
use ndarray::{Array2, Array4};
use ort::{inputs, session::RunOptions, value::Tensor};
use ort_parallel::AsyncSessionPool;
use util::spawn_blocking;

const REVISION: &str = "2fb022c4ce55632b7671a1df306f63984928e36a";
const GENERATOR_URL: &str = "https://huggingface.co/sharky172/manga-light-colorizer/resolve/2fb022c4ce55632b7671a1df306f63984928e36a/models/v6_generator.onnx";
const SAM_ENCODER_URL: &str = "https://huggingface.co/sharky172/manga-light-colorizer/resolve/2fb022c4ce55632b7671a1df306f63984928e36a/models/v6_sam_encoder.onnx";
const SAM_SIZE: u32 = 1024;
const MULTIPLE: u32 = 32;
const WD14_SIZE: usize = 1024;
// Page gray levels: at or below INK_SOLID the page's pixel is kept, above
// INK_SOFT the model's. Screentone and gray shading sit above, so they take
// the model's color.
const INK_SOLID: f32 = 48.0;
const INK_SOFT: f32 = 112.0;

pub struct MangaLight {
    generator: ModelWrap<AsyncSessionPool>,
    sam: ModelWrap<AsyncSessionPool>,
    providers: Arc<Vec<Providers>>,
}

impl MangaLight {
    pub fn new(providers: Arc<Vec<Providers>>) -> Self {
        Self {
            generator: Default::default(),
            sam: Default::default(),
            providers,
        }
    }

    async fn load_sessions(&self) -> anyhow::Result<()> {
        let generator = self.download_model("v6-generator", "v6_generator.onnx").await?;
        let sam = self.download_model("v6-sam-encoder", "v6_sam_encoder.onnx").await?;
        let generator =
            AsyncSessionPool::commit_from_file(new_session(&self.providers)?, &generator, 4)?;
        let sam = AsyncSessionPool::commit_from_file(new_session(&self.providers)?, &sam, 2)?;
        *self.generator.write().await = Some(generator);
        *self.sam.write().await = Some(sam);
        Ok(())
    }
}

#[async_trait::async_trait]
impl Model for MangaLight {
    fn name(&self) -> &'static str {
        "manga-light"
    }
    fn kind(&self) -> &'static str {
        "colorizer"
    }
    fn models(&self) -> std::collections::HashMap<&'static str, ModelSource> {
        hashmap! {
            "v6-generator" => ModelSource { url: GENERATOR_URL, hash: "###" },
            "v6-sam-encoder" => ModelSource { url: SAM_ENCODER_URL, hash: "###" },
        }
    }
    async fn unload(&self) {
        *self.generator.write().await = None;
        *self.sam.write().await = None;
    }
    async fn loaded_(&self) -> bool {
        self.generator.read().await.is_some() && self.sam.read().await.is_some()
    }
    async fn reload_(&self) -> anyhow::Result<()> {
        self.load_sessions().await
    }
}

/// The page's shape at about the area of a `size` square, in sides of a
/// multiple of 32 (the encoder's five levels need it).
fn working_size(width: u32, height: u32, size: u32) -> (u32, u32) {
    let scale = size as f64 / ((width as f64) * (height as f64)).sqrt();
    let w = (width as f64 * scale / MULTIPLE as f64).round().max(1.0) as u32 * MULTIPLE;
    let h = (height as f64 * scale / MULTIPLE as f64).round().max(1.0) as u32 * MULTIPLE;
    (w, h)
}

#[async_trait::async_trait]
impl Colorizer for MangaLight {
    async fn colorize(
        &self,
        image: &RawImage,
        options: &ColorizeOptions,
    ) -> anyhow::Result<RawImage> {
        if !self.loaded_().await {
            self.load_sessions().await?;
        }
        let generator = self.generator.read().await;
        let generator = generator.as_ref().expect("loaded above");
        let sam = self.sam.read().await;
        let sam = sam.as_ref().expect("loaded above");

        let page = image.clone().to_image()?.to_rgb8();
        let (w, h) = (page.width(), page.height());
        let (tw, th) = working_size(w, h, options.size.max(MULTIPLE));

        // Gray page at the working size, in [-1, 1], and the SAM encoder's
        // square input, in [0, 1], as the reference inference lays them out.
        let (light, square) = spawn_blocking!(|| -> anyhow::Result<(
            Array4<f32>,
            Array4<f32>,
        )> {
            let gray = grayscale(&page);
            let gray_small = resize(&gray, tw, th, FilterType::Triangle);
            let light = Array4::from_shape_vec(
                (1, 1, th as usize, tw as usize),
                gray_small
                    .iter()
                    .map(|v| *v as f32 / 127.5 - 1.0)
                    .collect(),
            )?;
            let small = resize(&gray_small, SAM_SIZE, SAM_SIZE, FilterType::Triangle);
            let plane: Vec<f32> = small.iter().map(|v| *v as f32 / 255.0).collect();
            let mut square_data = Vec::with_capacity(3 * plane.len());
            for _ in 0..3 {
                square_data.extend_from_slice(&plane);
            }
            let square =
                Array4::from_shape_vec((1, 3, SAM_SIZE as usize, SAM_SIZE as usize), square_data)?;
            Ok((light, square))
        })?
            .map_err(|e| anyhow::anyhow!(e))?;

        let options_run = RunOptions::new()?;

        let square_t = spawn_blocking!(|| Tensor::from_array(square))??;
        let sam_out = sam
            .run_async(inputs! { "rgb_input" => square_t }, &options_run)
            .await?;

        // The two feature levels pass straight from the encoder to the
        // generator.
        let (level0, level1) = spawn_blocking!(|| -> anyhow::Result<(Tensor<f32>, Tensor<f32>)> {
            let level0: ndarray::ArrayD<f32> = sam_out[0].try_extract_array()?.to_owned();
            let level1: ndarray::ArrayD<f32> = sam_out[1].try_extract_array()?.to_owned();
            Ok((Tensor::from_array(level0)?, Tensor::from_array(level1)?))
        })?
            .map_err(|e| anyhow::anyhow!(e))?;

        let light_t = spawn_blocking!(|| Tensor::from_array(light))??;
        let wd14 = Tensor::from_array(Array2::<f32>::zeros((1, WD14_SIZE)))?;
        let out = generator
            .run_async(
                inputs! {
                    "L_bw" => light_t,
                    "sam_level0" => level0,
                    "sam_level1" => level1,
                    "wd14_embedding" => wd14,
                },
                &options_run,
            )
            .await?;

        let color = spawn_blocking!(|| -> anyhow::Result<ImageBuffer<Rgb<u8>, Vec<u8>>> {
            let view: ndarray::ArrayViewD<f32> = out[0].try_extract_array()?;
            let view: ndarray::ArrayView4<f32> = view.into_dimensionality()?;
            let batch = view.outer_iter().next().ok_or(anyhow::anyhow!(
                "the colorizer returned no image",
            ))?;
            let mut data = Vec::with_capacity((tw * th * 3) as usize);
            for y in 0..th as usize {
                for x in 0..tw as usize {
                    for c in 0..3usize {
                        let v = (batch[[c, y, x]] + 1.0) * 127.5;
                        data.push(v.clamp(0.0, 255.0) as u8);
                    }
                }
            }
            let color = ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(tw, th, data)
                .ok_or(anyhow::anyhow!("color buffer mismatch"))?;
            let color = resize(&color, w, h, FilterType::Lanczos3);
            Ok(if options.keep_ink {
                // The model's lines are soft at its working size; the page's
                // solid ink comes back over its result.
                let gray = grayscale(&page);
                let mut out = color.clone();
                for y in 0..h {
                    for x in 0..w {
                        let g = gray.get_pixel(x, y)[0] as f32;
                        let ink = ((INK_SOFT - g) / (INK_SOFT - INK_SOLID)).clamp(0.0, 1.0);
                        let page_px = page.get_pixel(x, y);
                        let px = color.get_pixel(x, y);
                        out.put_pixel(
                            x,
                            y,
                            Rgb([
                                (page_px[0] as f32 * ink + px[0] as f32 * (1.0 - ink)) as u8,
                                (page_px[1] as f32 * ink + px[1] as f32 * (1.0 - ink)) as u8,
                                (page_px[2] as f32 * ink + px[2] as f32 * (1.0 - ink)) as u8,
                            ]),
                        );
                    }
                }
                out
            } else {
                color
            })
        })?
            .map_err(|e| anyhow::anyhow!(e))?;

        Ok(RawImage {
            data: color.into_raw(),
            width: w as u16,
            height: h as u16,
            channels: 3,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use base_util::onnx::all_providers;
    use interface_colorizer::{ColorizeOptions, Colorizer as _};

    use crate::{working_size, MangaLight};

    #[test]
    fn test_working_size() {
        // A square page lands on the trained size.
        assert_eq!(working_size(1000, 1000, 512), (512, 512));
        // A long page keeps its shape at the same area, in multiples of 32.
        let (w, h) = working_size(800, 2400, 512);
        assert_eq!(w % 32, 0);
        assert_eq!(h % 32, 0);
        assert!(h > 3 * w);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_colorize() {
        let colorizer = MangaLight::new(Arc::new(all_providers()));
        let image = interface_image::RawImage::url(
            "https://huggingface.co/sharky172/manga-light-colorizer/resolve/main/input/bw1.jpg",
        )
        .expect("Failed to load image");
        let colored = colorizer
            .colorize(&image, &ColorizeOptions::default())
            .await
            .expect("Failed to colorize");
        assert_eq!(colored.width, image.width);
        assert_eq!(colored.height, image.height);
        // The page picked is black and white; the result must have color.
        let spread = colored
            .data
            .chunks(3)
            .map(|p| {
                *p.iter().max().unwrap() as i16 - *p.iter().min().unwrap() as i16
            })
            .filter(|s| *s > 48)
            .count();
        assert!(
            spread > (colored.width as usize * colored.height as usize) / 20,
            "expected colored pixels, got {spread}"
        );
    }
}
