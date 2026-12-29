use image::imageops::FilterType;
use suiren_diffusion::{ContextParams, ImageParams, SampleMethod};

const SIGMAS: [f32; 8] = [1.0, 0.84623112, 0.75270081, 0.67449503, 0.58189548, 0.44359053, 0.24747601, 0.0];

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // CLI: sdtest --src IMG --out IMG [--prompt P] [--negative N] [--seed S] [--steps N]
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str| -> Option<String> {
        args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned()
    };

    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/inpainter/qwen_edit");
    let klein = args.iter().any(|a| a == "--klein");
    let kdir = std::path::Path::new("/home/shemhazai/.local/share/id.shemhazai.suiren-translate/models/inpainter/flux2_klein");

    // Load the translator GGUF in-process, exactly like the engine does when
    // translator=local_llama, so both ggml runtimes are live on the GPU.
    #[cfg(feature = "llama-test")]
    if std::env::var("WITH_LLAMA").is_ok() {
        std::env::set_var(
            "LOCAL_LLAMA_MODEL",
            "/home/shemhazai/Projects/suiren/models/translation/Hy-MT3-7B-Q4_K_M.gguf",
        );
        let t = local_llama::LocalLlamaTranslator::new().await?;
        let to = interface_translator::Language::from_639_1("id").unwrap();
        let out = t
            .translate_vec(&["TEST SENTENCE.".to_string()], None, None, &to)
            .await?;
        eprintln!("llama translated: {:?}", out.text);
    }

    let lib = if klein { kdir.join("libstable-diffusion.so") } else { dir.join("libstable-diffusion.so") };
    suiren_diffusion_sys::load(&[&lib]).expect("dlopen");

    // SD1.5 (or any plain checkpoint) mode: --ckpt replaces the Qwen stack.
    let plain = get("--ckpt");
    let p = match plain.as_deref() {
        Some(ckpt) => ContextParams::new(ckpt).device("CUDA0").plain_checkpoint(),
        None if klein => ContextParams::new(get("--model")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| kdir.join("flux-2-klein-9b-Q4_K_M.gguf")))
            .llm(kdir.join("Qwen3-8B-Q4_K_M.gguf"))
            .vae(kdir.join("flux2-vae.safetensors"))
            .device("CUDA0")
            .int8(true),
        None => {
            let transformer = get("--model")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| dir.join("qwen-image-2.1-turbo-Q4_K_M.gguf"));
            ContextParams::new(transformer)
                .llm(dir.join("Qwen3VL-8B-Instruct-Q4_K_M.gguf"))
                .llm_vision(dir.join("mmproj-Qwen3VL-8B-Instruct-F16.gguf"))
                .vae(dir.join("qwen_image_2.1_vae_bf16.safetensors"))
                .device("CUDA0")
                .int8(true)
        }
    };
    let ctx = suiren_diffusion::Context::load(&p)?;

    let (w, h, src) = match get("--src") {
        Some(path) => {
            let img = image::open(&path)?.to_rgb8();
            let (w, h) = img.dimensions();
            // sd.cpp wants dimensions divisible by 8
            let (w8, h8) = (w / 8 * 8, h / 8 * 8);
            let cropped = if (w8, h8) == (w, h) { img } else {
                image::imageops::resize(&img, w8, h8, FilterType::Lanczos3)
            };
            (w8, h8, cropped)
        }
        None => {
            let (w, h) = (704u32, 1024u32);
            (w, h, image::RgbImage::from_fn(w, h, |x, y| {
                image::Rgb([(x * 255 / w) as u8, (y * 255 / h) as u8, 128])
            }))
        }
    };

    let prompt = get("--prompt").unwrap_or_else(|| {
        "hapus semua teks di dalam bubble, isi ulang background bersih tanpa teks".into()
    });
    let init = get("--init").map(|p| image::open(p).map(|i| i.to_rgb8())).transpose()?;
    let mask = get("--mask").map(|p| image::open(p).map(|i| i.to_rgb8())).transpose()?;
    let mut params = ImageParams::new(prompt)
        .size(w, h)
        .cfg(get("--cfg").and_then(|s| s.parse().ok()).unwrap_or(if plain.is_some() { 7.0 } else if klein { 4.0 } else { 1.0 }))
        .sample_method(SampleMethod::Euler)
        .steps(get("--steps").and_then(|s| s.parse().ok()).unwrap_or(if plain.is_some() { 20 } else if klein { 28 } else { 8 }))
        .vae_tile(512)
        .seed(get("--seed").and_then(|s| s.parse().ok()).unwrap_or(42))
        .count(1);
    if plain.is_none() && !klein {
        params = params.sigmas(&SIGMAS);
    }
    if init.is_none() {
        let mut refs_ = vec![src];
        for i in 0..args.len() {
            if args[i] == "--ref" {
                if let Some(p) = args.get(i + 1) {
                    refs_.push(image::open(p)?.to_rgb8());
                }
            }
        }
        params = params.references(refs_);
    }
    if let Some(lp) = get("--lora") {
        let mult = get("--lora-scale").and_then(|s| s.parse().ok()).unwrap_or(1.0);
        params = params.lora(suiren_diffusion::Lora {
            path: std::path::PathBuf::from(lp),
            multiplier: mult,
            is_high_noise: false,
        });
    }
    if let Some(init) = init {
        params = params.init_image(init);
    }
    if let Some(mask) = mask {
        params = params.mask_image(mask);
    }
    if let Some(s) = get("--strength").and_then(|s| s.parse().ok()) {
        params = params.strength(s);
    }
    if let Some(neg) = get("--negative") {
        params = params.negative_prompt(neg);
    }
    let t = std::time::Instant::now();
    let out = tokio::task::spawn_blocking(move || ctx.generate(&params)).await??;
    eprintln!("generated {} in {:?}", out.len(), t.elapsed());
    if let (Some(out), Some(path)) = (out.first(), get("--out")) {
        out.save(&path)?;
        eprintln!("saved: {path}");
    }
    Ok(())
}
