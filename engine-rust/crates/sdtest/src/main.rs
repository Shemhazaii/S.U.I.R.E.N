use koharu_diffusion::{ContextParams, ImageParams, SampleMethod};

const SIGMAS: [f32; 8] = [1.0, 0.84623112, 0.75270081, 0.67449503, 0.58189548, 0.44359053, 0.24747601, 0.0];

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/inpainter/qwen_edit");
    let w: u32 = 704;
    let h: u32 = 1024;

    // Load the translator GGUF in-process, exactly like the engine does when
    // translator=local_llama, so both ggml runtimes are live on the GPU.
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

    let lib = dir.join("libstable-diffusion.so");
    koharu_diffusion_sys::load(&[&lib]).expect("dlopen");
    let p = ContextParams::new(dir.join("qwen-image-2.1-turbo-Q4_K_M.gguf"))
        .llm(dir.join("Qwen3VL-8B-Instruct-Q4_K_M.gguf"))
        .llm_vision(dir.join("mmproj-Qwen3VL-8B-Instruct-F16.gguf"))
        .vae(dir.join("qwen_image_2.1_vae_bf16.safetensors"))
        .device("CUDA0")
        .int8(true);
    let ctx = koharu_diffusion::Context::load(&p)?;
    let src = image::RgbImage::from_fn(w, h, |x, y| {
        image::Rgb([(x * 255 / w) as u8, (y * 255 / h) as u8, 128])
    });
    let params = ImageParams::new("hapus semua teks di dalam bubble, isi ulang background bersih tanpa teks")
        .size(w, h)
        .references(vec![src])
        .cfg(1.0)
        .sample_method(SampleMethod::Euler)
        .steps(8)
        .sigmas(&SIGMAS)
        .vae_tile(512)
        .seed(42)
        .count(1);
    let t = std::time::Instant::now();
    let out = tokio::task::spawn_blocking(move || ctx.generate(&params)).await??;
    eprintln!("generated {} in {:?}", out.len(), t.elapsed());
    Ok(())
}
