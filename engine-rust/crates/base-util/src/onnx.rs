use log::{info, warn, Level};
use ndarray::{Array, Array2, IxDyn};
use ort::{
    execution_providers::{
        ArenaExtendStrategy, CUDAExecutionProvider, CoreMLExecutionProvider,
        DirectMLExecutionProvider, ROCmExecutionProvider, TensorRTExecutionProvider,
    },
    session::{
        builder::{GraphOptimizationLevel, SessionBuilder},
        Session,
    },
};

#[derive(Clone, Debug)]
pub enum Providers {
    TensorRT,
    CUDA,
    DirectML,
    CoreML,
    RocM,
}

pub fn all_providers() -> Vec<Providers> {
    if force_cpu() {
        return Vec::new();
    }
    vec![
        Providers::CUDA,
        Providers::RocM,
        Providers::TensorRT,
        #[cfg(target_os = "windows")]
        Providers::DirectML,
        #[cfg(target_os = "macos")]
        Providers::CoreML,
    ]
}

fn force_cpu() -> bool {
    static CPU: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CPU.get_or_init(|| {
        std::env::var("ENGINE_EP").is_ok_and(|v| v.eq_ignore_ascii_case("cpu"))
    })
}

/// Total VRAM MB of the primary NVIDIA GPU (None on non-NVIDIA hosts).
fn gpu_total_mb() -> Option<u64> {
    static MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().lines().next()?.trim().parse().ok())
    })
}

/// True on GPU cards under 12 GB VRAM (pipeline stages must serialize their
/// GPU residency there). SUIREN_STAGE_UNLOAD=0/1 overrides for any card.
pub fn small_gpu() -> bool {
    match std::env::var("SUIREN_STAGE_UNLOAD").ok().as_deref() {
        Some("0") => return false,
        Some("1") => return true,
        _ => {}
    }
    gpu_total_mb().is_some_and(|m| m < 12_000)
}

/// True only when the user FORCES aggressive stage eviction
/// (SUIREN_STAGE_UNLOAD=1). Auto small-card policy no longer evicts
/// detector/OCR at detect/ocr stage ends — measured reload is 3-8 s per
/// stage press while the whole detect/OCR/inpaint set (~6 GB) coexists
/// on 8 GB cards; only the translator still needs eviction, which the
/// translate stage performs itself before loading the GGUF.
pub fn stage_unload_forced() -> bool {
    std::env::var("SUIREN_STAGE_UNLOAD")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// ORT session-pool width for OCR graphs. Each pooled session carries its
/// own activation arena; the historical 10-wide pool is what makes OCR OOM
/// inside BFCArena on 8 GB cards (the translator + inpainter + TRT detector
/// already live there). Small cards get 2 — desktop OCR runs serially per
/// block anyway, throughput is unaffected.
pub fn ocr_pool_size(default: usize) -> usize {
    match std::env::var("SUIREN_OCR_POOL").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(n) if n > 0 => n,
        _ => {
            if gpu_total_mb().is_some_and(|m| m < 12_000) {
                default.min(2)
            } else {
                default
            }
        }
    }
}

pub fn gpu_providers() -> Vec<Providers> {
    if force_cpu() {
        return Vec::new();
    }
    vec![
        Providers::CUDA,
        Providers::RocM,
        Providers::TensorRT,
        #[cfg(target_os = "windows")]
        Providers::DirectML,
        Providers::RocM,
    ]
}

pub fn new_session(providers: &[Providers]) -> anyhow::Result<SessionBuilder> {
    prewarm(providers);
    Ok(new_session_(Session::builder()?, providers)?)
}

/// Free VRAM MB of the primary NVIDIA GPU (None on non-NVIDIA hosts).
fn gpu_free_mb() -> Option<u64> {
    std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().lines().next()?.trim().parse().ok())
}

/// True when free VRAM plausibly fits `model`. Heuristic: each model lands
/// in an ORT session pool (>=2 sessions on small cards), every session
/// duplicating the weights, plus activation arenas on top — budget 4x the
/// file size and keep a 300 MB floor for the rest of the pipeline. OCR
/// graphs that commit onto a nearly-full card die mid-run inside BFCArena;
/// routing them to CPU upfront is slower but actually runs.
fn gpu_room_for(model: &std::path::Path) -> bool {
    let size_mb = std::fs::metadata(model).map(|m| m.len() / 1_048_576).unwrap_or(0);
    match gpu_free_mb() {
        Some(free) => free.saturating_sub(300) > size_mb * 4,
        None => true,
    }
}

/// Commit an ORT session via `commit(providers)`, retrying on the CPU
/// provider when the GPU attempt fails. On 8 GB cards the 7B translator +
/// LaMa + RF-DETR TRT already hold the VRAM, and OCR session init then dies
/// in `BFCArena::AllocateRawInternal` even for a few-MB buffer — for the
/// small OCR graphs, slow beats a failed stage. Disable with
/// SUIREN_OCR_CPU_FALLBACK=0.
pub fn commit_gpu_then_cpu<T, F>(providers: &[Providers], model: &std::path::Path, commit: F) -> anyhow::Result<T>
where
    F: Fn(&[Providers]) -> anyhow::Result<T>,
{
    if !providers.is_empty()
        && std::env::var("SUIREN_OCR_CPU_FALLBACK")
            .map(|v| v != "0")
            .unwrap_or(true)
        && !gpu_room_for(model)
    {
        warn!(
            "free VRAM too small for OCR model {} ({} MB on card); using CPU execution provider",
            model.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
            gpu_free_mb().unwrap_or(0)
        );
        return commit(&[]);
    }
    match commit(providers) {
        Ok(v) => Ok(v),
        Err(first)
            if !providers.is_empty()
                && std::env::var("SUIREN_OCR_CPU_FALLBACK")
                    .map(|v| v != "0")
                    .unwrap_or(true) =>
        {
            warn!(
                "OCR session init failed on GPU providers ({first}); retrying on CPU execution provider"
            );
            commit(&[])
        }
        Err(e) => Err(e),
    }
}

/// cuFFT custom-op fast path for the FFC LaMa graphs (`lama_large`,
/// `lama_mpe`). The stock ONNX carries 144 `DFT` nodes the CUDA EP cannot
/// execute (CPU island + ~288 Memcpy stitches => ~19 s per ~1 MP window).
/// `<dir>/model.fft.onnx` is that graph with the DFTs rewritten to
/// `ai.onnx.suiren.Dft`, backed by `libsuirenfft.so` (cuFFT on the ORT CUDA
/// stream; bit-exact output, up to ~114x faster). Falls back to the stock
/// file whenever the patched graph or the .so is missing, or with
/// `SUIREN_FFT_OPS=0`. Returns the builder plus the model file to commit.
pub fn fft_ops_session(
    providers: &[Providers],
    stock_model: &std::path::Path,
) -> anyhow::Result<(SessionBuilder, std::path::PathBuf)> {
    let fft_model = stock_model.with_file_name("model.fft.onnx");
    let fft_lib = std::env::var_os("SUIREN_FFT_LIB")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("ORT_DYLIB_PATH").map(|d| {
                std::path::PathBuf::from(d)
                    .parent()
                    .map(|dir| dir.join("libsuirenfft.so"))
                    .unwrap_or_default()
            })
        })
        .unwrap_or_default();
    let enabled = std::env::var("SUIREN_FFT_OPS").map(|v| v != "0").unwrap_or(true);
    let mut builder = new_session(providers)?;
    if enabled && fft_model.exists() && fft_lib.exists() {
        builder = builder.with_operator_library(&fft_lib)?;
        info!("cuFFT custom ops enabled ({fft_lib:?}) for {}", stock_model.display());
        Ok((builder, fft_model))
    } else {
        info!(
            "FFT ops NOT used (enabled={enabled}, fft_model={} exists={}, fft_lib={fft_lib:?} exists={})",
            fft_model.display(),
            fft_model.exists(),
            fft_lib.exists()
        );
        Ok((builder, stock_model.to_path_buf()))
    }
}

/// TensorRT EP with fp16 + on-disk engine cache, as a HARD requirement:
/// returns Err (never a silent CPU/CUDA fallback) when the TRT provider
/// libraries are not loadable. Used by the RF-DETR @1920 path — the CUDA EP
/// cannot run that graph at 1920px on an 8 GB card (unfused SDPA needs a
/// 15.8 GB activation buffer), so falling back to CUDA would just OOM.
pub fn new_trt_fp16_session(cache_dir: &std::path::Path) -> anyhow::Result<SessionBuilder> {
    prewarm(&[Providers::TensorRT]);
    // Builder opt level 4 fuses more of the DETR/Sdpa graph than the default
    // 3 (~10-20% faster inference); engine rebuild is one-time and boot
    // prewarm absorbs it. SUIREN_TRT_LEVEL overrides (0-5).
    let level: u8 = std::env::var("SUIREN_TRT_LEVEL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    // Per-level subfolder: ORT's engine cache key ignores the builder
    // options, so a level-3 engine would be silently reused for level 4.
    let cache = cache_dir.join(format!("lvl{level}"));
    let _ = std::fs::create_dir_all(&cache);
    let trt = TensorRTExecutionProvider::default()
        .with_device_id(0)
        .with_fp16(true)
        .with_builder_optimization_level(level)
        .with_engine_cache(true)
        .with_engine_cache_path(cache.display().to_string())
        .build()
        .error_on_failure();
    let builder = new_session_(Session::builder()?, &[])?
        .with_execution_providers(vec![trt])?;
    Ok(builder)
}

/// Burn the "first ORT session" CUDA-registration quirk on a throwaway
/// session: ort's CUDA EP registration runs before the first session's
/// logger is installed, so ORT's C++ aborts it with "Attempt to use
/// DefaultLogger but none has been registered" and that session silently
/// lands on CPU. Registering once on an empty model makes every real
/// session (usually the detector — the heaviest one) get CUDA.
fn prewarm(providers: &[Providers]) {
    // 71-byte Identity ONNX model (opset 17) — just enough for a real
    // session to initialize and register the GPU EP once.
    const MINI_ONNX: &[u8] = &[
        8, 14, 58, 61, 10, 19, 10, 2, 105, 110, 18, 3, 111, 117, 116, 34, 8, 73, 100, 101, 110,
        116, 105, 116, 121, 18, 1, 112, 90, 16, 10, 2, 105, 110, 18, 10, 10, 8, 8, 1, 18, 4, 10,
        2, 8, 1, 98, 17, 10, 3, 111, 117, 116, 18, 10, 10, 8, 8, 1, 18, 4, 10, 2, 8, 1, 66, 4,
        10, 0, 16, 17,
    ];
    static DONE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    DONE.get_or_init(|| {
        if providers.is_empty() {
            return;
        }
        match Session::builder()
            .and_then(|b| new_session_(b, providers))
            .and_then(|b| b.commit_from_memory(MINI_ONNX))
        {
            Ok(_) => info!("ORT prewarm done (first-session EP quirk absorbed)"),
            Err(e) => warn!("ORT prewarm failed ({e:#}); first session may fall back to CPU"),
        }
    });
}

pub fn new_session_(
    session_builder: SessionBuilder,
    providers: &[Providers],
) -> Result<SessionBuilder, ort::Error> {
    let session_builder = session_builder
        .with_logger(Box::new(
            |level: ort::logging::LogLevel,
             category: &str,
             id: &str,
             code_location: &str,
             message: &str| {
                let log_level = match level {
                    ort::logging::LogLevel::Verbose => Level::Trace,
                    ort::logging::LogLevel::Info => Level::Info,
                    ort::logging::LogLevel::Warning => Level::Warn,
                    ort::logging::LogLevel::Error => Level::Error,
                    ort::logging::LogLevel::Fatal => Level::Error,
                };

                log::log!(
                    log_level,
                    "[ORT][{category}][{id}] {message} (at {code_location})"
                );
            },
        ))?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_parallel_execution(true)?
        .with_intra_threads(
            std::env::var("ENGINE_ORT_INTRA")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
        )?
        .with_inter_threads(
            std::env::var("ENGINE_ORT_INTER")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
        )?;
    for provider_ in providers {
        let provider = match provider_ {
            Providers::TensorRT => TensorRTExecutionProvider::default()
                .with_device_id(0)
                .build(),
            Providers::CUDA => CUDAExecutionProvider::default()
                .with_device_id(0)
                .with_arena_extend_strategy(ArenaExtendStrategy::SameAsRequested)
                .build(),
            Providers::DirectML => DirectMLExecutionProvider::default()
                .with_device_id(0)
                .build(),
            Providers::CoreML => CoreMLExecutionProvider::default()
                .with_model_cache_dir("models/cache")
                .with_compute_units(ort::execution_providers::coreml::CoreMLComputeUnits::All)
                .build(),
            Providers::RocM => ROCmExecutionProvider::default().with_device_id(0).build(),
        }
        .error_on_failure();
        match session_builder
            .clone()
            .with_execution_providers(vec![provider])
        {
            Ok(session_builder) => {
                info!("Execution provider {:?} in use", provider_);
                return Ok(session_builder);
            }
            Err(err) => {
                warn!("Execution provider {:?} failed: {}", provider_, err);
            }
        }
    }
    info!("Execution provider CPU in use");
    Ok(session_builder)
}

pub fn dyn_to_2d(arr: Array<f32, IxDyn>) -> Option<Array2<f32>> {
    if arr.ndim() == 2 {
        let shape = arr.shape();
        let (rows, cols) = (shape[0], shape[1]);

        arr.into_shape((rows, cols)).ok()
    } else {
        None
    }
}
