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

/// TensorRT EP with fp16 + on-disk engine cache, as a HARD requirement:
/// returns Err (never a silent CPU/CUDA fallback) when the TRT provider
/// libraries are not loadable. Used by the RF-DETR @1920 path — the CUDA EP
/// cannot run that graph at 1920px on an 8 GB card (unfused SDPA needs a
/// 15.8 GB activation buffer), so falling back to CUDA would just OOM.
pub fn new_trt_fp16_session(cache_dir: &std::path::Path) -> anyhow::Result<SessionBuilder> {
    prewarm(&[Providers::TensorRT]);
    let trt = TensorRTExecutionProvider::default()
        .with_device_id(0)
        .with_fp16(true)
        .with_engine_cache(true)
        .with_engine_cache_path(cache_dir.display().to_string())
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
