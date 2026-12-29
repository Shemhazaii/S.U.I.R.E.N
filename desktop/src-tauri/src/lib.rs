//! Suiren desktop shell: webview over the statically exported Next.js app
//! plus managed sidecars of the Rust queue/API service AND the Rust engine.
//!
//! The engine ONNX models (~750 MB) and the translator GGUF are fetched on
//! demand through the service model-download API (setup wizard in the
//! dashboard); the translator GGUF runs INSIDE the engine (local_llama), so
//! no llama-server sidecar process exists at all — see
//! desktop/README.md. When files arrive while the app is running, a watcher
//! thread starts the engine without needing a relaunch.
//! SUIREN_NO_SIDECAR=1 skips the service, SUIREN_NO_ENGINE=1 the engine.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Mutex;

use base64::Engine as _;
use tauri::{AppHandle, Manager};
use tauri::Emitter;

/// Sidecars are spawned with std::process (NOT the Tauri shell plugin):
/// the plugin pipes child stdio and the receiver gets dropped, so once the
/// 64 KB pipe buffer fills the child blocks writing logs — the engine
/// deadlocked mid-translation. stdio inheritance has no such cap.
fn sidecar_bin(name: &str) -> PathBuf {
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("."));
    let dir = exe.parent().unwrap_or(Path::new(".")).to_path_buf();
    #[cfg_attr(not(windows), allow(unused_mut))]
    let mut p = dir.join(name);
    #[cfg(windows)]
    p.set_extension("exe");
    p
}

struct Service(Mutex<Option<std::process::Child>>);
/// Engine sidecar handle plus what the supervisor needs to notice a death.
struct Engine {
    child: Mutex<Option<std::process::Child>>,
    /// Set while quitting or while a deliberate restart is in flight, so the
    /// supervisor does not stack another respawn on top of it.
    paused: AtomicBool,
    restarts: AtomicU32,
    last_spawn: Mutex<Option<std::time::Instant>>,
}
/// Engine root, set once during setup so the EP toggle can respawn the engine.
struct EngineCtx(std::sync::OnceLock<std::path::PathBuf>);

/// True when the engine's ONNX models (detector/OCR/inpainter) may run on the
/// GPU. Default false: the translator GGUF usually fills the card, and an
/// accidental OOM kills every sidecar. Opt-in via the UI toggle.
fn engine_gpu_flag(data_dir: &Path) -> bool {
    std::fs::read_to_string(data_dir.join("engine-gpu"))
        .map(|s| s.trim() == "1")
        .unwrap_or(false)
}

/// Prefer the flagship model, then lighter ones; last resort: any GGUF in the
/// models dir. SUIREN_GGUF overrides everything.
fn find_gguf(engine_root: &Path, preferred: Option<&str>) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("SUIREN_GGUF") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    // Explicit pick from the settings dialog ('llama-model' flag file).
    if let Some(name) = preferred.filter(|s| !s.trim().is_empty()) {
        for dir in [engine_root.join("models"), engine_root.join("files/models")] {
            let f = dir.join(name.trim());
            if f.is_file() {
                return Some(f);
            }
        }
    }
    const PREF: [&str; 2] = [
        "Hy-MT3-7B-Q4_K_M.gguf",
        "HY-MT1.5-7B-Q4_K_M.gguf",
    ];
    for dir in [engine_root.join("models"), engine_root.join("files/models")] {
        for name in PREF {
            let f = dir.join(name);
            if f.is_file() {
                return Some(f);
            }
        }
        if let Ok(rd) = std::fs::read_dir(&dir) {
            let mut v: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().map(|x| x == "gguf").unwrap_or(false))
                .collect();
            v.sort();
            if let Some(first) = v.into_iter().next() {
                return Some(first);
            }
        }
    }
    None
}

/// Files the engine needs in <engine_root>/models before it can start.
const ENGINE_MODEL_FILES: [&str; 5] = [
    "models/detector/dbnet/model.onnx",
    "models/ocr/manga-ocr/encoder_model.onnx",
    "models/ocr/manga-ocr/decoder_model.onnx",
    "models/ocr/manga-ocr/vocab.txt",
    "models/inpainter/lama_aot/model.onnx",
];

/// GPU runtime pack: CUDA/TensorRT-adjacent libraries the AppImage does NOT
/// ship (~1.2 GB: cublas/cublasLt/curand/cudart, the ggml CUDA backend
/// module, the ORT CUDA provider). The setup wizard installs it into
/// <app_data>/runtime-libs; the engine then opts into CUDA EP + GPU llama.
/// Users who prefer TensorRT seed <app_data>/trt-libs by hand (unchanged).
const GPU_RUNTIME_URL: &str =
    "https://github.com/Shemhazaii/S.U.I.R.E.N/releases/download/gpu-runtime-v1/suiren-gpu-runtime-linux-x86_64.tar.gz";

/// Slim TensorRT 10.16.1 provider libs (libnvinfer + builder resources)
/// the AppImage does NOT ship (~1.9 GB). Without them the RF-DETR detector
/// has no GPU session builder (CUDA EP OOMs on this graph) and silently
/// falls back to CPU @1152 — whose ONNX export is not published, so the
/// detector fails outright. The GPU-runtime install pulls this pack into
/// <app_data>/trt-libs, which the engine spawn puts on LD_LIBRARY_PATH.
/// Linux-only, x86_64 only (builder resources are per-SM; aarch64/Win
/// builds keep their existing fallbacks).
const TRT_RUNTIME_URL: &str =
    "https://github.com/Shemhazaii/S.U.I.R.E.N/releases/download/trt-libs-v1/suiren-trt-libs-linux-x86_64.tar.gz";

fn runtime_libs_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("runtime-libs")
}

/// True once the GPU runtime pack sits in <app_data>/runtime-libs.
fn gpu_runtime_installed(data_dir: &Path) -> bool {
    runtime_libs_dir(data_dir)
        .join("libonnxruntime_providers_cuda.so")
        .is_file()
}

/// ORT dlopens its execution-provider plugins from the directory holding the
/// main dylib. The bundle's ort resource dir lives on the (read-only)
/// AppImage mount, so when the pack is installed the shell assembles a
/// WRITABLE ort dir at <app_data>/runtime-libs: the pack already holds the
/// CUDA provider, and we copy the bundled core + shared + (inert) TRT
/// provider next to it. Returns the dylib path the engine should use.
fn assemble_ort_runtime(data_dir: &Path, ort_res: &Path) -> PathBuf {
    let rt = runtime_libs_dir(data_dir);
    if !rt.join("libonnxruntime_providers_cuda.so").is_file() {
        return ort_res.join("libonnxruntime.so.1.32.0");
    }
    let _ = std::fs::create_dir_all(&rt);
    for f in [
        "libonnxruntime.so.1.32.0",
        "libonnxruntime_providers_shared.so",
        "libonnxruntime_providers_tensorrt.so",
    ] {
        let to = rt.join(f);
        if !to.is_file() {
            let _ = std::fs::copy(ort_res.join(f), &to);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&to, std::fs::Permissions::from_mode(0o755));
            }
        }
    }
    rt.join("libonnxruntime.so.1.32.0")
}

/// ggml (dynamic-backends build) dlopen's backend MODULE libs named
/// libggml-<name>-*.so from the engine's CWD (= ENGINE_ROOT, writable).
/// Mirror the bundled CPU backends there — same pattern as the fonts copy.
fn mirror_llama_backends(backend_res: &Path, engine_root: &Path) {
    if !backend_res.is_dir() {
        return;
    }
    if let Ok(rd) = std::fs::read_dir(backend_res) {
        for e in rd.flatten() {
            let from = e.path();
            if from.extension().map(|x| x == "so").unwrap_or(false) {
                let to = engine_root.join(e.file_name());
                // refresh when the bundled copy changed (app update)
                let stale = std::fs::metadata(&to)
                    .map(|m| m.len() != from.metadata().map(|m| m.len()).unwrap_or(0))
                    .unwrap_or(true);
                if stale {
                    if std::fs::copy(&from, &to).is_ok() {
                        #[cfg(unix)]
                        {
                            use std::os::unix::fs::PermissionsExt;
                            let _ = std::fs::set_permissions(&to, std::fs::Permissions::from_mode(0o755));
                        }
                    }
                }
            }
        }
    }
}

fn engine_models_ready(engine_root: &Path) -> bool {
    ENGINE_MODEL_FILES.iter().all(|f| engine_root.join(f).is_file())
}

/// Linux: have the kernel SIGKILL a sidecar the moment this shell process
/// exits (window closed, shell crash). Without it, orphaned engine/service
/// processes outlive the window and keep holding GGUF mmaps plus multi-GB
/// CUDA shared memory — users see "RAM/VRAM full" with no Suiren visible.
#[cfg(target_os = "linux")]
fn pdeathsig(cmd: &mut std::process::Command) {
    use std::os::unix::process::CommandExt;
    extern "C" {
        fn prctl(option: i32, arg2: i32, arg3: i32, arg4: i32, arg5: i32) -> i32;
    }
    // PR_SET_PDEATHSIG = 1, SIGKILL = 9
    unsafe {
        cmd.pre_exec(|| {
            prctl(1, 9, 0, 0, 0);
            Ok(())
        });
    }
}

#[cfg(not(target_os = "linux"))]
fn pdeathsig(_cmd: &mut std::process::Command) {}

/// Spawn the engine sidecar. Caller must have checked the model gate.
fn start_engine(app: &AppHandle, engine_root: &Path) {
    // Replace any previous engine (EP/model toggle restart): kill the old
    // child and reap it BEFORE spawning the replacement, otherwise the new
    // engine races the dying one for port 30790 and dies on EADDRINUSE.
    if let Some(mut old) = app.state::<Engine>().child.lock().unwrap().take() {
        let _ = old.kill();
        let _ = old.wait();
        std::thread::sleep(std::time::Duration::from_millis(300));
    }
    // ONNX runtime dylib shipped as a bundled resource
    #[cfg(windows)]
    let ort_resource = "ort/onnxruntime.dll";
    #[cfg(not(windows))]
    let ort_resource = "ort/libonnxruntime.so.1.32.0";
    let ort = app
        .path()
        .resolve(ort_resource, tauri::path::BaseDirectory::Resource)
        .unwrap_or_default();
    if !ort.is_file() {
        eprintln!("suiren: ONNX runtime dylib not found next to resources; engine not started");
        return;
    }
    let ort_dir = ort.parent().unwrap_or(Path::new(".")).to_path_buf();
    // Lettering fonts ship as resources; the engine reads them from
    // <ENGINE_ROOT>/fonts, so mirror them into the (writable) engine root.
    if let Ok(res_fonts) = app.path().resolve("fonts", tauri::path::BaseDirectory::Resource) {
        if res_fonts.is_dir() {
            let dst = engine_root.join("fonts");
            let _ = std::fs::create_dir_all(&dst);
            if let Ok(rd) = std::fs::read_dir(&res_fonts) {
                for e in rd.flatten() {
                    let to = dst.join(e.file_name());
                    if !to.is_file() {
                        let _ = std::fs::copy(e.path(), &to);
                    }
                }
            }
        }
    }
    // ONNX models + native DLLs are loaded via absolute paths / PATH below
    // The engine (local-llama translator) links the vendored llama.cpp shared
    // build (libllama*.so.0) — its LD path must cover the llama resource dir
    // too, not just ORT.
    let llama_res_dir = app
        .path()
        .resolve("llama", tauri::path::BaseDirectory::Resource)
        .unwrap_or_default();
    let ld_path = if llama_res_dir.is_dir() {
        format!("{}:{}", llama_res_dir.display(), ort_dir.display())
    } else {
        ort_dir.display().to_string()
    };
    let data_dir = app.path().app_data_dir().unwrap_or_default();
    // ggml dynamic backends (dynamic-backends build): mirror the bundled CPU
    // backend MODULEs into ENGINE_ROOT — ggml enumerates libggml-*-*.so from
    // the engine's CWD at model load.
    mirror_llama_backends(&llama_res_dir.join("backends"), engine_root);
    // Lazy GPU runtime pack (installed by the setup wizard): CUDA math libs,
    // the ggml CUDA backend MODULE and the ORT CUDA provider live in
    // <app_data>/runtime-libs. Put it on the child's ld path and repoint
    // ORT_DYLIB_PATH at the assembled (writable) ort dir when present.
    let rt = runtime_libs_dir(&data_dir);
    let ld_path = if rt.is_dir() {
        format!("{}:{}", ld_path, rt.display())
    } else {
        ld_path
    };
    let ort_dylib = assemble_ort_runtime(&data_dir, &ort_dir);
    // Optional TensorRT provider libs (RF-DETR @1920 fp16 detector path).
    // Installed automatically with the GPU runtime pack into
    // <app_data>/trt-libs (see TRT_RUNTIME_URL); a hand-seeded dir works too.
    // Without it the detector has no GPU session builder and the CPU @1152
    // path is unusable (its ONNX export is not published).
    let ld_path = {
        let trt = data_dir.join("trt-libs");
        if trt.is_dir() {
            format!("{}:{}", ld_path, trt.display())
        } else {
            ld_path
        }
    };
    let mut cmd = std::process::Command::new(sidecar_bin("simple-runtime"));
    cmd.args(["ws", "--port", "30790", "-v"])
        .current_dir(engine_root)
        .env("ENGINE_ROOT", engine_root)
        .env(
            "ENGINE_EP",
            if engine_gpu_flag(&app.path().app_data_dir().unwrap_or_default()) {
                "cuda"
            } else {
                "cpu"
            },
        )
        .env("ORT_DYLIB_PATH", &ort_dylib)
        .env("LD_LIBRARY_PATH", &ld_path);
    // CUDA ggml backend module from the GPU-runtime pack (llama.cpp's
    // ggml_backend_load_all picks it up via this exact-file env var; CPU
    // variants live in ENGINE_ROOT from the mirror above).
    let cuda_backend = rt.join("libggml-cuda.so");
    if cuda_backend.is_file() {
        cmd.env("GGML_BACKEND_PATH", &cuda_backend);
    }
    cmd
        .env("CUSTOM_OPENAI_API_BASE", "http://127.0.0.1:8180/v1")
        .env("RUST_LOG", "info")
        // In-process GGUF translators must size themselves like the dev
        // stack: without these the default n_ctx=4096 KV + model overrun an
        // 8 GB card next to the diffusion inpainters, llama offloads 0 MiB
        // to GPU, and the whole engine spills into host RAM (ORT arenas
        // then fail at a few-MB allocations on memory-capped installs).
        .env("LOCAL_LLAMA_N_CTX", "2048")
        .env("LOCAL_LLAMA_MARGIN_MB", "900");
    // in-engine translator (translator=local_llama): point the vendored
    // llama.cpp at the same GGUF the llama-server sidecar would serve, so the
    // app can translate with no sidecar at all. Unset = the crate's default.
    if let Some(gguf) = find_gguf(
        engine_root,
        Some(
            &std::fs::read_to_string(
                app.path().app_data_dir().unwrap_or_default().join("llama-model"),
            )
            .unwrap_or_default()
            .trim()
            .to_string(),
        ),
    ) {
        cmd.env("LOCAL_LLAMA_MODEL", gguf.display().to_string());
    }
    // Windows: the engine's load-time DLL deps (opencv_world, ctranslate2,
    // MSVC redist) ship as the `bin/` resource dir — put it on the child's
    // PATH. (Linux links OpenCV against system libs; no such dir exists.)
    #[cfg(windows)]
    {
        let bin_dir = app
            .path()
            .resolve("bin", tauri::path::BaseDirectory::Resource)
            .unwrap_or_default();
        if bin_dir.is_dir() {
            let path = std::env::var("PATH").unwrap_or_default();
            cmd.env("PATH", format!("{};{}", bin_dir.display(), path));
        }
    }
    pdeathsig(&mut cmd);
    let spawned = cmd.spawn();
    match spawned {
        Ok(child) => {
            *app.state::<Engine>().child.lock().unwrap() = Some(child);
            *app.state::<Engine>().last_spawn.lock().unwrap() = Some(std::time::Instant::now());
            eprintln!(
                "suiren: engine sidecar started (root {})",
                engine_root.display()
            );
        }
        Err(e) => eprintln!("suiren: engine sidecar failed: {e}"),
    }
}

/// Stable install-local APP_KEY (generated once, kept in the app data dir).
/// The service refuses API routes without framework config, and the sidecar
/// has no service-rust/.env next to it, so we pass every key explicitly.
fn app_key(data_dir: &Path) -> Result<String, String> {
    std::fs::create_dir_all(data_dir).map_err(|e| e.to_string())?;
    let file = data_dir.join("app.key");
    if let Ok(existing) = std::fs::read_to_string(&file) {
        let existing = existing.trim().to_string();
        if !existing.is_empty() {
            return Ok(existing);
        }
    }
    let mut bytes = [0u8; 32];
    rand::RngCore::fill_bytes(&mut rand::rng(), &mut bytes);
    let key = base64::engine::general_purpose::STANDARD.encode(bytes);
    let _ = std::fs::write(&file, &key);
    Ok(key)
}

/// Filename of the GGUF llama-server loads ("" = auto: heuristics order).
#[tauri::command]
fn get_llama_model(app: tauri::AppHandle) -> String {
    let path = app
        .path()
        .app_data_dir()
        .unwrap_or_default()
        .join("llama-model");
    std::fs::read_to_string(path)
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

/// Pick the GGUF the in-engine translator loads and restart the engine so
/// the swap takes effect now (LOCAL_LLAMA_MODEL is read at engine launch).
#[tauri::command]
fn set_llama_model(app: tauri::AppHandle, filename: String) -> Result<String, String> {
    let data_dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
    std::fs::write(data_dir.join("llama-model"), filename.trim())
        .map_err(|e| e.to_string())?;
    restart_engine(&app);
    Ok(filename)
}

/// true = engine ONNX models (detect/OCR/inpaint) run on the GPU.
#[tauri::command]
fn get_engine_mode(app: tauri::AppHandle) -> bool {
    engine_gpu_flag(&app.path().app_data_dir().unwrap_or_default())
}

/// Flip the engine execution provider and restart the engine sidecar now.
/// In-flight pages of a running job fail as ordinary page failures; the job
/// can be retried once the engine dot is green again.
#[tauri::command]
fn set_engine_mode(app: tauri::AppHandle, gpu: bool) -> Result<bool, String> {
    let data_dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
    std::fs::write(data_dir.join("engine-gpu"), if gpu { "1" } else { "0" })
        .map_err(|e| e.to_string())?;
    restart_engine(&app);
    Ok(gpu)
}

/// Kill + respawn the engine sidecar (EP/model toggles, pack installs).
fn restart_engine(app: &AppHandle) {
    // The supervisor polls the child slot; pause it so it cannot see the kill
    // we are about to do and respawn a second engine on top of this one.
    let st = app.state::<Engine>();
    st.paused.store(true, Ordering::Relaxed);
    if let Some(mut child) = st.child.lock().unwrap().take() {
        let _ = child.kill();
        let _ = child.wait();
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    if let Some(root) = app.state::<EngineCtx>().0.get() {
        start_engine(app, root);
    }
    st.paused.store(false, Ordering::Relaxed);
}

/// How many times the engine may be respawned automatically per app session.
/// A permanently broken engine (missing GPU libs, corrupt model) must not
/// become a fork bomb.
const MAX_ENGINE_RESTARTS: u32 = 3;

/// Respawn the engine sidecar when it dies on its own.
///
/// sd.cpp/ggml does not always fail softly when the card runs out: with the
/// free memory down to a few hundred MiB it aborts inside cublasCreate
/// ("CUDA error: the resource allocation failed", ggml-cuda.cu:114) and the
/// whole engine process goes with it. The service's WS client then retries
/// against nothing forever (WARN "engine WebSocket connect failed: Connection
/// refused" every 3 s), so the app looks alive while every stage fails, and
/// only a relaunch used to recover. Watch the child, respawn with a backoff,
/// stop after the budget; the budget resets once an engine has survived
/// 10 minutes, so a long session with one bad job is not punished.
fn supervise_engine(app: AppHandle) {
    std::thread::spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_secs(3));
        let st = app.state::<Engine>();
        if st.paused.load(Ordering::Relaxed) {
            continue;
        }
        let exited = {
            let mut slot = st.child.lock().unwrap();
            match slot.as_mut() {
                None => None,
                Some(child) => match child.try_wait() {
                    Ok(Some(status)) => {
                        *slot = None;
                        Some(status)
                    }
                    _ => None,
                },
            }
        };
        let Some(status) = exited else { continue };
        if st
            .last_spawn
            .lock()
            .unwrap()
            .map(|since| since.elapsed().as_secs() > 600)
            .unwrap_or(false)
        {
            st.restarts.store(0, Ordering::Relaxed);
        }
        let n = st.restarts.fetch_add(1, Ordering::Relaxed) + 1;
        if n > MAX_ENGINE_RESTARTS {
            eprintln!(
                "suiren: engine sidecar exited ({status}); restart budget ({MAX_ENGINE_RESTARTS}) spent — relaunch the app"
            );
            st.paused.store(true, Ordering::Relaxed);
            return;
        }
        eprintln!("suiren: engine sidecar exited ({status}); respawning ({n}/{MAX_ENGINE_RESTARTS})");
        // Back off: the crash cause is usually transient memory pressure, and
        // an immediate respawn can hit the same wall (and the same dying
        // process still holding port 30790).
        std::thread::sleep(std::time::Duration::from_secs(5));
        if let Some(root) = app.state::<EngineCtx>().0.get() {
            start_engine(&app, root);
        }
    });
}

/// Shared live state for the GPU-runtime pack download (polled by the UI).
struct GpuCtx(Mutex<serde_json::Value>);

fn gpu_status_json(app: &AppHandle) -> serde_json::Value {
    let data_dir = app.path().app_data_dir().unwrap_or_default();
    let ctx = app.state::<GpuCtx>();
    let live = ctx.0.lock().unwrap().clone();
    serde_json::json!({
        "installed": gpu_runtime_installed(&data_dir),
        "engineGpu": engine_gpu_flag(&data_dir),
        "url": GPU_RUNTIME_URL,
        "live": live,
    })
}

/// Snapshot of the GPU runtime pack state (installed? download progress?).
#[tauri::command]
fn get_gpu_runtime(app: tauri::AppHandle) -> serde_json::Value {
    gpu_status_json(&app)
}

/// Download + extract the GPU runtime pack into <app_data>/runtime-libs,
/// then opt the engine into CUDA EP and restart it. Linux-only: the pack is
/// the CUDA stack the CPU-only AppImage deliberately does not ship.
#[tauri::command]
fn install_gpu_runtime(app: tauri::AppHandle) -> Result<(), String> {
    #[cfg(target_os = "linux")]
    {
        {
            let ctx = app.state::<GpuCtx>();
            let mut st = ctx.0.lock().unwrap();
            if st.get("status").and_then(|s| s.as_str()) == Some("downloading") {
                return Err("download already running".into());
            }
            *st = serde_json::json!({"status": "downloading", "downloaded": 0, "total": 0});
        }
        let handle = app.clone();
        std::thread::spawn(move || {
            if let Err(e) = gpu_runtime_worker(&handle) {
                eprintln!("suiren: gpu runtime install failed: {e}");
                let ctx = handle.state::<GpuCtx>();
                *ctx.0.lock().unwrap() = serde_json::json!({"status": "error", "error": e});
                return;
            }
            {
                let ctx = handle.state::<GpuCtx>();
                *ctx.0.lock().unwrap() = serde_json::json!({"status": "done"});
            }
            // Opt in + respawn so CUDA EP / GPU llama engage without a relaunch.
            if let Ok(dir) = handle.path().app_data_dir() {
                let _ = std::fs::write(dir.join("engine-gpu"), "1");
            }
            restart_engine(&handle);
        });
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err("GPU runtime pack is Linux-only".into())
    }
}

#[cfg(target_os = "linux")]
fn gpu_runtime_worker(app: &AppHandle) -> Result<(), String> {
    use std::io::{Read, Seek, Write};
    let data_dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
    let rt = runtime_libs_dir(&data_dir);
    std::fs::create_dir_all(&rt).map_err(|e| e.to_string())?;
    let part = data_dir.join("gpu-runtime.tar.gz.part");
    // Resumable fetch: keep the .part tail and ask for the remainder.
    let offset = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    let mut req = ureq::get(GPU_RUNTIME_URL);
    if offset > 0 {
        req = req.set("Range", &format!("bytes={offset}-"));
    }
    let resp = req
        .call()
        .map_err(|e| format!("fetch: {e}"))?;
    let restart = offset > 0 && resp.status() != 206;
    let body_len: u64 = resp
        .header("Content-Length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let total = if restart { body_len } else { offset + body_len };
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(restart)
        .open(&part)
        .map_err(|e| e.to_string())?;
    file.seek(std::io::SeekFrom::End(0)).map_err(|e| e.to_string())?;
    let mut downloaded = if restart { 0 } else { offset };
    let mut reader = resp.into_reader();
    let mut buf = vec![0u8; 128 * 1024];
    loop {
        let n = reader.read(&mut buf).map_err(|e| format!("read: {e}"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n]).map_err(|e| format!("write: {e}"))?;
        downloaded += n as u64;
        if downloaded % (1024 * 1024) < n as u64 {
            let ctx = app.state::<GpuCtx>();
            *ctx.0.lock().unwrap() =
                serde_json::json!({"status": "downloading", "downloaded": downloaded, "total": total});
        }
    }
    drop(file);
    {
        let ctx = app.state::<GpuCtx>();
        *ctx.0.lock().unwrap() =
            serde_json::json!({"status": "extracting", "downloaded": downloaded, "total": downloaded});
    }
    // Extract flat into runtime-libs (only regular files; no path traversal).
    let gz = std::fs::File::open(&part).map_err(|e| e.to_string())?;
    let mut ar = tar::Archive::new(flate2::read::GzDecoder::new(gz));
    for ent in ar.entries().map_err(|e| e.to_string())? {
        let mut ent = ent.map_err(|e| e.to_string())?;
        let ent_path = ent.path().map_err(|e| e.to_string())?;
        let name = match ent_path.file_name() {
            Some(n) => std::path::PathBuf::from(n.to_os_string()),
            None => continue,
        };
        if name.as_os_str().is_empty() {
            continue;
        }
        ent.unpack(&rt.join(&name)).map_err(|e| format!("unpack {name:?}: {e}"))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(rt.join(&name), std::fs::Permissions::from_mode(0o755));
        }
    }
    let _ = std::fs::remove_file(&part);
    if !rt.join("libonnxruntime_providers_cuda.so").is_file() {
        return Err("pack extracted but CUDA provider is missing".into());
    }
    // TensorRT pack for the RF-DETR @1920 detector (see TRT_RUNTIME_URL).
    // Soft-fail: CUDA OCR/llama already work without it, so a TRT download
    // error must not undo the CUDA install — just surface it in the log.
    if let Err(e) = trt_runtime_worker(app) {
        eprintln!("suiren: trt runtime install failed (CUDA still installed): {e}");
    }
    Ok(())
}

/// Download + extract the slim TensorRT libs pack into <app_data>/trt-libs.
/// Mirrors gpu_runtime_worker (resumable .part, flat extract, 0o755).
/// Linux x86_64 only; other targets skip silently.
#[cfg(target_os = "linux")]
fn trt_runtime_worker(app: &AppHandle) -> Result<(), String> {
    #[cfg(target_arch = "x86_64")]
    {
        use std::io::{Read, Seek, Write};
        let data_dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
        let dest = data_dir.join("trt-libs");
        if dest.join("libnvinfer.so.10").is_file() {
            return Ok(());
        }
        std::fs::create_dir_all(&dest).map_err(|e| e.to_string())?;
        let part = data_dir.join("trt-libs.tar.gz.part");
        let offset = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        let mut req = ureq::get(TRT_RUNTIME_URL);
        if offset > 0 {
            req = req.set("Range", &format!("bytes={offset}-"));
        }
        let resp = req.call().map_err(|e| format!("fetch: {e}"))?;
        let restart = offset > 0 && resp.status() != 206;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(restart)
            .open(&part)
            .map_err(|e| e.to_string())?;
        if !restart && offset > 0 {
            file.seek(std::io::SeekFrom::End(0)).map_err(|e| e.to_string())?;
        }
        let mut reader = resp.into_reader();
        let mut buf = vec![0u8; 128 * 1024];
        loop {
            let n = reader.read(&mut buf).map_err(|e| format!("read: {e}"))?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n]).map_err(|e| format!("write: {e}"))?;
        }
        drop(file);
        let gz = std::fs::File::open(&part).map_err(|e| e.to_string())?;
        let mut ar = tar::Archive::new(flate2::read::GzDecoder::new(gz));
        for ent in ar.entries().map_err(|e| e.to_string())? {
            let mut ent = ent.map_err(|e| e.to_string())?;
            let ent_path = ent.path().map_err(|e| e.to_string())?;
            let name = match ent_path.file_name() {
                Some(n) => std::path::PathBuf::from(n.to_os_string()),
                None => continue,
            };
            if name.as_os_str().is_empty() {
                continue;
            }
            ent.unpack(&dest.join(&name)).map_err(|e| format!("unpack {name:?}: {e}"))?;
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(dest.join(&name), std::fs::Permissions::from_mode(0o755));
        }
        let _ = std::fs::remove_file(&part);
        if !dest.join("libnvinfer.so.10").is_file() {
            return Err("pack extracted but libnvinfer.so.10 is missing".into());
        }
        Ok(())
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = app;
        Ok(())
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .on_menu_event(|app, event| {
            if event.id.as_ref() == "open" {
                let _ = app.emit("native:open-file", ());
            }
        })
        .manage(Service(Mutex::new(None)))
        .manage(Engine {
            child: Mutex::new(None),
            paused: AtomicBool::new(false),
            restarts: AtomicU32::new(0),
            last_spawn: Mutex::new(None),
        })
        .manage(EngineCtx(std::sync::OnceLock::new()))
        .manage(GpuCtx(Mutex::new(serde_json::json!({"status": "idle"}))))
        .invoke_handler(tauri::generate_handler![
            get_llama_model,
            set_llama_model,
            get_engine_mode,
            set_engine_mode,
            get_gpu_runtime,
            install_gpu_runtime
        ])
        .setup(|app| {
            // On Linux: no native menu bar. tauri.linux.conf.json runs the
            // window decorations-off (GNOME/Wayland's stock GTK headerbar and
            // menubar cannot be themed per-app); the web UI renders its own
            // themed titlebar instead, and GTK would otherwise show the menu
            // as another un-themed gray strip.
            if !cfg!(target_os = "linux") {
                // Native menu bar so the app behaves like a desktop app
                // (File -> Open... with Ctrl+O, standard Edit items, Ctrl+Q quit).
                let open = tauri::menu::MenuItemBuilder::with_id("open", "Open file…")
                    .accelerator("CmdOrCtrl+O")
                    .build(app)?;
                let quit = tauri::menu::PredefinedMenuItem::quit(app, None)?;
                let file_menu = tauri::menu::SubmenuBuilder::new(app, "File")
                    .item(&open)
                    .separator()
                    .item(&quit)
                    .build()?;
                let cut = tauri::menu::PredefinedMenuItem::cut(app, None)?;
                let copy = tauri::menu::PredefinedMenuItem::copy(app, None)?;
                let paste = tauri::menu::PredefinedMenuItem::paste(app, None)?;
                let select_all = tauri::menu::PredefinedMenuItem::select_all(app, None)?;
                let edit_menu = tauri::menu::SubmenuBuilder::new(app, "Edit")
                    .item(&cut)
                    .item(&copy)
                    .item(&paste)
                    .item(&select_all)
                    .build()?;
                let menu = tauri::menu::MenuBuilder::new(app)
                    .items(&[&file_menu, &edit_menu])
                    .build()?;
                app.set_menu(menu)?;
            }

            let data_dir = app
                .path()
                .app_data_dir()
                .map_err(|e| format!("app data dir: {e}"))?;
            let storage = std::env::var("SUIREN_STORAGE_ROOT")
                .unwrap_or_else(|_| data_dir.join("files").to_string_lossy().into_owned());
            // Engine root: the directory that contains both models/ and
            // files/ (= the service storage root; service sends engine paths
            // as `files/...` so the storage dir MUST be named `files`).
            // Mirrors the dev layout
            // (engine-rust/ with engine-rust/files), so SUIREN_STORAGE_ROOT=
            // <dev stack>/engine-rust/files gives ENGINE_ROOT=<dev stack>.
            let engine_root = std::env::var("SUIREN_ENGINE_ROOT")
                .map(PathBuf::from)
                .unwrap_or_else(|_| {
                    Path::new(&storage)
                        .parent()
                        .unwrap_or(Path::new(&storage))
                        .to_path_buf()
                });
            let models_dir = engine_root.join("models");

            if std::env::var_os("SUIREN_NO_SIDECAR").is_none() {
                let key = app_key(&data_dir)?;
                // The sidecar's cwd is the storage root; it may not exist yet
                // on first launch (ENOENT would kill spawn).
                std::fs::create_dir_all(&storage).map_err(|e| format!("storage dir: {e}"))?;
                // Same defaults as the dev stack: the sidecar's cwd has no
                // service-rust/.env, so pin every framework config key the
                // service needs (missing config ⇒ framework 400 on all
                // app routes).
                let mut svc = std::process::Command::new(sidecar_bin("translation-service-rs"));
                svc.current_dir(&storage)
                    .env("TRANSLATION_STORAGE_ROOT", &storage)
                    .env("SUIREN_MODELS_DIR", &models_dir)
                    .env("SERVER_HOST", "127.0.0.1")
                    .env("SERVER_PORT", "8083")
                    .env("APP_NAME", "Suiren")
                    .env("APP_ENV", "production")
                    .env("APP_DEBUG", "false")
                    .env("APP_URL", "http://127.0.0.1:8083")
                    .env("APP_KEY", key);
                // The taggerd (Auto-Tag) child inherits the SERVICE's env:
                // give it the same ORT assembly the engine spawn uses, or it
                // dies at session init — the dylib is not on the system.
                let ort_res = app
                    .path()
                    .resolve("ort", tauri::path::BaseDirectory::Resource)
                    .unwrap_or_default();
                let svc_ort = assemble_ort_runtime(&data_dir, &ort_res);
                if svc_ort.is_file() {
                    let rt = runtime_libs_dir(&data_dir);
                    let mut ld = format!(
                        "{}:{}",
                        ort_res.display(),
                        svc_ort.parent().unwrap_or(Path::new(".")).display()
                    );
                    if rt.is_dir() {
                        ld = format!("{ld}:{}", rt.display());
                    }
                    svc.env("ORT_DYLIB_PATH", &svc_ort)
                        .env("LD_LIBRARY_PATH", &ld)
                        // Tagger stays on CPU: the engine may hold GBs of
                        // VRAM mid-job, and a ViT classifier costs ~10 s on
                        // CPU anyway — never compete for the GPU budget.
                        .env("ENGINE_EP", "cpu");
                }
                pdeathsig(&mut svc);
                let spawned = svc.spawn();
                match spawned {
                    Ok(child) => {
                        *app.state::<Service>().0.lock().unwrap() = Some(child);
                        eprintln!("suiren: service sidecar started (storage {storage})");
                    }
                    Err(e) => eprintln!("suiren: sidecar spawn failed: {e}"),
                }
            } else {
                eprintln!("suiren: SUIREN_NO_SIDECAR set, expecting service on :8083");
            }

            // engine sidecar ------------------------------------------------
            let _ = app.state::<EngineCtx>().0.set(engine_root.clone());
            let handle = app.handle().clone();
            let watch_engine = if std::env::var_os("SUIREN_NO_ENGINE").is_some() {
                eprintln!("suiren: SUIREN_NO_ENGINE set, expecting engine on :30790");
                false
            } else if engine_models_ready(&engine_root) {
                start_engine(&handle, &engine_root);
                false
            } else {
                eprintln!(
                    "suiren: engine models missing ({}), the setup wizard downloads them and the engine starts automatically",
                    ENGINE_MODEL_FILES
                        .iter()
                        .copied()
                        .filter(|f| !engine_root.join(f).is_file())
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                true
            };

            // Watch the engine for unsolicited deaths (see supervise_engine).
            // Started unconditionally: the slot may stay empty until the
            // setup wizard finishes the model download.
            if std::env::var_os("SUIREN_NO_ENGINE").is_none() {
                supervise_engine(handle.clone());
            }

            // watcher: start the engine once its model files show up
            if watch_engine {
                std::thread::spawn(move || {
                    while !engine_models_ready(&engine_root) {
                        std::thread::sleep(std::time::Duration::from_secs(5));
                    }
                    eprintln!("suiren: engine models ready, starting engine sidecar");
                    start_engine(&handle, &engine_root);
                });
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Suiren desktop")
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                app.state::<Engine>().paused.store(true, Ordering::Relaxed);
                if let Some(mut child) = app.state::<Engine>().child.lock().unwrap().take() {
                    let _ = child.kill();
                }
                if let Some(mut child) = app.state::<Service>().0.lock().unwrap().take() {
                    let _ = child.kill();
                }
            }
        });
}