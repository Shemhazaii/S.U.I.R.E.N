//! Suiren desktop shell: webview over the statically exported Next.js app
//! plus managed sidecars of the Rust queue/API service AND the Rust engine.
//!
//! The engine ONNX models (~750 MB) and the translator GGUF are fetched on
//! demand through the service model-download API (setup wizard in the
//! dashboard); a CUDA llama-server build is bundled too and auto-starts only
//! when nothing already answers on the translator endpoint — see
//! desktop/README.md. When files arrive while the app is running, a watcher
//! thread starts the engine / llama-server without needing a relaunch.
//! SUIREN_NO_SIDECAR=1 skips the service, SUIREN_NO_ENGINE=1 the engine,
//! SUIREN_NO_LLAMA=1 the translator runtime.

use std::net::ToSocketAddrs;
use std::path::{Path, PathBuf};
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
struct Engine(Mutex<Option<std::process::Child>>);
struct Llama(Mutex<Option<std::process::Child>>);

/// Where/how to (re)spawn llama-server; set once during setup so Tauri
/// commands can restart it when the user flips GPU/CPU mode.
struct LlamaCtx(std::sync::OnceLock<(std::path::PathBuf, String)>);
/// Engine root, set once during setup so the EP toggle can respawn the engine.
struct EngineCtx(std::sync::OnceLock<std::path::PathBuf>);

fn llama_cpu_flag(data_dir: &Path) -> bool {
    std::fs::read_to_string(data_dir.join("llama-cpu"))
        .map(|s| s.trim() == "1")
        .unwrap_or(false)
}

/// True when the engine's ONNX models (detector/OCR/inpainter) may run on the
/// GPU. Default false: the translator GGUF usually fills the card, and an
/// accidental OOM kills every sidecar. Opt-in via the UI toggle.
fn engine_gpu_flag(data_dir: &Path) -> bool {
    std::fs::read_to_string(data_dir.join("engine-gpu"))
        .map(|s| s.trim() == "1")
        .unwrap_or(false)
}

/// True when the translator runs inside the engine process
/// (translator=local_llama) and the llama-server sidecar is not started at
/// all — one less process, and the GGUF only occupies VRAM during the
/// translate stage. Opt-in via the UI toggle.
fn engine_llama_flag(data_dir: &Path) -> bool {
    std::fs::read_to_string(data_dir.join("engine-llama"))
        .map(|s| s.trim() == "1")
        .unwrap_or(false)
}

/// True when something (llama-server, Strata, anything) already answers on
/// the translator endpoint's host:port — then we must NOT start a second one.
fn endpoint_live(base: &str) -> bool {
    let rest = base.split_once("://").map(|(_, r)| r).unwrap_or(base);
    let hostport = rest.split('/').next().unwrap_or("");
    let (host, port) = match hostport.rsplit_once(':') {
        Some((h, p)) => (h, p.parse().unwrap_or(0)),
        None => (hostport, if base.starts_with("https") { 443 } else { 80 }),
    };
    if host.is_empty() || port == 0 {
        return false;
    }
    match (host, port).to_socket_addrs() {
        Ok(addrs) => addrs
            .map(|a| std::net::TcpStream::connect_timeout(&a, std::time::Duration::from_millis(800)).is_ok())
            .any(|ok| ok),
        Err(_) => false,
    }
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
    const PREF: [&str; 3] = [
        "Hy-MT3-7B-Q4_K_M.gguf",
        "Hy-MT3-1.8B-Q4_K_M.gguf",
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

fn engine_models_ready(engine_root: &Path) -> bool {
    ENGINE_MODEL_FILES.iter().all(|f| engine_root.join(f).is_file())
}

/// Spawn the engine sidecar. Caller must have checked the model gate.
fn start_engine(app: &AppHandle, engine_root: &Path) {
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
    let mut cmd = std::process::Command::new(sidecar_bin("simple-runtime"));
    cmd.args(["ws", "--port", "30790"])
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
        .env("ORT_DYLIB_PATH", &ort)
        .env("LD_LIBRARY_PATH", &ld_path)
        .env("CUSTOM_OPENAI_API_BASE", "http://127.0.0.1:8180/v1")
        .env("RUST_LOG", "info");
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
    let spawned = cmd.spawn();
    match spawned {
        Ok(child) => {
            *app.state::<Engine>().0.lock().unwrap() = Some(child);
            eprintln!(
                "suiren: engine sidecar started (root {})",
                engine_root.display()
            );
        }
        Err(e) => eprintln!("suiren: engine sidecar failed: {e}"),
    }
}

/// Spawn llama-server when the endpoint is dead and a GGUF exists.
/// Returns: true = started, false = skipped on purpose or failed (stop trying).
fn try_start_llama(app: &AppHandle, engine_root: &Path, base: &str) -> bool {
    if endpoint_live(base) {
        eprintln!("suiren: translator endpoint {base} already live, not starting llama-server");
        return true;
    }
    if app
        .path()
        .app_data_dir()
        .map(|d| engine_llama_flag(&d))
        .unwrap_or(false)
    {
        eprintln!("suiren: translator runs in-engine (local_llama), skipping llama-server");
        return false;
    }
    let preferred = app
        .path()
        .app_data_dir()
        .ok()
        .and_then(|d| std::fs::read_to_string(d.join("llama-model")).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let gguf = match find_gguf(engine_root, preferred.as_deref()) {
        Some(g) => g,
        None => return false, // not downloaded yet — the watcher will retry
    };
    // NOTE: shipped as bundled resources (NOT externalBin):
    // linuxdeploy's libdep scan over usr/bin sidecars would
    // copy the host's entire CUDA stack (cublasLt ~550 MB,
    // driver stub) into the AppImage. Resource dirs are not
    // scanned, and we spawn the shim ourselves.
    let llama_dir = app
        .path()
        .resolve("llama", tauri::path::BaseDirectory::Resource)
        .unwrap_or_default();
    // llama.cpp's Windows prebuilt ships llama-server.exe + its DLLs flat in
    // one dir (the loader picks them up from the exe dir, no PATH needed).
    #[cfg(windows)]
    let llama_bin = llama_dir.join("llama-server.exe");
    #[cfg(not(windows))]
    let llama_bin = llama_dir.join("llama-server");
    if !llama_bin.is_file() {
        eprintln!("suiren: bundled llama runtime missing under {}; starting external llama or Strata instead", llama_dir.display());
        return true; // do not keep watching for a GGUF we cannot run
    }
    let port = base
        .split_once("://")
        .map(|(_, r)| r.split('/').next().unwrap_or("").rsplit_once(':').map(|(_, p)| p.to_string()))
        .flatten()
        .unwrap_or_else(|| "8180".to_string());
    // Bundled llama .so set deliberately excludes the CUDA
    // runtime stack (kept on the host), so extend the library
    // search path with the usual CUDA locations.
    let mut libpath = llama_dir.to_string_lossy().into_owned();
    for dir in ["/usr/local/cuda/lib64", "/opt/cuda/lib64", "/usr/lib/cuda"] {
        if Path::new(dir).is_dir() {
            libpath.push(':');
            libpath.push_str(dir);
        }
    }
    // User-selectable inference device (llama-cpu flag file, flipped from
    // the UI). CPU mode: no GPU layers, no VRAM fit logic.
    let cpu = llama_cpu_flag(
        &app.path()
            .app_data_dir()
            .unwrap_or_default(),
    );
    let (ngl, fit) = if cpu { ("0", "off") } else { ("99", "on") };
    let spawned = std::process::Command::new(&llama_bin)
        .args([
            "-m",
            &gguf.to_string_lossy(),
            "-c",
            "4096",
            "-ngl",
            ngl,
            "-fa",
            "on",
            "--fit",
            fit,
            "--host",
            "127.0.0.1",
            "--port",
            &port,
        ])
        // GPU mode: park the model in RAM after 2 idle minutes so the engine
        // (or anything else) can use VRAM while the user edits; the next
        // translate request wakes it back up automatically.
        .args(if cpu {
            Vec::new()
        } else {
            vec!["--sleep-idle-seconds", "120"]
        })
        .env("LD_LIBRARY_PATH", &libpath)
        .spawn();
    match spawned {
        Ok(child) => {
            *app.state::<Llama>().0.lock().unwrap() = Some(child);
            eprintln!(
                "suiren: llama-server sidecar starting on :{port} (model {}, {})",
                gguf.file_name().unwrap_or_default().to_string_lossy(),
                if cpu { "CPU" } else { "GPU" }
            );
            if !cpu {
                // VRAM may be occupied by games/other models: a GPU-mode load
                // dies fast. Watch our own child; on abnormal exit switch to
                // CPU once and remember it (health dots go green again).
                let app2 = app.clone();
                let base2 = base.to_string();
                std::thread::spawn(move || {
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
                    while std::time::Instant::now() < deadline {
                        std::thread::sleep(std::time::Duration::from_secs(5));
                        if endpoint_live(&base2) {
                            return; // model loaded, done watching
                        }
                        let died = {
                            let st = app2.state::<Llama>();
                            let mut g = st.0.lock().unwrap();
                            match g.as_mut() {
                                Some(c) => matches!(c.try_wait(), Ok(Some(st)) if !st.success()),
                                // handle replaced on purpose (toggle/restart)
                                None => return,
                            }
                        };
                        if died {
                            eprintln!(
                                "suiren: GPU translator died (VRAM busy?);                                  falling back to CPU inference"
                            );
                            if let Ok(dir) = app2.path().app_data_dir() {
                                let _ = std::fs::write(dir.join("llama-cpu"), "1");
                            }
                            if let Some((root, b)) = app2.state::<LlamaCtx>().0.get() {
                                try_start_llama(&app2, root, b);
                            }
                            return;
                        }
                    }
                });
            }
            true
        }
        Err(e) => {
            eprintln!("suiren: llama-server sidecar failed: {e}");
            true // spawn error: retrying the same binary makes no sense
        }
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

/// true = translator runs CPU-only.
#[tauri::command]
fn get_llama_mode(app: tauri::AppHandle) -> bool {
    llama_cpu_flag(&app.path().app_data_dir().unwrap_or_default())
}

/// Flip GPU/CPU inference and restart llama-server so it takes effect now.
#[tauri::command]
fn set_llama_mode(app: tauri::AppHandle, cpu: bool) -> Result<bool, String> {
    let data_dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
    std::fs::write(data_dir.join("llama-cpu"), if cpu { "1" } else { "0" })
        .map_err(|e| e.to_string())?;
    if let Some(mut child) = app.state::<Llama>().0.lock().unwrap().take() {
        let _ = child.kill();
        let _ = child.wait();
        // give the port a beat to be released
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    if let Some((root, base)) = app.state::<LlamaCtx>().0.get() {
        try_start_llama(&app, root, base);
    }
    Ok(cpu)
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

/// Pick the GGUF llama-server loads and restart it so the swap happens now.
#[tauri::command]
fn set_llama_model(app: tauri::AppHandle, filename: String) -> Result<String, String> {
    let data_dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
    std::fs::write(data_dir.join("llama-model"), filename.trim())
        .map_err(|e| e.to_string())?;
    if let Some(mut child) = app.state::<Llama>().0.lock().unwrap().take() {
        let _ = child.kill();
        let _ = child.wait();
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    if let Some((root, base)) = app.state::<LlamaCtx>().0.get() {
        try_start_llama(&app, root, base);
    }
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
    if let Some(mut child) = app.state::<Engine>().0.lock().unwrap().take() {
        let _ = child.kill();
        let _ = child.wait();
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    if let Some(root) = app.state::<EngineCtx>().0.get() {
        start_engine(&app, root);
    }
    Ok(gpu)
}

/// true = the translator runs inside the engine (local_llama) and no
/// llama-server sidecar is started.
#[tauri::command]
fn get_engine_llama(app: tauri::AppHandle) -> bool {
    engine_llama_flag(&app.path().app_data_dir().unwrap_or_default())
}

/// Move the translator between the llama-server sidecar and the engine
/// process. The engine already carries LOCAL_LLAMA_MODEL, so no engine
/// restart is needed — turning it on kills the sidecar, off restarts it.
#[tauri::command]
fn set_engine_llama(app: tauri::AppHandle, on: bool) -> Result<bool, String> {
    let data_dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
    std::fs::write(data_dir.join("engine-llama"), if on { "1" } else { "0" })
        .map_err(|e| e.to_string())?;
    if on {
        if let Some(mut child) = app.state::<Llama>().0.lock().unwrap().take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    } else if let Some((root, base)) = app.state::<LlamaCtx>().0.get() {
        try_start_llama(&app, root, base);
    }
    Ok(on)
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
        .manage(Engine(Mutex::new(None)))
        .manage(Llama(Mutex::new(None)))
        .manage(LlamaCtx(std::sync::OnceLock::new()))
        .manage(EngineCtx(std::sync::OnceLock::new()))
        .invoke_handler(tauri::generate_handler![
            get_llama_mode,
            set_llama_mode,
            get_llama_model,
            set_llama_model,
            get_engine_mode,
            set_engine_mode,
            get_engine_llama,
            set_engine_llama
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
                let spawned = std::process::Command::new(sidecar_bin("translation-service-rs"))
                    .current_dir(&storage)
                    .env("TRANSLATION_STORAGE_ROOT", &storage)
                    .env("SUIREN_MODELS_DIR", &models_dir)
                    .env("SERVER_HOST", "127.0.0.1")
                    .env("SERVER_PORT", "8083")
                    .env("APP_NAME", "Suiren")
                    .env("APP_ENV", "production")
                    .env("APP_DEBUG", "false")
                    .env("APP_URL", "http://127.0.0.1:8083")
                    .env("APP_KEY", key)
                    .spawn();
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

            // translator runtime: bundled llama-server, only when nothing
            // already answers on the endpoint; a GGUF that arrives later is
            // picked up by the watcher — no relaunch needed.
            let watch_llama = if std::env::var_os("SUIREN_NO_LLAMA").is_some() {
                eprintln!("suiren: SUIREN_NO_LLAMA set, translator runtime left to the user");
                false
            } else {
                let base = std::env::var("CUSTOM_OPENAI_API_BASE")
                    .unwrap_or_else(|_| "http://127.0.0.1:8180/v1".to_string());
                let _ = app
                    .state::<LlamaCtx>()
                    .0
                    .set((engine_root.clone(), base.clone()));
                // false = GGUF not there yet → keep watching; true = started /
                // endpoint already live / fatal spawn error → done
                !try_start_llama(&handle, &engine_root, &base)
            };

            // watcher: start whatever was gated at boot, once its files show up
            if watch_engine || watch_llama {
                let base = std::env::var("CUSTOM_OPENAI_API_BASE")
                    .unwrap_or_else(|_| "http://127.0.0.1:8180/v1".to_string());
                std::thread::spawn(move || {
                    let mut eng = watch_engine;
                    let mut llm = watch_llama;
                    while eng || llm {
                        std::thread::sleep(std::time::Duration::from_secs(5));
                        if eng && engine_models_ready(&engine_root) {
                            eprintln!("suiren: engine models ready, starting engine sidecar");
                            start_engine(&handle, &engine_root);
                            eng = false;
                        }
                        if llm && try_start_llama(&handle, &engine_root, &base) {
                            llm = false;
                        }
                    }
                });
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Suiren desktop")
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                if let Some(mut child) = app.state::<Llama>().0.lock().unwrap().take() {
                    let _ = child.kill();
                }
                if let Some(mut child) = app.state::<Engine>().0.lock().unwrap().take() {
                    let _ = child.kill();
                }
                if let Some(mut child) = app.state::<Service>().0.lock().unwrap().take() {
                    let _ = child.kill();
                }
            }
        });
}
