//! Offline translation-model catalog + resumable downloader with progress.
//!
//! The web/desktop UI drives a "download model" button through:
//!   GET  /api/v1/models                  → catalog + presence + progress
//!   POST /api/v1/models/{id}/download    → start a background download
//!   GET  /api/v1/models/{id}/download    → progress of one model
//!
//! Downloads land in <storage>/models (override: SUIREN_MODELS_DIR); extra
//! presence-only search dirs via SUIREN_MODEL_SEARCH_DIRS (':' separated).
//! The baked-in catalog lists the official tencent GGUF repos; it can be
//! replaced wholesale by <storage>/models.catalog.json
//! ([{id,label,filename,url,approxBytes}]) for testing or mirrors.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

use laravel::http::StatusCode;
use laravel::prelude::*;
use serde::Serialize;
use serde_json::{json, Value};
use tokio::io::{AsyncWriteExt, BufWriter};
use tracing::{error, info, warn};

use crate::handlers::{error, ok_json};
use crate::storage::Storage;

#[derive(Clone)]
struct ModelDef {
    id: String,
    label: String,
    /// Relative path under the models dir; may include sub-directories
    /// (engine ONNX modules live in detector/dbnet/, ocr/manga-ocr/, ...).
    filename: String,
    url: String,
    approx_bytes: u64,
    sha256: Option<String>,
}

fn baked_catalog() -> Vec<ModelDef> {
    [
        (
            "hy-mt3-7b-q4",
            "Hy-MT3 7B Q4_K_M (recommended)",
            "Hy-MT3-7B-Q4_K_M.gguf",
            "https://huggingface.co/tencent/Hy-MT3-7B-GGUF/resolve/main/Hy-MT3-7B-Q4_K_M.gguf",
            5_145_531_232_u64,
            None,
        ),
        (
            "hy-mt3-1.8b-q4",
            "Hy-MT3 1.8B Q4_K_M (light)",
            "Hy-MT3-1.8B-Q4_K_M.gguf",
            "https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-Q4_K_M.gguf",
            1_350_000_000_u64,
            None,
        ),
        (
            "hy-mt1.5-7b-q4",
            "HY-MT1.5 7B Q4_K_M (legacy)",
            "HY-MT1.5-7B-Q4_K_M.gguf",
            "https://huggingface.co/tencent/HY-MT1.5-7B-GGUF/resolve/main/HY-MT1.5-7B-Q4_K_M.gguf",
            4_620_000_000_u64,
            None,
        ),
        // engine ONNX modules (paths relative to the ENGINE models dir)
        (
            "engine-dbnet",
            "Engine · deteksi teks (DBNet)",
            "detector/dbnet/model.onnx",
            "https://github.com/frederik-uni/manga-image-translator-rust/releases/download/dbnet-v1.0.0/model.onnx",
            305_997_429_u64,
            Some("7b348114b09015ce18373049c0ff90ce9a55fd3378cd33fd6209c80d1d04660e"),
        ),
        (
            "engine-mocr-enc",
            "Engine · OCR manga (encoder)",
            "ocr/manga-ocr/encoder_model.onnx",
            "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/encoder_model.onnx?download=true",
            343_454_249_u64,
            Some("15fa8155fe9bc1a7d25d9bb353debaa4def033d0174e907dbd2dd6d995def85f"),
        ),
        (
            "engine-mocr-dec",
            "Engine · OCR manga (decoder)",
            "ocr/manga-ocr/decoder_model.onnx",
            "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/decoder_model.onnx?download=true",
            117_480_262_u64,
            Some("ef7765261e9d1cdc34d89356986c2bbc2a082897f753a89605ae80fdfa61f5e8"),
        ),
        (
            "engine-mocr-vocab",
            "Engine · OCR manga (vocab)",
            "ocr/manga-ocr/vocab.txt",
            "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/vocab.txt",
            30_216_u64,
            Some("5cb5c5586d98a2f331d9f8828e4586479b0611bfba5d8c3b6dadffc84d6a36a3"),
        ),
        (
            "engine-lama-aot",
            "Engine · penghapus teks (LamaAot)",
            "inpainter/lama_aot/model.onnx",
            "https://github.com/frederik-uni/manga-image-translator-rust/releases/download/lama_aot/model.onnx",
            23_068_240_u64,
            Some("c5965aca4e5ffa8269051dca1fc30e379d2bded46e0a55366e299ade47086cfc"),
        ),
        (
            "engine-lama-large",
            "Engine · penghapus teks (LaMa Large)",
            "inpainter/lama_large/model.onnx",
            "https://github.com/frederik-uni/manga-image-translator-rust/releases/download/lama_large_512px/model.onnx",
            207_482_655_u64,
            None,
        ),
        (
            "engine-fontstyle-onnx",
            "Engine · gaya lettering SFX (classifier)",
            "font-style/yuzumarker-font-detection.onnx",
            "https://github.com/Shemhazaii/S.U.I.R.E.N/releases/download/font-style-assets/yuzumarker-font-detection.onnx",
            144_454_137_u64,
            Some("7789dd0c7a7477119b55aec7cd3df9cdd3e72059817a6dca40d7f3e0f6314830"),
        ),
        (
            "engine-fontstyle-kernels",
            "Engine · label gaya lettering SFX",
            "font-style/kernels.json",
            "https://github.com/Shemhazaii/S.U.I.R.E.N/releases/download/font-style-assets/kernels.json",
            64_414_u64,
            Some("5f2659670fd7151ad7767d9165076313ea87a68cdd7bb0662a748eb076cc7f3a"),
        ),
    ]
    .into_iter()
    .map(
        |(id, label, filename, url, approx_bytes, sha256)| ModelDef {
            id: id.into(),
            label: label.into(),
            filename: filename.into(),
            url: url.into(),
            approx_bytes,
            sha256: sha256.map(str::to_owned),
        },
    )
    .collect()
}

fn catalog(storage: &Storage) -> Vec<ModelDef> {
    let override_file = storage.root.join("models.catalog.json");
    if let Ok(raw) = std::fs::read_to_string(&override_file) {
        if let Ok(list) = serde_json::from_str::<Vec<Value>>(&raw) {
            let parsed: Vec<ModelDef> = list
                .iter()
                .filter_map(|v| {
                    Some(ModelDef {
                        id: v.get("id")?.as_str()?.to_string(),
                        label: v
                            .get("label")
                            .and_then(|v| v.as_str())
                            .unwrap_or("model")
                            .to_string(),
                        filename: v.get("filename")?.as_str()?.to_string(),
                        url: v.get("url")?.as_str()?.to_string(),
                        approx_bytes: v.get("approxBytes").and_then(|v| v.as_u64()).unwrap_or(0),
                        sha256: v.get("sha256").and_then(|v| v.as_str()).map(str::to_string),
                    })
                })
                .collect();
            if !parsed.is_empty() {
                return parsed;
            }
        }
    }
    baked_catalog()
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct DownloadState {
    status: &'static str, // "downloading" | "done" | "error"
    downloaded: u64,
    total: u64,
    error: Option<String>,
}

static DOWNLOADS: Mutex<Option<HashMap<String, DownloadState>>> = Mutex::new(None);

fn downloads() -> &'static Mutex<Option<HashMap<String, DownloadState>>> {
    &DOWNLOADS
}

fn set_state(id: &str, state: DownloadState) {
    let mut map = downloads().lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    map.insert(id.to_string(), state);
}

fn model_dir(storage: &Storage) -> PathBuf {
    match std::env::var("SUIREN_MODELS_DIR") {
        Ok(v) if !v.trim().is_empty() => PathBuf::from(v),
        _ => storage.root.join("models"),
    }
}

/// Returns the path of an existing model file, or None.
fn locate(storage: &Storage, filename: &str) -> Option<PathBuf> {
    let dirs = std::env::var("SUIREN_MODEL_SEARCH_DIRS")
        .unwrap_or_default()
        .split(':')
        .map(PathBuf::from)
        .chain(std::iter::once(model_dir(storage)))
        .collect::<Vec<_>>();
    dirs.into_iter()
        .map(|d| d.join(filename))
        .find(|p| p.is_file())
}

// ---------------------------------------------------------------- handlers

/// Rough runtime footprint per model kind, in MB, on top of the weights file.
/// GGUF numbers are grounded in observed runs (Hy-MT3 7B Q4: ~5.3 GB VRAM
/// resident incl. KV + buffers at n_ctx 4096); ONNX extras reflect the CUDA
/// graph + activation overhead measured on the 8 GB pipeline.
fn footprint(id: &str, filename: &str, bytes: u64) -> (u64, u64, bool) {
    let mb = bytes / 1_048_576;
    if filename.ends_with(".gguf") {
        // weights offload to the GPU; host keeps mmap page-cache + loader
        (280, mb + 420, true)
    } else {
        let extra: u64 = match id {
            "engine-dbnet" => 380,
            "engine-mocr-enc" => 420,
            "engine-mocr-dec" => 140,
            "engine-lama-aot" => 1250,
            "engine-fontstyle-onnx" => 250,
            _ => 150,
        };
        (mb / 4 + 60, mb + extra, false)
    }
}

#[laravel::routing::debug_handler]
pub async fn system_stats() -> laravel::Result<Response> {
    // host memory
    let (mut mem_total, mut mem_avail) = (0u64, 0u64);
    if let Ok(raw) = tokio::fs::read_to_string("/proc/meminfo").await {
        for line in raw.lines() {
            let mut it = line.split_whitespace();
            let (key, val) = (it.next().unwrap_or(""), it.next().unwrap_or("0"));
            let kb: u64 = val.parse().unwrap_or(0);
            match key {
                "MemTotal:" => mem_total = kb / 1024,
                "MemAvailable:" => mem_avail = kb / 1024,
                _ => {}
            }
        }
    }
    // GPU memory via nvidia-smi (absent GPU -> null, UI hides the VRAM bar)
    let mut gpus: Vec<Value> = vec![];
    if let Ok(out) = tokio::process::Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"])
        .output()
        .await
    {
        if out.status.success() {
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                if parts.len() == 3 {
                    gpus.push(json!({
                        "name": parts[0],
                        "totalMb": parts[1].parse::<u64>().unwrap_or(0),
                        "freeMb": parts[2].parse::<u64>().unwrap_or(0),
                    }));
                }
            }
        }
    }
    Ok(ok_json(json!({
        "success": true,
        "ram": { "totalMb": mem_total, "freeMb": mem_avail },
        "gpus": gpus,
    })))
}

#[laravel::routing::debug_handler]
pub async fn list_models(storage: Inject<Storage>) -> laravel::Result<Response> {
    let states = downloads()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_default();
    let models: Vec<Value> = catalog(&storage)
        .into_iter()
        .map(|def| {
            let existing = locate(&storage, &def.filename);
            let present = existing.is_some();
            let bytes = existing
                .as_ref()
                .and_then(|p| std::fs::metadata(p).ok())
                .map(|m| m.len())
                .unwrap_or(0);
            let (est_ram, est_vram, is_llama) =
                footprint(&def.id, &def.filename, if bytes > 0 { bytes } else { def.approx_bytes });
            json!({
                "id": def.id,
                "label": def.label,
                "filename": def.filename,
                "url": def.url,
                "approxBytes": def.approx_bytes,
                "present": present,
                "bytesOnDisk": bytes,
                "estRamMb": est_ram,
                "estVramMb": est_vram,
                "isLlama": is_llama,
                "download": states.get(&def.id),
            })
        })
        .collect();
    Ok(ok_json(json!({ "success": true, "models": models })))
}

#[laravel::routing::debug_handler]
pub async fn download_model(
    storage: Inject<Storage>,
    Params(id): Params<String>,
) -> laravel::Result<Response> {
    let def = match catalog(&storage).into_iter().find(|d| d.id == id) {
        Some(def) => def,
        None => return Ok(error(StatusCode::NOT_FOUND, "Unknown model id")),
    };
    if locate(&storage, &def.filename).is_some() {
        return Ok(ok_json(json!({ "success": true, "alreadyPresent": true })));
    }
    {
        let mut guard = downloads().lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(HashMap::new);
        if map
            .get(&id)
            .is_some_and(|s| s.status == "downloading")
        {
            return Ok(ok_json(
                json!({ "success": false, "error": "download already in progress" }),
            ));
        }
        map.insert(
            id.clone(),
            DownloadState {
                status: "downloading",
                downloaded: 0,
                total: def.approx_bytes,
                error: None,
            },
        );
    }
    let dir = model_dir(&storage);
    info!("model download started: {id} → {}", dir.display());
    tokio::spawn(run_download(def.clone(), dir));
    Ok(ok_json(json!({ "success": true, "started": true })))
}

#[laravel::routing::debug_handler]
pub async fn model_download_status(
    Params(id): Params<String>,
) -> laravel::Result<Response> {
    let state = downloads()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&id).cloned());
    match state {
        Some(s) => Ok(ok_json(json!({ "success": true, "download": s }))),
        None => Ok(ok_json(json!({ "success": true, "download": null }))),
    }
}

// ---------------------------------------------------------------- download

async fn run_download(def: ModelDef, dir: PathBuf) {
    let dest = dir.join(&def.filename);
    let part = dir.join(format!("{}.part", def.filename));
    if let Err(e) = std::fs::create_dir_all(dest.parent().unwrap_or(&dir)) {
        fail(&def.id, &format!("create dir: {e}"));
        return;
    }
    let resume_from = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);

    let client = match reqwest::Client::builder()
        .user_agent("suiren-translate-model-fetch")
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            fail(&def.id, &format!("client: {e}"));
            return;
        }
    };

    let req = client.get(&def.url);
    let req = if resume_from > 0 {
        req.header("Range", format!("bytes={resume_from}-"))
    } else {
        req
    };
    let resp = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            fail(&def.id, &format!("request: {e}"));
            return;
        }
    };
    let status = resp.status();
    if !(status.is_success() || status == reqwest::StatusCode::PARTIAL_CONTENT) {
        fail(&def.id, &format!("HTTP {status} from {}", def.url));
        return;
    }

    // total: from content-range on 206, content-length on 200
    let (mut downloaded, total, append) = if status == reqwest::StatusCode::PARTIAL_CONTENT {
        let total = resp
            .headers()
            .get("content-range")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.rsplit('/').next())
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(resume_from + def.approx_bytes);
        (resume_from, total, true)
    } else {
        let total = resp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(def.approx_bytes);
        (0, total, false)
    };

    let file = match tokio::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .append(append)
        .truncate(!append)
        .open(&part)
        .await
    {
        Ok(f) => f,
        Err(e) => {
            fail(&def.id, &format!("open part file: {e}"));
            return;
        }
    };
    let mut file = BufWriter::with_capacity(1 << 20, file);

    let mut resp = resp;
    let mut last_emit = downloaded;
    loop {
        let chunk = match resp.chunk().await {
            Ok(Some(bytes)) => bytes,
            Ok(None) => break,
            Err(e) => {
                let _ = file.flush().await;
                // keep the .part: a retry resumes from it
                set_state(
                    &def.id,
                    DownloadState {
                        status: "error",
                        downloaded,
                        total,
                        error: Some(format!("{e} (progress kept, retry to resume)")),
                    },
                );
                warn!("model download interrupted: {}: {e}", def.id);
                return;
            }
        };
        if let Err(e) = file.write_all(&chunk).await {
            let _ = file.flush().await;
            fail(&def.id, &format!("write: {e}"));
            return;
        }
        downloaded += chunk.len() as u64;
        if downloaded - last_emit >= (256 << 10) {
            set_state(
                &def.id,
                DownloadState {
                    status: "downloading",
                    downloaded,
                    total,
                    error: None,
                },
            );
            last_emit = downloaded;
        }
    }
    if let Err(e) = file.flush().await {
        fail(&def.id, &format!("flush: {e}"));
        return;
    }
    if let Some(want) = &def.sha256 {
        match hash_file(&part).await {
            Ok(got) if got == *want => {}
            Ok(got) => {
                let _ = tokio::fs::remove_file(&part).await;
                fail(
                    &def.id,
                    &format!("sha256 mismatch (got {got}, want {want}) — download discarded"),
                );
                return;
            }
            Err(e) => {
                fail(&def.id, &format!("hash: {e}"));
                return;
            }
        }
    }
    if let Err(e) = tokio::fs::rename(&part, &dest).await {
        fail(&def.id, &format!("rename: {e}"));
        return;
    }
    set_state(
        &def.id,
        DownloadState {
            status: "done",
            downloaded,
            total: downloaded,
            error: None,
        },
    );
    info!("model download complete: {} ({} bytes)", def.id, downloaded);
}

async fn hash_file(path: &std::path::Path) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    let mut file = tokio::fs::File::open(path).await.map_err(|e| e.to_string())?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        use tokio::io::AsyncReadExt;
        let n = file.read(&mut buf).await.map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn fail(id: &str, msg: &str) {
    error!("model download failed: {id}: {msg}");
    set_state(
        id,
        DownloadState {
            status: "error",
            downloaded: 0,
            total: 0,
            error: Some(msg.to_string()),
        },
    );
}
