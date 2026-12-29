//! HTTP handlers — JSON contract mirrors the old Java service 1:1 so the
//! Next.js web app is unchanged. Intentionally no auth: this service is a
//! LAN-only component behind the web app.

use std::path::{Path, PathBuf};
use std::time::Duration;

use axum::body::Bytes;
use axum::http::header;
use laravel::http::{File, UploadedFile};
use laravel::prelude::*;
use serde_json::{Value, json};
use tokio::time::timeout;
use tracing::{info, warn};

use crate::registry::{JobView, Registry, now_iso};
use crate::services::suiren::Suiren;
use crate::storage::{Storage, IMAGE_EXTS};

// ---------------------------------------------------------------- responses

fn json_response(status: StatusCode, value: Value) -> Response {
    let mut resp = Json(value).into_response();
    *resp.status_mut() = status;
    resp
}

pub(crate) fn ok_json(value: Value) -> Response {
    json_response(StatusCode::OK, value)
}

pub(crate) fn error(status: StatusCode, msg: impl Into<String>) -> Response {
    json_response(status, json!({ "error": msg.into() }))
}

pub(crate) fn serve_file(path: &Path, cache: Option<&str>) -> Response {
    if !path.is_file() {
        return error(StatusCode::NOT_FOUND, "Not Found");
    }
    let mut file = File::new(path);
    if let Some(c) = cache {
        file = file.with_header("cache-control", c);
    }
    file.into_response()
}

// ---------------------------------------------------------------- helpers

pub(crate) fn is_safe_name(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.')
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(v) = u8::from_str_radix(&input[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn stem(name: &str) -> String {
    match name.rfind('.') {
        Some(dot) if dot > 0 => name[..dot].to_string(),
        _ => name.to_string(),
    }
}

/// Resolve a user-supplied relative name strictly under `root`.
fn safe_join(root: &Path, name: &Path) -> Option<PathBuf> {
    let joined = root.join(name);
    let name_str = name.to_string_lossy();
    if name_str.contains("..") || name_str.contains('\0') || name.is_absolute() {
        return None;
    }
    let resolved = joined.as_path();
    if resolved.starts_with(root) {
        Some(resolved.to_path_buf())
    } else {
        None
    }
}

fn collect_images(root: &Path) -> Vec<(String, u64, i64)> {
    let mut out = Vec::new();
    if !root.is_dir() {
        return out;
    }
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(String, u64, i64)>) {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    let seg = path.file_name().unwrap_or_default().to_string_lossy().to_string();
                    if seg == "backgrounds" || seg == "blocks" {
                        continue;
                    }
                    walk(root, &path, out);
                } else if let Some(name) = path.file_name().map(|v| v.to_string_lossy().into_owned()) {
                    let lower = name.to_lowercase();
                    if lower.ends_with(".png")
                        || lower.ends_with(".webp")
                        || lower.ends_with(".jpg")
                        || lower.ends_with(".jpeg")
                    {
                        let meta = path.metadata().ok();
                        let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
                        let modified = meta
                            .as_ref()
                            .and_then(|m| m.modified().ok())
                            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                            .map(|d| d.as_millis() as i64)
                            .unwrap_or(0);
                        let rel = path.strip_prefix(root).unwrap_or(&path);
                        let rel = if rel.components().count() > 1 {
                            rel.to_string_lossy().replace('\\', "/")
                        } else {
                            name.clone()
                        };
                        out.push((rel, size, modified));
                    }
                }
            }
        }
    }
    walk(root, root, &mut out);
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn response_view(job: &JobView) -> Value {
    serde_json::to_value(job).unwrap_or_else(|_| json!({"jobId": job.job_id}))
}

// ---------------------------------------------------------------- forms

#[allow(non_snake_case)]
#[laravel::input]
#[validate(anyone)]
pub struct BatchForm {
    #[validate(required, extensions("zip", "cbz", "jpg", "jpeg", "png", "webp", "bmp"))]
    pub file: UploadedFile,
    /// Project import only: "1"/"true"/"on" starts the full pipeline run
    /// immediately after import; anything else leaves the project DRAFT
    /// (stages driven from the editor). The project flow has no separate
    /// "job submit" any more — importing IS creating the project.
    pub start: Option<String>,
    pub sourceLang: Option<String>,
    pub targetLang: Option<String>,
    pub translator: Option<String>,
    pub fontFamily: Option<String>,
    /// JSON string: {"apiBase","apiKey","model"} — BYOK cloud endpoint
    pub customOpenAi: Option<String>,
    /// "true"/"1"/"on": run the LLM proofreading pass after translation
    pub proofread: Option<String>,
    /// OCR backend: "auto"|"mangaocr"|"tesseract"|"ocr48px"|"ctc48px"|"native"
    pub ocr: Option<String>,
    /// Detector backend: "auto"|"rfdetr"|"paddle"|"ctd" (default DBNet)
    pub detector: Option<String>,
    /// Extra instructions injected into the translator (and future prompt-
    /// capable inpainters) system prompt. Free text, optional.
    pub injectPrompt: Option<String>,
    /// Inpainter backend: null/"lama" (default) or "diffusion"
    /// (Qwen-Image-2.1 via ComfyUI sidecar; requires setup_diffusion.sh)
    pub inpainter: Option<String>,
    /// Instruction for the diffusion inpainter (ignored by LaMa)
    pub inpaintPrompt: Option<String>,
    /// Koharu-style review gate: detector confidence bar (0..1); areas below
    /// it stay un-inpainted as manual-edit stubs. Empty/off = disabled.
    pub reviewBelow: Option<String>,
    /// Onomatopoeia/SFX detection: "0"/"false"/"off" = skip; anything else
    /// (or empty) = on. Gates the RF-DETR onomatopoeia class + DBNet SFX retry.
    pub onomatopoeia: Option<String>,
    /// Onomatopoeia acceptance bar (0..1); empty = detector built-in default.
    pub onomatopoeiaThreshold: Option<String>,
    /// SFX style-match: "0" = onomatope ikut font global; else engine default.
    pub sfxStyle: Option<String>,
    /// Censor-bar decensor pre-stage: "1"/"on" enables; empty/off = off.
    pub decensor: Option<String>,
    /// "0"/"off" = use the regular Qwen weights for decensor; else the
    /// uncensored fine-tune (default).
    pub decensorUncensored: Option<String>,
    /// Custom decensor edit instruction; empty = engine default wording.
    pub decensorPrompt: Option<String>,
    /// "1"/"on" = use the Er0mangaSeg segmentor for decensor bar detection.
    pub decensorSeg: Option<String>,
    /// Segmentor probability cutoff (0-1); empty = engine default.
    pub decensorSegThreshold: Option<String>,
    /// "1"/"on" = also repaint mosaic/pixelated censoring (default off).
    pub decensorMosaic: Option<String>,
    /// Edit instruction for paper-WHITE censor strokes; empty = engine default.
    pub decensorWhitePrompt: Option<String>,
    /// Gap (page px) under which separate bars are repainted as one crop;
    /// empty = engine default.
    pub decensorBarGroup: Option<String>,
    /// Decensor edit model: "flux2_klein", "flux3_klein" or "qwen_edit";
    /// empty/unknown = engine default backend.
    pub decensorBackend: Option<String>,
    /// Page colorization: "1"/"on" paints black-and-white pages in color
    /// after the inpainter; empty/off = off.
    pub colorize: Option<String>,
    /// Pipeline subset for "edit only" runs: comma list of "translate" and
    /// "finish" (finish = inpaint + render). Detection/OCR always run.
    /// Empty or both = full pipeline.
    pub stages: Option<String>,
}

#[allow(non_snake_case)]
#[laravel::input]
#[validate(anyone)]
pub struct SingleForm {
    #[validate(required, extensions("jpg", "jpeg", "png", "webp", "bmp"))]
    pub file: UploadedFile,
    pub sourceLang: Option<String>,
    pub targetLang: Option<String>,
    pub translator: Option<String>,
    pub fontFamily: Option<String>,
    pub customOpenAi: Option<String>,
    pub proofread: Option<String>,
    pub ocr: Option<String>,
    pub detector: Option<String>,
    pub injectPrompt: Option<String>,
    pub inpainter: Option<String>,
    pub inpaintPrompt: Option<String>,
    pub reviewBelow: Option<String>,
    pub onomatopoeia: Option<String>,
    pub onomatopoeiaThreshold: Option<String>,
    /// SFX style-match: "0" = onomatope ikut font global; else engine default.
    pub sfxStyle: Option<String>,
    /// Censor-bar decensor pre-stage: "1"/"on" enables; empty/off = off.
    pub decensor: Option<String>,
    /// "0"/"off" = use the regular Qwen weights for decensor; else the
    /// uncensored fine-tune (default).
    pub decensorUncensored: Option<String>,
    /// Custom decensor edit instruction; empty = engine default wording.
    pub decensorPrompt: Option<String>,
    /// "1"/"on" = use the Er0mangaSeg segmentor for decensor bar detection.
    pub decensorSeg: Option<String>,
    /// Segmentor probability cutoff (0-1); empty = engine default.
    pub decensorSegThreshold: Option<String>,
    /// "1"/"on" = also repaint mosaic/pixelated censoring (default off).
    pub decensorMosaic: Option<String>,
    /// Edit instruction for paper-WHITE censor strokes; empty = engine default.
    pub decensorWhitePrompt: Option<String>,
    /// Gap (page px) under which separate bars are repainted as one crop;
    /// empty = engine default.
    pub decensorBarGroup: Option<String>,
    /// Decensor edit model: "flux2_klein", "flux3_klein" or "qwen_edit";
    /// empty/unknown = engine default backend.
    pub decensorBackend: Option<String>,
    /// Page colorization: "1"/"on" paints black-and-white pages in color
    /// after the inpainter; empty/off = off.
    pub colorize: Option<String>,
}

/// Parse the review-gate form field into a detector-confidence bar; None or
/// unparseable = disabled.
fn review_gate_choice(form_value: Option<String>) -> Option<f64> {
    let raw = form_value?.trim().to_string();
    if raw.is_empty() {
        return None;
    }
    // bare "1"/"true"/"on" from simple toggles = a sane default bar
    if matches!(raw.as_str(), "true" | "on" | "yes") {
        return Some(0.45);
    }
    let v: f64 = raw.parse().ok()?;
    (v > 0.0 && v < 1.0).then_some(v)
}

/// Parse the onomatopoeia toggle form field; empty = engine default (on).
fn onomatopoeia_choice(form_value: Option<String>) -> Option<bool> {
    let raw = form_value?.trim().to_lowercase();
    if raw.is_empty() {
        return None;
    }
    Some(!matches!(raw.as_str(), "0" | "false" | "off" | "no"))
}

/// Parse the onomatopoeia acceptance bar; empty/unparseable/out-of-range =
/// None = detector built-in default.
fn onomatopoeia_threshold_choice(form_value: Option<String>) -> Option<f64> {
    let raw = form_value?.trim().to_string();
    if raw.is_empty() {
        return None;
    }
    let v: f64 = raw.parse().ok()?;
    (v > 0.0 && v < 1.0).then_some(v)
}

/// Parse the decensor backend form field into the engine cmd value; empty or
/// unrecognised = None = engine default backend.
fn decensor_backend_choice(form_value: Option<String>) -> Option<String> {
    let raw = form_value?.trim().to_lowercase();
    match raw.as_str() {
        "flux2_klein" | "flux2-klein" | "flux" => Some("flux2_klein".to_string()),
        "qwen_edit" | "qwen-edit" | "qwen" => Some("qwen_edit".to_string()),
        _ => None,
    }
}

/// Parse the BYOK form field (JSON string) into the engine cmd shape
/// {api_base?, api_key?, model?}; None when nothing usable was given.
fn byok(form_value: Option<String>) -> Option<serde_json::Value> {
    let raw = form_value?.trim().to_string();
    if raw.is_empty() {
        return None;
    }
    let v: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let pick = |k: &str| {
        v.get(k)
            .and_then(|x| x.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    };
    let mut obj = serde_json::Map::new();
    if let Some(s) = pick("apiBase") {
        obj.insert("api_base".into(), serde_json::Value::String(s));
    }
    if let Some(s) = pick("apiKey") {
        obj.insert("api_key".into(), serde_json::Value::String(s));
    }
    if let Some(s) = pick("model") {
        obj.insert("model".into(), serde_json::Value::String(s));
    }
    if obj.is_empty() {
        return None;
    }
    Some(serde_json::Value::Object(obj))
}

fn lang(form_value: Option<String>, default: &str) -> String {
    form_value
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| default.to_string())
}

/// Multipart checkboxes arrive as strings ("true"/"1"/"on").
fn truthy(form_value: Option<String>) -> bool {
    matches!(
        form_value.as_deref().map(str::trim),
        Some("true") | Some("1") | Some("on")
    )
}

/// Normalize the multipart "ocr" field to the engine's canonical token;
/// empty/"auto"/unrecognized becomes None (engine picks by source language).
fn ocr_choice(form_value: Option<String>) -> Option<String> {
    let v = form_value?.trim().to_lowercase();
    match v.as_str() {
        "" | "auto" => None,
        "tesseract" => Some("tesseract".into()),
        "master" => Some("master".into()),
        "mangaocr" | "manga_ocr" | "mocr" => Some("mangaocr".into()),
        "baberu" => Some("baberu".into()),
        "hayai" => Some("hayai".into()),
        "ocr48px" => Some("ocr48px".into()),
        "ctc48px" => Some("ctc48px".into()),
        "native" => Some("native".into()),
        _ => None,
    }
}

/// Normalize the multipart "detector" field to the engine's token;
/// empty/"auto"/unrecognized becomes None (engine default: DBNet).
fn detector_choice(form_value: Option<String>) -> Option<String> {
    let v = form_value?.trim().to_lowercase();
    match v.as_str() {
        "" | "auto" | "dbnet" => None,
        "rfdetr" => Some("rfdetr".into()),
        "paddle" => Some("paddle".into()),
        "ctd" => Some("ctd".into()),
        _ => None,
    }
}

// ---------------------------------------------------------------- single

/// Kick off a background diffusion-weight prefetch in the engine so the
/// first job using the diffusion inpainter does not stall on ~11 GB of
/// first-use downloads. Fire-and-forget: returns 202 as soon as the
/// command is queued; the engine emits inpainter_prefetch events and the
/// existing model_download_progress hook covers per-file progress.
#[laravel::routing::debug_handler]
pub async fn prefetch_diffusion(suiren: Inject<Suiren>) -> laravel::Result<Response> {
    match suiren.send(json!({ "type": "preload_inpainter", "model": "qwen_edit" })) {
        Ok(()) => Ok(ok_json(json!({ "success": true, "started": true }))),
        Err(e) => Ok(error(
            StatusCode::BAD_GATEWAY,
            format!("Failed to dispatch prefetch: {e}"),
        )),
    }
}

#[laravel::routing::debug_handler]
pub async fn submit_single(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    registry: Inject<Registry>,
    Valid(form): Valid<SingleForm>,
) -> laravel::Result<Response> {
    let client_name = form.file.client_name().to_string();
    let ext = client_name
        .rsplit_once('.')
        .map(|(_, e)| e.to_lowercase())
        .filter(|e| !e.is_empty() && Storage::is_supported_image(Path::new(&format!("x.{e}"))))
        .unwrap_or_else(|| "png".to_string());

    let job_id = uuid::Uuid::new_v4().to_string();
    let uploads = storage.uploads(&job_id);
    std::fs::create_dir_all(&uploads)?;
    let input = uploads.join(format!("input.{ext}"));
    std::fs::copy(form.file.path(), &input)?;

    let created = now_iso();
    let job = JobView {
        job_id: job_id.clone(),
        kind: "single".into(),
        tags: None,
        original_filename: Some(client_name),
        stages: None,
        source_lang: lang(form.sourceLang, "ja"),
        target_lang: lang(form.targetLang, "en"),
        translator: lang(form.translator, "offline"),
        font_family: form
            .fontFamily
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty()),
        custom_openai: byok(form.customOpenAi),
        proofread: truthy(form.proofread),
        ocr: ocr_choice(form.ocr),
        detector: detector_choice(form.detector),
        inject_prompt: form.injectPrompt.filter(|s| !s.trim().is_empty()),
        inpainter: form.inpainter.filter(|s| {
            s.starts_with("diffusion") || matches!(s.as_str(), "auto" | "lama" | "lama_large" | "lama_mpe")
        }),
        inpaint_prompt: form.inpaintPrompt.filter(|s| !s.trim().is_empty()),
        review_below: review_gate_choice(form.reviewBelow),
        onomatopoeia: onomatopoeia_choice(form.onomatopoeia),
        onomatopoeia_threshold: onomatopoeia_threshold_choice(form.onomatopoeiaThreshold),
        sfx_style: onomatopoeia_choice(form.sfxStyle),
        decensor: onomatopoeia_choice(form.decensor),
        colorize: onomatopoeia_choice(form.colorize),
        decensor_backend: decensor_backend_choice(form.decensorBackend),
        decensor_uncensored: onomatopoeia_choice(form.decensorUncensored),
        decensor_prompt: form.decensorPrompt.filter(|s| !s.trim().is_empty()),
        decensor_seg: onomatopoeia_choice(form.decensorSeg),
        decensor_seg_mosaic: onomatopoeia_choice(form.decensorMosaic),
        decensor_white_prompt: form.decensorWhitePrompt.filter(|s| !s.trim().is_empty()),
        decensor_bar_group: form
            .decensorBarGroup
            .as_ref()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|v| *v <= 256),
        decensor_seg_threshold: form
            .decensorSegThreshold
            .as_ref()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|v| (0.05..=0.95).contains(v)),
        status: "QUEUED".into(),
        created_at: created.clone(),
        updated_at: created,
        total_images: 1,
        completed_images: 0,
        failed_images: 0,
        current_image_index: 0,
        current_image_path: None,
        current_stage: None,
        current_step: 0,
        current_total_steps: 0,
        progress_detail: None,
        error_message: None,
        status_url: format!("/api/v1/translations/{job_id}"),
        result_url: format!("/api/v1/translations/{job_id}/result"),
        output_path: None,
        width: 0,
        height: 0,
    };
    registry.insert(job.clone());

    let Some(file_path) = storage.engine_rel(&input) else {
        registry.fail(&job_id, "storage path is not mapped to the engine files root");
        return Ok(error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Storage path is not mapped to the engine files root",
        ));
    };

    let mut cmd = json!({
        "type": "translate_manga_image",
        "job_id": job_id,
        "file_path": file_path,
        "source_lang": job.source_lang,
        "target_lang": job.target_lang,
        "translator": job.translator,
        "save_step_outputs": false,
        "persist_result": false,
    });
    apply_job_options(&mut cmd, &job);
    match suiren.send(cmd) {
        Ok(()) => {
            registry.update(&job_id, |j| j.status = "SUBMITTED".into());
        }
        Err(e) => {
            registry.fail(&job_id, &e);
            return Ok(json_response(
                StatusCode::ACCEPTED,
                response_view(&registry.get(&job_id).unwrap_or(job)),
            ));
        }
    }

    let job = registry.get(&job_id).unwrap_or(job);
    Ok(with_location(StatusCode::ACCEPTED, response_view(&job), &job.status_url))
}

fn with_location(status: StatusCode, value: Value, location: &str) -> Response {
    let mut resp = json_response(status, value);
    resp.headers_mut()
        .insert(header::LOCATION, location.parse().unwrap());
    resp
}

pub async fn get_single_status(
    registry: Inject<Registry>,
    Params(job_id): Params<String>,
) -> laravel::Result<Response> {
    match registry.get(&job_id) {
        Some(job) if job.kind == "single" => Ok(ok_json(response_view(&job))),
        _ => Ok(error(StatusCode::NOT_FOUND, "Not Found")),
    }
}

pub async fn get_single_result(
    registry: Inject<Registry>,
    Params(job_id): Params<String>,
) -> laravel::Result<Response> {
    let job = match registry.get(&job_id) {
        Some(job) if job.kind == "single" => job,
        _ => return Ok(error(StatusCode::NOT_FOUND, "Not Found")),
    };
    if job.status == "FAILED" {
        return Ok(json_response(
            StatusCode::UNPROCESSABLE_ENTITY,
            json!({
                "jobId": job_id,
                "status": job.status,
                "error": job.error_message.unwrap_or_else(|| "Translation failed".into()),
            }),
        ));
    }
    if job.status != "COMPLETED" {
        return Ok(json_response(
            StatusCode::CONFLICT,
            json!({
                "jobId": job_id,
                "status": job.status,
                "message": "Translation is not complete yet",
            }),
        ));
    }
    let out = match job.output_path.as_ref().map(PathBuf::from) {
        Some(out) if out.is_file() => out,
        _ => {
            return Ok(json_response(
                StatusCode::BAD_GATEWAY,
                json!({ "error": "Translation result image is missing" }),
            ));
        }
    };
    let file = File::download(&out)
        .name("translated.png")
        .with_header("x-translation-job-id", job_id.as_str())
        .with_header("x-image-width", &job.width.to_string())
        .with_header("x-image-height", &job.height.to_string());
    Ok(file.into_response())
}

// ---------------------------------------------------------------- batch submit

/// Project import — the single entry point of the project flow (no more
/// separate "job submit"). Accepts an archive (ZIP/CBZ) or a single image
/// and lands it in the project layout: extracted scans + seeded
/// results/<id>/originals, ready for stage runs. `start` truthy dispatches
/// the full pipeline run right away; otherwise the project stays DRAFT and
/// the user drives stages (detect / OCR / translate / inpaint) per page or
/// whole project from the editor.
#[laravel::routing::debug_handler]
pub async fn create_project(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    registry: Inject<Registry>,
    Valid(form): Valid<BatchForm>,
) -> laravel::Result<Response> {
    let leaf = Path::new(form.file.client_name())
        .file_name()
        .map(|v| v.to_string_lossy().into_owned())
        .unwrap_or_else(|| "page-1.png".to_string());
    let lower_leaf = leaf.to_lowercase();
    let is_image = !lower_leaf.ends_with(".zip")
        && !lower_leaf.ends_with(".cbz")
        && Storage::is_supported_image(Path::new(&leaf));
    let job_id = uuid::Uuid::new_v4().to_string();

    let total = match import_project_files(&storage, &form.file, &job_id, is_image, &leaf) {
        Ok(n) => n,
        Err(msg) => {
            let _ = std::fs::remove_dir_all(storage.uploads(&job_id));
            let _ = std::fs::remove_dir_all(storage.results(&job_id));
            let msg = if msg.contains("ZIP") || msg.contains("archive") {
                msg
            } else {
                "Failed to create project".to_string()
            };
            return Ok(error(StatusCode::BAD_REQUEST, msg));
        }
    };

    let created = now_iso();
    let job = JobView {
        job_id: job_id.clone(),
        kind: "batch".into(),
        tags: None,
        original_filename: Some(leaf),
        stages: stages_choice(form.stages),
        source_lang: lang(form.sourceLang, "ja"),
        target_lang: lang(form.targetLang, "en"),
        translator: lang(form.translator, "offline"),
        font_family: form
            .fontFamily
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty()),
        custom_openai: byok(form.customOpenAi),
        proofread: truthy(form.proofread),
        ocr: ocr_choice(form.ocr),
        detector: detector_choice(form.detector),
        inject_prompt: form.injectPrompt.filter(|s| !s.trim().is_empty()),
        inpainter: form.inpainter.filter(|s| {
            s.starts_with("diffusion") || matches!(s.as_str(), "auto" | "lama" | "lama_large" | "lama_mpe")
        }),
        inpaint_prompt: form.inpaintPrompt.filter(|s| !s.trim().is_empty()),
        review_below: review_gate_choice(form.reviewBelow),
        onomatopoeia: onomatopoeia_choice(form.onomatopoeia),
        onomatopoeia_threshold: onomatopoeia_threshold_choice(form.onomatopoeiaThreshold),
        sfx_style: onomatopoeia_choice(form.sfxStyle),
        decensor: onomatopoeia_choice(form.decensor),
        colorize: onomatopoeia_choice(form.colorize),
        decensor_backend: decensor_backend_choice(form.decensorBackend),
        decensor_uncensored: onomatopoeia_choice(form.decensorUncensored),
        decensor_prompt: form.decensorPrompt.filter(|s| !s.trim().is_empty()),
        decensor_seg: onomatopoeia_choice(form.decensorSeg),
        decensor_seg_mosaic: onomatopoeia_choice(form.decensorMosaic),
        decensor_white_prompt: form.decensorWhitePrompt.filter(|s| !s.trim().is_empty()),
        decensor_bar_group: form
            .decensorBarGroup
            .as_ref()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|v| *v <= 256),
        decensor_seg_threshold: form
            .decensorSegThreshold
            .as_ref()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|v| (0.05..=0.95).contains(v)),
        status: if truthy(form.start.clone()) { "QUEUED" } else { "DRAFT" }.into(),
        created_at: created.clone(),
        updated_at: created,
        total_images: total,
        completed_images: 0,
        failed_images: 0,
        current_image_index: 0,
        current_image_path: None,
        current_stage: None,
        current_step: 0,
        current_total_steps: 0,
        progress_detail: None,
        error_message: None,
        status_url: format!("/api/v1/translations/batch/{job_id}"),
        result_url: format!("/api/v1/translations/batch/{job_id}/result"),
        output_path: None,
        width: 0,
        height: 0,
    };
    let autostart = truthy(form.start);
    registry.insert(job.clone());
    if autostart {
        // Import + run in one shot: dispatch the folder pipeline over the
        // extracted scans, exactly what "Run" does later on a DRAFT.
        let extracted = storage.extracted(&job_id);
        let output = storage.translated(&job_id);
        let dispatch = match (storage.engine_rel(&extracted), storage.engine_rel(&output)) {
            (Some(folder_path), Some(output_folder)) => {
                let mut cmd = json!({
                    "type": "translate_manga_folder",
                    "job_id": job_id,
                    "folder_path": folder_path,
                    "source_lang": job.source_lang,
                    "target_lang": job.target_lang,
                    "translator": job.translator,
                    "output_folder": output_folder,
                });
                apply_job_options(&mut cmd, &job);
                suiren.send(cmd)
            }
            _ => Err("Storage path is not mapped to the engine files root".to_string()),
        };
        match dispatch {
            Ok(()) => {
                registry.update(&job_id, |j| j.status = "SUBMITTED".into());
            }
            Err(e) => {
                registry.fail(&job_id, &e);
            }
        }
    }
    Ok(ok_json(json!({
        "success": true,
        "jobId": job_id,
        "status": registry
            .get(&job_id)
            .map(|j| j.status)
            .unwrap_or_else(|| if autostart { "SUBMITTED".into() } else { "DRAFT".into() }),
        "editorUrl": format!("/jobs?id={job_id}"),
    })))
}

pub async fn submit_batch(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    registry: Inject<Registry>,
    Valid(form): Valid<BatchForm>,
) -> laravel::Result<Response> {
    let client_name = form.file.client_name().to_string();
    let job_id = uuid::Uuid::new_v4().to_string();

    let upload_dir = storage.uploads(&job_id);
    let extracted = storage.extracted(&job_id);
    let meta = storage.meta(&job_id);
    let output = storage.translated(&job_id);
    for dir in [&upload_dir, &extracted, &meta, &output] {
        std::fs::create_dir_all(dir)?;
    }
    let archive = upload_dir.join("input.zip");

    // Batch dispatch stays for legacy API clients (bridges, scripts) but
    // only speaks archives: single images import as projects.
    let lower_name = client_name.to_lowercase();
    if !lower_name.ends_with(".zip") && !lower_name.ends_with(".cbz") {
        let _ = std::fs::remove_dir_all(&upload_dir);
        return Ok(error(
            StatusCode::BAD_REQUEST,
            "Batch submit needs a ZIP/CBZ archive — import single images as projects",
        ));
    }

    let submit_result: Result<(), String> = (|| {
        std::fs::copy(form.file.path(), &archive).map_err(|e| e.to_string())?;
        storage
            .extract_archive(&archive, &extracted, &meta)
            .map_err(|e| e.to_string())?;
        let mut images: Vec<(String, u64, i64)> = Vec::new();
        collect_images_into(&extracted, &mut images);
        if images.is_empty() {
            return Err("ZIP archive does not contain supported images".to_string());
        }
        Ok(())
    })();

    if let Err(msg) = submit_result {
        let _ = std::fs::remove_dir_all(&upload_dir);
        let _ = std::fs::remove_dir_all(&storage.results(&job_id));
        let msg = if msg.contains("ZIP") {
            msg
        } else {
            "Failed to create batch translation job".to_string()
        };
        return Ok(error(StatusCode::BAD_REQUEST, msg));
    }

    let created = now_iso();
    let job = JobView {
        job_id: job_id.clone(),
        kind: "batch".into(),
        tags: None,
        original_filename: Some(
            Path::new(&client_name)
                .file_name()
                .map(|v| v.to_string_lossy().into_owned())
                .unwrap_or(client_name),
        ),
        stages: stages_choice(form.stages),
        source_lang: lang(form.sourceLang, "ja"),
        target_lang: lang(form.targetLang, "en"),
        translator: lang(form.translator, "offline"),
        font_family: form
            .fontFamily
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty()),
        custom_openai: byok(form.customOpenAi),
        proofread: truthy(form.proofread),
        ocr: ocr_choice(form.ocr),
        detector: detector_choice(form.detector),
        inject_prompt: form.injectPrompt.filter(|s| !s.trim().is_empty()),
        inpainter: form.inpainter.filter(|s| {
            s.starts_with("diffusion") || matches!(s.as_str(), "auto" | "lama" | "lama_large" | "lama_mpe")
        }),
        inpaint_prompt: form.inpaintPrompt.filter(|s| !s.trim().is_empty()),
        review_below: review_gate_choice(form.reviewBelow),
        onomatopoeia: onomatopoeia_choice(form.onomatopoeia),
        onomatopoeia_threshold: onomatopoeia_threshold_choice(form.onomatopoeiaThreshold),
        sfx_style: onomatopoeia_choice(form.sfxStyle),
        decensor: onomatopoeia_choice(form.decensor),
        colorize: onomatopoeia_choice(form.colorize),
        decensor_backend: decensor_backend_choice(form.decensorBackend),
        decensor_uncensored: onomatopoeia_choice(form.decensorUncensored),
        decensor_prompt: form.decensorPrompt.filter(|s| !s.trim().is_empty()),
        decensor_seg: onomatopoeia_choice(form.decensorSeg),
        decensor_seg_mosaic: onomatopoeia_choice(form.decensorMosaic),
        decensor_white_prompt: form.decensorWhitePrompt.filter(|s| !s.trim().is_empty()),
        decensor_bar_group: form
            .decensorBarGroup
            .as_ref()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|v| *v <= 256),
        decensor_seg_threshold: form
            .decensorSegThreshold
            .as_ref()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|v| (0.05..=0.95).contains(v)),
        status: "QUEUED".into(),
        created_at: created.clone(),
        updated_at: created,
        total_images: 0,
        completed_images: 0,
        failed_images: 0,
        current_image_index: 0,
        current_image_path: None,
        current_stage: None,
        current_step: 0,
        current_total_steps: 0,
        progress_detail: None,
        error_message: None,
        status_url: format!("/api/v1/translations/batch/{job_id}"),
        result_url: format!("/api/v1/translations/batch/{job_id}/result"),
        output_path: None,
        width: 0,
        height: 0,
    };
    registry.insert(job.clone());

    let folder_path = storage.engine_rel(&extracted);
    let output_folder = storage.engine_rel(&output);
    let dispatch = match (folder_path, output_folder) {
        (Some(folder_path), Some(output_folder)) => {
            let mut cmd = json!({
                "type": "translate_manga_folder",
                "job_id": job_id,
                "folder_path": folder_path,
                "source_lang": job.source_lang,
                "target_lang": job.target_lang,
                "translator": job.translator,
                "output_folder": output_folder,
            });
            apply_job_options(&mut cmd, &job);
            suiren.send(cmd)
        }
        _ => Err("Storage path is not mapped to the engine files root".to_string()),
    };

    match dispatch {
        Ok(()) => {
            registry.update(&job_id, |j| j.status = "SUBMITTED".into());
        }
        Err(e) => {
            registry.fail(&job_id, &e);
        }
    }

    let job = registry.get(&job_id).unwrap_or(job);
    Ok(with_location(StatusCode::ACCEPTED, response_view(&job), &job.status_url))
}

fn collect_images_into(root: &Path, out: &mut Vec<(String, u64, i64)>) {
    if let Ok(entries) = std::fs::read_dir(root) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_images_into(&path, out);
            } else if Storage::is_supported_image(&path) {
                out.push((
                    path.file_name().unwrap_or_default().to_string_lossy().into_owned(),
                    0,
                    0,
                ));
            }
        }
    }
}

/// Lay an imported file on disk in the PROJECT layout: uploads/ holds the
/// original upload, extracted/ the scans the folder pipeline reads, and
/// results/<id>/originals the untouched scans the editor shows before any
/// stage runs (and stage_page resolves as a base image). A single image
/// gets the same layout with exactly one page — the project flow has no
/// separate "single job" layout for imports any more.
fn import_project_files(
    storage: &Storage,
    file: &UploadedFile,
    job_id: &str,
    is_image: bool,
    leaf: &str,
) -> Result<i64, String> {
    let upload_dir = storage.uploads(job_id);
    let extracted = storage.extracted(job_id);
    let meta = storage.meta(job_id);
    let output = storage.translated(job_id);
    for dir in [&upload_dir, &extracted, &meta, &output] {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let orig_dir = storage.results(job_id).join("originals");
    std::fs::create_dir_all(&orig_dir).map_err(|e| e.to_string())?;
    if is_image {
        std::fs::copy(file.path(), upload_dir.join("input.img")).map_err(|e| e.to_string())?;
        let dst = extracted.join(leaf);
        std::fs::copy(file.path(), &dst).map_err(|e| e.to_string())?;
        let _ = std::fs::copy(&dst, orig_dir.join(leaf));
        return Ok(1);
    }
    let archive = upload_dir.join("input.zip");
    std::fs::copy(file.path(), &archive).map_err(|e| e.to_string())?;
    storage
        .extract_archive(&archive, &extracted, &meta)
        .map_err(|e| e.to_string())?;
    let mut images: Vec<(String, u64, i64)> = Vec::new();
    collect_images_into(&extracted, &mut images);
    if images.is_empty() {
        return Err("ZIP archive does not contain supported images".to_string());
    }
    for (name, _, _) in &images {
        let src = extracted.join(name);
        if src.is_file() {
            let _ = std::fs::copy(&src, orig_dir.join(name));
        }
    }
    Ok(images.len() as i64)
}

// ---------------------------------------------------------------- batch status/result

pub async fn get_batch_status(
    registry: Inject<Registry>,
    Params(job_id): Params<String>,
) -> laravel::Result<Response> {
    match registry.get(&job_id) {
        Some(job) if job.kind == "batch" => Ok(ok_json(response_view(&job))),
        _ => Ok(error(StatusCode::NOT_FOUND, "Not Found")),
    }
}

pub async fn get_batch_result(
    registry: Inject<Registry>,
    storage: Inject<Storage>,
    Params(job_id): Params<String>,
) -> laravel::Result<Response> {
    let job = match registry.get(&job_id) {
        Some(job) if job.kind == "batch" => job,
        _ => return Ok(error(StatusCode::NOT_FOUND, "Not Found")),
    };
    if job.status == "FAILED" {
        return Ok(json_response(
            StatusCode::UNPROCESSABLE_ENTITY,
            json!({
                "jobId": job_id,
                "status": job.status,
                "error": job.error_message.unwrap_or_else(|| "Batch translation failed".into()),
            }),
        ));
    }
    if job.status != "COMPLETED" && job.status != "DRAFT" {
        return Ok(json_response(
            StatusCode::CONFLICT,
            json!({
                "jobId": job_id,
                "status": job.status,
                "message": "Batch translation is not complete yet",
            }),
        ));
    }
    // Re-pack at download time so jobs packaged before a packaging-rule change
    // (e.g. originals/ exclusion) never serve a stale archive.
    let archive = match storage.package_batch_with_tags(&job_id, job.tags.as_ref()) {
        Ok(a) => a,
        Err(_) if storage_archive(&job_id).is_file() => storage_archive(&job_id),
        Err(_) => {
            return Ok(json_response(
                StatusCode::BAD_GATEWAY,
                json!({ "error": "Batch result archive is missing" }),
            ));
        }
    };
    Ok(File::download(&archive)
        .name(format!("translated-{job_id}.zip"))
        .into_response())
}

/// CBZ is byte-identical to the ZIP we already package (an archive of the
/// translated pages) — only the file name/extension differs, which is what
/// comic readers key on. No repackaging needed.
pub async fn get_batch_result_cbz(
    registry: Inject<Registry>,
    storage: Inject<Storage>,
    Params(job_id): Params<String>,
) -> laravel::Result<Response> {
    let job = match registry.get(&job_id) {
        Some(job) if job.kind == "batch" => job,
        _ => return Ok(error(StatusCode::NOT_FOUND, "Not Found")),
    };
    if job.status == "FAILED" {
        return Ok(json_response(
            StatusCode::UNPROCESSABLE_ENTITY,
            json!({
                "jobId": job_id,
                "status": job.status,
                "error": job.error_message.unwrap_or_else(|| "Batch translation failed".into()),
            }),
        ));
    }
    if job.status != "COMPLETED" && job.status != "DRAFT" {
        return Ok(json_response(
            StatusCode::CONFLICT,
            json!({
                "jobId": job_id,
                "status": job.status,
                "message": "Batch translation is not complete yet",
            }),
        ));
    }
    // Re-pack at download time so jobs packaged before a packaging-rule change
    // (e.g. originals/ exclusion) never serve a stale archive.
    let archive = match storage.package_batch_with_tags(&job_id, job.tags.as_ref()) {
        Ok(a) => a,
        Err(_) if storage_archive(&job_id).is_file() => storage_archive(&job_id),
        Err(_) => {
            return Ok(json_response(
                StatusCode::BAD_GATEWAY,
                json!({ "error": "Batch result archive is missing" }),
            ));
        }
    };
    Ok(File::download(&archive)
        .name(format!("translated-{job_id}.cbz"))
        .content_type("application/vnd.comicbook+zip")
        .into_response())
}

fn storage_archive(job_id: &str) -> PathBuf {
    PathBuf::from(
        std::env::var("TRANSLATION_STORAGE_ROOT").unwrap_or_else(|_| "files".to_string()),
    )
    .join("results")
    .join(job_id)
    .join("translated.zip")
}

// ---------------------------------------------------------------- pages / originals

pub async fn list_pages(
    registry: Inject<Registry>,
    storage: Inject<Storage>,
    Params(job_id): Params<String>,
) -> laravel::Result<Response> {
    let out_root = storage.results(&job_id);
    let job = registry.get(&job_id);
    if job.is_none() && !out_root.is_dir() {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let pages: Vec<Value> = collect_images(&out_root)
        .into_iter()
        .map(|(name, size, modified_at)| {
            json!({ "name": name, "size": size, "modifiedAt": modified_at })
        })
        .collect();
    Ok(ok_json(json!({
        "jobId": job_id,
        "status": job.map(|j| j.status).unwrap_or_else(|| "COMPLETED".into()),
        "pages": pages,
    })))
}

pub async fn get_page_file(
    storage: Inject<Storage>,
    Params((job_id, raw_name)): Params<(String, String)>,
) -> laravel::Result<Response> {
    let name = percent_decode(&raw_name);
    let root = storage.results(&job_id);
    let Some(file) = safe_join(&root, Path::new(&name)) else {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid page name"));
    };
    // re-renders overwrite the same path — never serve a stale cached copy
    Ok(serve_file(&file, Some("no-store")))
}

pub async fn list_originals(
    registry: Inject<Registry>,
    storage: Inject<Storage>,
    Params(job_id): Params<String>,
) -> laravel::Result<Response> {
    if registry.get(&job_id).is_none() {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let mut originals: Vec<Value> = collect_images(&storage.extracted(&job_id))
        .into_iter()
        .map(|(name, size, modified_at)| {
            json!({ "name": name, "size": size, "modifiedAt": modified_at })
        })
        .collect();
    if originals.is_empty() {
        // single-image jobs have no uploads/.../extracted dir; the engine
        // saved untouched scans under results/<job>/originals (flat layout,
        // or translated/originals for other shapes) — use those instead.
        let out = storage.results(&job_id);
        for dir in [out.join("originals"), out.join("translated").join("originals")] {
            for (name, size, modified_at) in collect_images(&dir) {
                originals.push(json!({ "name": name, "size": size, "modifiedAt": modified_at }));
            }
        }
    }
    Ok(ok_json(json!({ "jobId": job_id, "originals": originals })))
}

pub async fn get_original_file(
    storage: Inject<Storage>,
    Params((job_id, raw_name)): Params<(String, String)>,
) -> laravel::Result<Response> {
    let name = percent_decode(&raw_name);
    let out = storage.results(&job_id);
    for root in [
        storage.extracted(&job_id),
        out.join("originals"),
        out.join("translated").join("originals"),
    ] {
        if let Some(file) = safe_join(&root, Path::new(&name)) {
            if file.is_file() {
                return Ok(serve_file(&file, None));
            }
        }
    }
    Ok(serve_file(&storage.extracted(&job_id).join(&name), None))
}

pub async fn page_blocks(
    storage: Inject<Storage>,
    Params((job_id, page)): Params<(String, String)>,
) -> laravel::Result<Response> {
    if !is_safe_name(&page) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid page name"));
    }
    let out_root = storage.results(&job_id);
    let mut file = out_root.join("translated").join("blocks").join(format!("{page}.json"));
    if !file.is_file() {
        file = out_root.join("blocks").join(format!("{page}.json"));
    }
    if !file.is_file() {
        return Ok(ok_json(json!([])));
    }
    let mut resp = File::new(&file).into_response();
    // The engine rewrites this file under the SAME URL after every stage run;
    // a cached copy makes the editor show the PREVIOUS language forever
    // (WebKitGTK applies heuristic freshness when no cache-control is sent,
    // and its disk cache survives app restarts — the user's "translate to
    // English ran but the page stayed Indonesian" bug). Always revalidate.
    resp.headers_mut().insert(
        axum::http::header::CACHE_CONTROL,
        axum::http::HeaderValue::from_static("no-store"),
    );
    // Version token for the editor's stale-write guard (see blocks_version).
    if let Ok(md) = std::fs::metadata(&file) {
        if let Ok(ms) = md.modified()?.duration_since(std::time::UNIX_EPOCH) {
            resp.headers_mut().insert(
                axum::http::HeaderName::from_static("x-blocks-version"),
                axum::http::HeaderValue::from(ms.as_millis() as u64),
            );
        }
    }
    Ok(resp)
}

pub async fn page_background(
    storage: Inject<Storage>,
    Params((job_id, page)): Params<(String, String)>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&page) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid job id or page"));
    }
    let out_root = storage.results(&job_id);
    let candidates = [
        out_root.join("translated").join("backgrounds").join(format!("{page}.png")),
        out_root.join("backgrounds").join(format!("{page}.png")),
        out_root.join("translated").join(format!("{page}.png")),
    ];
    for file in candidates {
        if file.is_file() {
            return Ok(serve_file(&file, Some("no-store")));
        }
    }
    Ok(error(StatusCode::NOT_FOUND, "Not Found"))
}

/// P5: routing overlay data for a page (written by the engine at
/// results/<job>/routes/<page>.json after every auto/stage inpaint).
pub async fn page_route_report(
    storage: Inject<Storage>,
    Params((job_id, page)): Params<(String, String)>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&page) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid job id or page"));
    }
    let res = storage.results(&job_id);
    // the engine (folder-job path) writes routes next to its page artifacts,
    // i.e. inside translated/; the stage-page path uses the results root.
    let candidates = [
        res.join("translated").join("routes").join(format!("{page}.json")),
        res.join("routes").join(format!("{page}.json")),
    ];
    for file in candidates {
        if file.is_file() {
            return Ok(serve_file(&file, Some("no-store")));
        }
    }
    Ok(error(StatusCode::NOT_FOUND, "Not Found"))
}

// ---------------------------------------------------------------- render / retry / editor save

fn parse_render_body(
    bytes: &Bytes,
) -> Result<(Option<Value>, Option<Value>, Option<u64>), (StatusCode, String)> {
    if bytes.is_empty() {
        return Ok((None, None, None));
    }
    let body: Value = match serde_json::from_slice(bytes) {
        Ok(v) => v,
        Err(_) => {
            return Err((
                StatusCode::BAD_REQUEST,
                "body must be a blocks array or a {blocks, options} object".to_string(),
            ));
        }
    };
    if body.is_array() {
        Ok((Some(body), None, None))
    } else if body.is_object() {
        let blocks = body.get("blocks").filter(|v| !v.is_null()).cloned();
        let options = body.get("options").filter(|v| !v.is_null()).cloned();
        let base_version = body.get("base_version").and_then(Value::as_u64);
        Ok((blocks, options, base_version))
    } else {
        Err((
            StatusCode::BAD_REQUEST,
            "body must be a blocks array or a {blocks, options} object".to_string(),
        ))
    }
}

/// The blocks file for a page — editor writes land under translated/blocks,
/// engine pipelines write under blocks/; GET prefers the editor copy.
fn blocks_file(out_root: &Path, page: &str) -> PathBuf {
    let f = out_root
        .join("translated")
        .join("blocks")
        .join(format!("{page}.json"));
    if f.is_file() {
        f
    } else {
        out_root.join("blocks").join(format!("{page}.json"))
    }
}

/// Stale-write guard token: blocks-file mtime in ms since epoch (0 = absent).
/// The editor echoes it back on every write; if the engine rewrote the blocks
/// in the meantime (a translate/retry completing while the editor sat open),
/// the editor's save would silently resurrect pre-translation text — so the
/// write is rejected with 409 and the editor reloads instead.
fn blocks_version(out_root: &Path, page: &str) -> u64 {
    blocks_file(out_root, page)
        .metadata()
        .and_then(|m| m.modified())
        .map(|t| {
            t.duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64
        })
        .unwrap_or(0)
}

pub async fn render_page(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    registry: Inject<Registry>,
    Params((job_id, page)): Params<(String, String)>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&page) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid job id or page"));
    }
    let (blocks, options, base_version) = match parse_render_body(&body) {
        Ok(v) => v,
        Err((status, msg)) => return Ok(error(status, msg)),
    };
    let out_root = storage.results(&job_id);
    if !out_root.is_dir() {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    if let Some(v) = base_version {
        if blocks_version(&out_root, &page) != v {
            return Ok(error(StatusCode::CONFLICT, "blocks_changed"));
        }
    }

    let rx = suiren.begin_render(&job_id, &page);
    let mut cmd = json!({ "type": "render_manga_page", "job_id": job_id, "page": page });
    if let Some(blocks) = blocks {
        cmd["blocks"] = blocks;
    }
    if let Some(options) = options {
        cmd["options"] = options;
    }
    if let Err(e) = suiren.send(cmd) {
        suiren.abandon_render(&job_id, &page);
        warn!("render dispatch failed: {e}");
        return Ok(error(
            StatusCode::BAD_REQUEST,
            format!("Failed to dispatch render: {e}"),
        ));
    }

    match timeout(Duration::from_secs(180), rx).await {
        Ok(Ok(result)) => {
            if let Some(err) = result.get("error").and_then(|v| v.as_str()) {
                return Ok(error(StatusCode::INTERNAL_SERVER_ERROR, err));
            }
            if let Some(job) = registry.get(&job_id) {
                if let Err(e) = storage.package_batch(&job_id) {
                    warn!("re-packaging after render failed for {job_id}: {e}");
                }
                let _ = job;
            }
            Ok(ok_json(json!({
                "jobId": job_id,
                "page": page,
                "outputPath": result.get("output_path"),
                "width": result.get("width").and_then(|v| v.as_i64()).unwrap_or(0),
                "height": result.get("height").and_then(|v| v.as_i64()).unwrap_or(0),
                "renderedRects": result.get("rendered_rects"),
            })))
        }
        Ok(Err(_)) => Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "interrupted")),
        Err(_) => {
            suiren.abandon_render(&job_id, &page);
            Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "Engine render timed out"))
        }
    }
}

/// Bubble-outline backfill for pages saved before the engine emitted
/// `bubble_polygon`: asks the engine to compute contours from the inpainted
/// background WITHOUT re-rendering the page (lettering edits stay intact).
pub async fn extract_bubbles(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    Params((job_id, page)): Params<(String, String)>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&page) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid job id or page"));
    }
    let out_root = storage.results(&job_id);
    if !out_root.is_dir() {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let rx = suiren.begin_render(&job_id, &page);
    let cmd = json!({ "type": "extract_bubbles", "job_id": job_id, "page": page });
    if let Err(e) = suiren.send(cmd) {
        suiren.abandon_render(&job_id, &page);
        return Ok(error(
            StatusCode::BAD_REQUEST,
            format!("Failed to dispatch bubbles extraction: {e}"),
        ));
    }
    match timeout(Duration::from_secs(60), rx).await {
        Ok(Ok(result)) => {
            if let Some(err) = result.get("error").and_then(|v| v.as_str()) {
                return Ok(error(StatusCode::INTERNAL_SERVER_ERROR, err));
            }
            Ok(ok_json(json!({
                "jobId": job_id,
                "page": page,
                "count": result.get("count").and_then(|v| v.as_i64()).unwrap_or(0),
            })))
        }
        Ok(Err(_)) => Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "interrupted")),
        Err(_) => {
            suiren.abandon_render(&job_id, &page);
            Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "Bubbles extraction timed out"))
        }
    }
}

/// Region re-OCR: body {x,y,w,h} in page pixels, drawn on the ORIGINAL scan.
/// The engine crops, detects, OCRs and translates just that region and the
/// lines (source + translation) come back inline for the editor popup.
pub async fn ocr_region(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    registry: Inject<Registry>,
    Params((job_id, page)): Params<(String, String)>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&page) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid job id or page"));
    }
    let job = match registry.get(&job_id) {
        Some(job) => job,
        None => return Ok(error(StatusCode::NOT_FOUND, "Not Found")),
    };
    if !storage.results(&job_id).is_dir() {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let rect: [f64; 4] = match serde_json::from_slice::<Value>(&body)
        .ok()
        .and_then(|v| {
            let g = |k: &str| v.get(k).and_then(|x| x.as_f64());
            Some([g("x")?, g("y")?, g("w")?, g("h")?])
        }) {
        Some(r) if r[2] > 0.0 && r[3] > 0.0 => r,
        _ => return Ok(error(StatusCode::BAD_REQUEST, "body needs {x,y,w,h}")),
    };
    let rx = suiren.begin_render(&job_id, &page);
    let mut cmd = json!({
        "type": "ocr_region",
        "job_id": job_id,
        "page": page,
        "rect": rect,
        "source_lang": job.source_lang,
        "target_lang": job.target_lang,
        "translator": job.translator,
        "proofread": false,
    });
    if let Some(c) = &job.custom_openai {
        cmd["custom_openai"] = c.clone();
    }
    if let Err(e) = suiren.send(cmd) {
        suiren.abandon_render(&job_id, &page);
        return Ok(error(
            StatusCode::BAD_REQUEST,
            format!("Failed to dispatch region OCR: {e}"),
        ));
    }
    match timeout(Duration::from_secs(120), rx).await {
        Ok(Ok(result)) => {
            if let Some(err) = result.get("error").and_then(|v| v.as_str()) {
                return Ok(error(StatusCode::INTERNAL_SERVER_ERROR, err));
            }
            Ok(ok_json(json!({
                "jobId": job_id,
                "page": page,
                "lines": result.get("lines").cloned().unwrap_or(json!([])),
            })))
        }
        Ok(Err(_)) => Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "interrupted")),
        Err(_) => {
            suiren.abandon_render(&job_id, &page);
            Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "Region OCR timed out"))
        }
    }
}

/// Brush re-inpaint / generative fill: body {mask: "data:image/png;base64,...",
/// model?: "auto"|"lama"|"lama_large"|"lama_mpe"|"qwen_edit"|"qwen_edit_uncensored"|
/// "flux2_klein", prompt?: str} painted over the inpainted background; the
/// engine repaints just those pixels, then the client re-renders the page.
pub async fn inpaint_page(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    Params((job_id, page)): Params<(String, String)>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&page) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid job id or page"));
    }
    let (mask, model, prompt) = match serde_json::from_slice::<Value>(&body) {
        Ok(v) => (
            v.get("mask")
                .and_then(|m| m.as_str())
                .map(str::to_string)
                .unwrap_or_default(),
            v.get("model")
                .and_then(|m| m.as_str())
                .filter(|m| !m.is_empty())
                .unwrap_or("lama")
                .to_string(),
            v.get("prompt")
                .and_then(|m| m.as_str())
                .map(str::to_string)
                .filter(|p| !p.trim().is_empty()),
        ),
        Err(_) => (String::new(), "lama".to_string(), None),
    };
    if mask.is_empty() {
        return Ok(error(StatusCode::BAD_REQUEST, "body must be {mask: <png base64>}"));
    }
    let out_root = storage.results(&job_id);
    if !out_root.is_dir() {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let rx = suiren.begin_render(&job_id, &page);
    let mut cmd = json!({
        "type": "inpaint_region", "job_id": job_id, "page": page, "mask": mask,
        "model": model,
    });
    if let Some(p) = prompt {
        cmd["prompt"] = json!(p);
    }
    if let Err(e) = suiren.send(cmd) {
        suiren.abandon_render(&job_id, &page);
        warn!("inpaint dispatch failed: {e}");
        return Ok(error(
            StatusCode::BAD_REQUEST,
            format!("Failed to dispatch inpaint: {e}"),
        ));
    }
    // Diffusion fills reload a multi-GB model per call and may still be
    // downloading it on first use; LaMa is sub-second. "auto" resolves to a
    // LaMa-family model engine-side, so it keeps the LaMa budget.
    let budget = if model == "auto"
        || model == "lama"
        || model == "lama_large"
        || model == "lama_mpe"
    {
        Duration::from_secs(300)
    } else {
        Duration::from_secs(1800)
    };
    match timeout(budget, rx).await {
        Ok(Ok(result)) => {
            if let Some(err) = result.get("error").and_then(|v| v.as_str()) {
                return Ok(error(StatusCode::INTERNAL_SERVER_ERROR, err));
            }
            Ok(ok_json(json!({"jobId": job_id, "page": page, "inpainted": true})))
        }
        Ok(Err(_)) => Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "interrupted")),
        Err(_) => {
            suiren.abandon_render(&job_id, &page);
            Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "Engine inpaint timed out"))
        }
    }
}

/// Editor "Colorize page": paints the current lettering-free background in
/// place with the Manga Light colorizer. Body is optional:
/// {size?: int, keep_ink?: bool}. Pages that already carry color come back
/// as status "already_color" without touching the file.
pub async fn colorize_page(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    Params((job_id, page)): Params<(String, String)>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&page) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid job id or page"));
    }
    let form: Value = serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));
    let out_root = storage.results(&job_id);
    if !out_root.is_dir() {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let rx = suiren.begin_render(&job_id, &page);
    let mut cmd = json!({ "type": "colorize_page", "job_id": job_id, "page": page });
    if let Some(s) = form.get("size").and_then(|x| x.as_u64()) {
        cmd["size"] = json!(s);
    }
    if let Some(k) = form.get("keep_ink").and_then(|x| x.as_bool()) {
        cmd["keep_ink"] = json!(k);
    }
    if let Err(e) = suiren.send(cmd) {
        suiren.abandon_render(&job_id, &page);
        warn!("colorize dispatch failed: {e}");
        return Ok(error(
            StatusCode::BAD_REQUEST,
            format!("Failed to dispatch colorize: {e}"),
        ));
    }
    // Manga Light is a single one-pass ONNX run (~1 s/page warm); the long
    // budget only covers lazy weight fetch (~300 MB) on first use.
    match timeout(Duration::from_secs(600), rx).await {
        Ok(Ok(result)) => {
            if let Some(err) = result.get("error").and_then(|v| v.as_str()) {
                return Ok(error(StatusCode::INTERNAL_SERVER_ERROR, err));
            }
            Ok(ok_json(json!({
                "jobId": job_id,
                "page": page,
                "status": result.get("status").cloned().unwrap_or(json!("colored")),
            })))
        }
        Ok(Err(_)) => Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "interrupted")),
        Err(_) => {
            suiren.abandon_render(&job_id, &page);
            Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "Engine colorize timed out"))
        }
    }
}

/// Run a subset of pipeline stages on an already-processed page, in place:
/// detect / ocr / translate / inpaint (editor stage panel). The engine
/// reads the page's own artifacts (blocks JSON, background PNG) so this
/// handler only validates, attaches the job's stored options, and waits.
pub async fn stage_page(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    registry: Inject<Registry>,
    Params((job_id, page)): Params<(String, String)>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&page) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid job id or page"));
    }
    let job = match registry.get(&job_id) {
        Some(job) if job.kind == "batch" || job.kind == "single" => job,
        _ => return Ok(error(StatusCode::NOT_FOUND, "Not Found")),
    };
    if !matches!(job.status.as_str(), "COMPLETED" | "FAILED" | "DRAFT") {
        return Ok(error(
            StatusCode::CONFLICT,
            "Cannot run stages while the job is running",
        ));
    }
    let form: Value = serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));
    let mut stages: Vec<String> = form
        .get("stages")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|s| s.as_str().map(|x| x.trim().to_lowercase()))
                .filter(|s| matches!(s.as_str(), "detect" | "ocr" | "translate" | "inpaint" | "render"))
                .collect()
        })
        .unwrap_or_default();
    stages.sort();
    stages.dedup();
    if stages.is_empty() {
        return Ok(error(
            StatusCode::BAD_REQUEST,
            "body must be {stages: [detect|ocr|translate|inpaint, ...]}",
        ));
    }
    if !storage.results(&job_id).is_dir() {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let rx = suiren.begin_render(&job_id, &page);
    let mut cmd = json!({
        "type": "stage_page",
        "job_id": job_id,
        "page": page,
        "source_lang": job.source_lang,
        "target_lang": job.target_lang,
        "translator": job.translator,
    });
    if let Some(m) = form.get("inpaintModel").and_then(Value::as_str) {
        if !m.is_empty() {
            cmd["inpaint_model"] = json!(m);
        }
    }
    if let Some(p) = form.get("prompt").and_then(Value::as_str) {
        if !p.trim().is_empty() {
            cmd["prompt"] = json!(p);
        }
    }
    apply_job_options(&mut cmd, &job);
    // Per-request proofread override from the Tahap panel: the job snapshot
    // above carries the submit-time value, the panel may turn the (expensive)
    // LLM proofread pass off for a batch run without re-creating the job.
    if let Some(v) = form.get("proofread").and_then(Value::as_bool) {
        cmd["proofread"] = json!(v);
    }
    // After apply_job_options: that helper carries the JOB's folder-stage
    // subset ("stages" = translate/finish opt-outs); the per-page stage
    // command reuses the field name with its own [detect|ocr|...] list.
    cmd["stages"] = json!(stages);
    // Per-stage translator pick from the editor Tahap panel: overrides the
    // job's submit-time snapshot (empty/"auto" keeps it). The web sends the
    // composer codes; byok rides on the custom_openai backend + the job's
    // saved BYOK config that apply_job_options already attached.
    if let Some(tr) = form.get("translator").and_then(Value::as_str) {
        let tr = tr.trim().to_lowercase();
        let tr = if tr == "byok" { "custom_openai".to_string() } else { tr };
        if !tr.is_empty()
            && matches!(tr.as_str(), "offline" | "google" | "custom_openai" | "local_llama")
        {
            cmd["translator"] = json!(tr);
        }
    }
    // SFX policy for this run: auto = romanize untranslated SFX (Koharu
    // behavior, engine default), keep = never rewrite kana, off = passive.
    if let Some(m) = form.get("sfxMode").and_then(Value::as_str) {
        let m = m.trim().to_lowercase();
        if matches!(m.as_str(), "auto" | "keep" | "off") {
            cmd["sfx_mode"] = json!(m);
        }
    }
    // Per-run target language from the Tahap panel: empty keeps the job's
    // submit-time language. Two-letter ISO codes only (the engine's
    // LanguageWrapper rejects longer names).
    if let Some(l) = form.get("targetLang").and_then(Value::as_str) {
        let l = l.trim().to_lowercase();
        if l.len() == 2 {
            cmd["target_lang"] = json!(l);
        }
    }
    if let Err(e) = suiren.send(cmd) {
        suiren.abandon_render(&job_id, &page);
        warn!("stage dispatch failed: {e}");
        return Ok(error(
            StatusCode::BAD_REQUEST,
            format!("Failed to dispatch stage run: {e}"),
        ));
    }
    // A diffusion inpaint stage reloads a multi-GB model on first use;
    // cheap stages share the same generous budget (the engine reports back).
    let budget = if stages.iter().any(|s| s == "inpaint") {
        Duration::from_secs(1800)
    } else {
        Duration::from_secs(900)
    };
    match timeout(budget, rx).await {
        Ok(Ok(result)) => {
            if let Some(err) = result.get("error").and_then(|v| v.as_str()) {
                warn!("stage run failed: {job_id} {page}: {err}");
                return Ok(error(StatusCode::INTERNAL_SERVER_ERROR, err));
            }
            Ok(ok_json(json!({
                "jobId": job_id,
                "page": page,
                "stages": stages,
                "ok": true,
            })))
        }
        Ok(Err(_)) => Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "interrupted")),
        Err(_) => {
            suiren.abandon_render(&job_id, &page);
            Ok(error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Engine stage run timed out",
            ))
        }
    }
}

/// Koharu-style Stop: flags the engine to cut the in-flight stage run.
/// The current page is truncated/kept as-is; queued pages then error with
/// "aborted by user" and the web loop stops. Re-runnable afterwards —
/// the flag is one-shot.
pub async fn abort_stage(
    suiren: Inject<Suiren>,
    Params(job_id): Params<String>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid job id"));
    }
    if let Err(e) = suiren.send(json!({ "type": "abort", "job_id": job_id })) {
        return Ok(error(
            StatusCode::BAD_REQUEST,
            format!("Failed to dispatch abort: {e}"),
        ));
    }
    Ok(ok_json(json!({ "ok": true, "jobId": job_id })))
}

/// Re-apply live Settings onto a retry: options are snapshotted at submit
/// time, but fixes made in Settings afterwards (removing a bad inject
/// prompt, switching inpainter/decensor) should take effect on retry —
/// otherwise the stale snapshot keeps failing the same way and the user
/// cannot see why. Empty strings CLEAR the corresponding command field.
fn apply_retry_overrides(cmd: &mut Value, form: &Value) {
    for (fk, ck, blank_clears) in [
        ("injectPrompt", "inject_prompt", true),
        ("inpaintPrompt", "inpaint_prompt", true),
        ("decensorPrompt", "decensor_prompt", true),
        ("decensorWhitePrompt", "decensor_white_prompt", true),
        ("inpainter", "inpainter", false),
        ("decensorBackend", "decensor_backend", false),
        ("translator", "translator", false),
    ] {
        if let Some(v) = form.get(fk).and_then(Value::as_str) {
            if v.is_empty() {
                if blank_clears {
                    if let Some(obj) = cmd.as_object_mut() {
                        obj.remove(ck);
                    }
                }
            } else {
                cmd[ck] = json!(v);
            }
        }
    }
    for (fk, ck) in [
        ("proofread", "proofread"),
        ("decensor", "decensor"),
        ("colorize", "colorize"),
        ("decensorUncensored", "decensor_uncensored"),
        ("decensorSeg", "decensor_seg"),
        ("decensorMosaic", "decensor_mosaic"),
        ("onomatopoeia", "onomatopoeia"),
        ("onomatopoeiaStyle", "sfx_style"),
    ] {
        if let Some(v) = form.get(fk).and_then(Value::as_bool) {
            cmd[ck] = json!(v);
        }
    }
    for (fk, ck) in [
        ("decensorSegThreshold", "decensor_seg_threshold"),
        ("decensorBarGroup", "decensor_bar_group"),
        ("onomatopoeiaThreshold", "onomatopoeia_threshold"),
    ] {
        if let Some(v) = form
            .get(fk)
            .and_then(Value::as_str)
            .and_then(|s| s.parse::<f64>().ok())
        {
            cmd[ck] = json!(v);
        }
    }
    // 'auto' is a web-side concept: keep the concrete snapshot value.
    for (fk, ck) in [("ocr", "ocr"), ("detector", "detector")] {
        if let Some(v) = form.get(fk).and_then(Value::as_str) {
            if !v.is_empty() && v != "auto" {
                cmd[ck] = json!(v);
            }
        }
    }
}

pub async fn retry_page(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    registry: Inject<Registry>,
    Params((job_id, page)): Params<(String, String)>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&page) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid job id or page"));
    }
    let job = match registry.get(&job_id) {
        Some(job) if job.kind == "batch" || job.kind == "single" => job,
        Some(_) => return Ok(error(StatusCode::NOT_FOUND, "Not Found")),
        None => return Ok(error(StatusCode::NOT_FOUND, "Not Found")),
    };
    if job.status != "COMPLETED" && job.status != "FAILED" {
        return Ok(error(
            StatusCode::CONFLICT,
            "Cannot retry while the job is running",
        ));
    }

    let is_single = job.kind == "single";
    // batch keeps its source in uploads/<job>/extracted/; single keeps one
    // input.<ext> in uploads/<job>/ (fallback: results/<job>/originals/)
    let in_root = if is_single {
        storage.uploads(&job_id)
    } else {
        storage.extracted(&job_id)
    };
    let mut found: Option<PathBuf> = None;
    let mut candidates = vec![in_root];
    if is_single {
        candidates.push(storage.results(&job_id).join("originals"));
    }
    for start in candidates {
        if found.is_some() || !start.is_dir() {
            continue;
        }
        let mut stack = vec![start.clone()];
        while let Some(dir) = stack.pop() {
            if found.is_some() {
                break;
            }
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_dir() {
                        stack.push(path);
                        continue;
                    }
                    let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
                    if stem(&name) == page && Storage::is_supported_image(&path) {
                        found = Some(path);
                        break;
                    }
                }
            }
        }
    }
    let Some(original) = found else {
        return Ok(error(
            StatusCode::NOT_FOUND,
            format!("Original image for page {page} is no longer available"),
        ));
    };
    let Some(engine_path) = storage.engine_rel(&original) else {
        return Ok(error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Storage path is not mapped to the engine files root",
        ));
    };

    let rx = suiren.begin_retry(&job_id);
    let mut cmd = json!({
        "type": "translate_manga_image",
        "job_id": job_id,
        "file_path": engine_path,
        "source_lang": job.source_lang,
        "target_lang": job.target_lang,
        "translator": job.translator,
        "save_step_outputs": false,
        "persist_result": false,
        "output_folder": if is_single {
            format!("files/results/{job_id}")
        } else {
            format!("files/results/{job_id}/translated")
        },
        "retry_page": page,
    });
    apply_job_options(&mut cmd, &job);
    if let Ok(form) = serde_json::from_slice::<Value>(&body) {
        apply_retry_overrides(&mut cmd, &form);
    }
    if let Err(e) = suiren.send(cmd) {
        suiren.abandon_retry(&job_id);
        warn!("retry dispatch failed: {e}");
        return Ok(error(
            StatusCode::BAD_REQUEST,
            format!("Failed to dispatch retry: {e}"),
        ));
    }

    match timeout(Duration::from_secs(600), rx).await {
        Ok(Ok(result)) => {
            if let Some(err) = result.get("error").and_then(|v| v.as_str()) {
                suiren.abandon_retry(&job_id);
                warn!("engine page retry failed: {job_id} {page}: {err}");
                return Ok(error(StatusCode::INTERNAL_SERVER_ERROR, err));
            }
            if registry.get(&job_id).is_some() && !is_single {
                if let Err(e) = storage.package_batch(&job_id) {
                    warn!("re-packaging after retry failed for {job_id}: {e}");
                }
            }
            Ok(ok_json(json!({
                "jobId": job_id,
                "page": page,
                "ok": true,
                "outputPath": result.get("output_path"),
            })))
        }
        Ok(Err(_)) => {
            suiren.abandon_retry(&job_id);
            Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "interrupted"))
        }
        Err(_) => {
            suiren.abandon_retry(&job_id);
            Ok(error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Engine page retry timed out",
            ))
        }
    }
}

// ---------------------------------------------------------------- job-level actions
// delete / retry / continue for whole jobs (the per-page retry endpoint
// above stays the editor's tool; these operate on the job as a unit).

/// Sanitize the form's "stages" field. ABSENT = full pipeline (None). A
/// present list — including the literal "none" (empty multipart values are
/// dropped by actix) — means the user opted OUT of stages ("edit only"
/// prep jobs); the full set normalizes back to None.
fn stages_choice(v: Option<String>) -> Option<Vec<String>> {
    let raw = v?;
    if raw.trim().eq_ignore_ascii_case("none") {
        return Some(Vec::new());
    }
    let mut list: Vec<String> = raw
        .split(',')
        .map(|s| s.trim().to_lowercase())
        .filter(|s| s == "translate" || s == "finish")
        .collect();
    list.sort();
    list.dedup();
    if list == vec!["finish".to_string(), "translate".to_string()] {
        None
    } else {
        Some(list)
    }
}

/// Mirrors the option fields the submit handlers put on engine commands so
/// retry/continue reuse exactly the persisted pipeline config.
fn apply_job_options(cmd: &mut Value, job: &JobView) {
    if let Some(s) = &job.stages {
        cmd["stages"] = json!(s);
    }
    if let Some(f) = &job.font_family {
        cmd["options"] = json!({ "font_family": f });
    }
    if let Some(c) = &job.custom_openai {
        cmd["custom_openai"] = c.clone();
    }
    cmd["proofread"] = json!(job.proofread);
    if let Some(o) = &job.ocr {
        cmd["ocr"] = json!(o);
    }
    if let Some(d) = &job.detector {
        cmd["detector"] = json!(d);
    }
    if let Some(rb) = job.review_below {
        cmd["review_below"] = json!(rb);
    }
    if let Some(o) = job.onomatopoeia {
        cmd["onomatopoeia"] = json!(o);
    }
    if let Some(t) = job.onomatopoeia_threshold {
        cmd["onomatopoeia_threshold"] = json!(t);
    }
    if let Some(s) = job.sfx_style {
        cmd["sfx_style"] = json!(s);
    }
    if let Some(p) = &job.inject_prompt {
        cmd["inject_prompt"] = json!(p);
    }
    if let Some(i) = &job.inpainter {
        cmd["inpainter"] = json!(i);
    }
    if let Some(p) = &job.inpaint_prompt {
        cmd["inpaint_prompt"] = json!(p);
    }
    if let Some(d) = job.decensor {
        cmd["decensor"] = json!(d);
    }
    if let Some(c) = job.colorize {
        cmd["colorize"] = json!(c);
    }
    if let Some(b) = &job.decensor_backend {
        cmd["decensor_backend"] = json!(b);
    }
    if let Some(u) = job.decensor_uncensored {
        cmd["decensor_uncensored"] = json!(u);
    }
    if let Some(p) = &job.decensor_prompt {
        cmd["decensor_prompt"] = json!(p);
    }
    if let Some(s) = job.decensor_seg {
        cmd["decensor_seg"] = json!(s);
    }
    if let Some(t) = job.decensor_seg_threshold {
        cmd["decensor_seg_threshold"] = json!(t);
    }
    if let Some(m) = job.decensor_seg_mosaic {
        cmd["decensor_mosaic"] = json!(m);
    }
    if let Some(p) = &job.decensor_white_prompt {
        cmd["decensor_white_prompt"] = json!(p);
    }
    if let Some(g) = job.decensor_bar_group {
        cmd["decensor_bar_group"] = json!(g);
    }
}

fn collect_supported_images(root: &Path, out: &mut Vec<PathBuf>) {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().to_lowercase())
                    .unwrap_or_default();
                if name != "backgrounds" && name != "blocks" {
                    stack.push(path);
                }
            } else if Storage::is_supported_image(&path) {
                out.push(path);
            }
        }
    }
}

fn terminal_job_or_error(
    registry: &Registry,
    job_id: &str,
    want_kind: &str,
) -> Result<JobView, Response> {
    let job = match registry.get(job_id) {
        Some(job) if job.kind == want_kind => job,
        _ => return Err(error(StatusCode::NOT_FOUND, "Not Found")),
    };
    // "Idle" = no engine run in flight. DRAFT projects are idle by design
    // (import landed but nothing was dispatched), so delete / run (retry)
    // / continue must all work on them — that is the whole point of the
    // project flow.
    if !(job.is_terminal() || job.status == "DRAFT") {
        return Err(error(
            StatusCode::CONFLICT,
            "Cannot modify a project while a run is in progress",
        ));
    }
    Ok(job)
}

pub async fn delete_batch(
    storage: Inject<Storage>,
    registry: Inject<Registry>,
    Params(job_id): Params<String>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid job id"));
    }
    if let Err(resp) = terminal_job_or_error(&registry, &job_id, "batch") {
        return Ok(resp);
    }
    let _ = std::fs::remove_dir_all(storage.uploads(&job_id));
    let _ = std::fs::remove_dir_all(storage.results(&job_id));
    registry.remove(&job_id);
    Ok(ok_json(json!({ "ok": true, "jobId": job_id })))
}

pub async fn delete_single(
    storage: Inject<Storage>,
    registry: Inject<Registry>,
    Params(job_id): Params<String>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid job id"));
    }
    if let Err(resp) = terminal_job_or_error(&registry, &job_id, "single") {
        return Ok(resp);
    }
    let _ = std::fs::remove_dir_all(storage.uploads(&job_id));
    let _ = std::fs::remove_dir_all(storage.results(&job_id));
    registry.remove(&job_id);
    Ok(ok_json(json!({ "ok": true, "jobId": job_id })))
}

pub async fn retry_batch(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    registry: Inject<Registry>,
    Params(job_id): Params<String>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid job id"));
    }
    let job = match terminal_job_or_error(&registry, &job_id, "batch") {
        Ok(job) => job,
        Err(resp) => return Ok(resp),
    };
    let extracted = storage.extracted(&job_id);
    let translated = storage.translated(&job_id);
    let total = storage.count_images(&extracted) as i64;
    if total == 0 {
        return Ok(error(
            StatusCode::CONFLICT,
            "Original images are no longer available for this job",
        ));
    }
    let (folder_path, output_folder) =
        match (storage.engine_rel(&extracted), storage.engine_rel(&translated)) {
            (Some(f), Some(o)) => (f, o),
            _ => {
                return Ok(error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Storage path is not mapped to the engine files root",
                ))
            }
        };
    // Discard previous outputs; originals under uploads/ are kept.
    let _ = std::fs::remove_dir_all(&translated);
    let _ = std::fs::create_dir_all(&translated);
    let _ = std::fs::remove_file(storage.archive(&job_id));
    registry.update(&job_id, |j| {
        j.status = "QUEUED".into();
        j.total_images = total;
        j.completed_images = 0;
        j.failed_images = 0;
        j.current_image_index = 0;
        j.current_image_path = None;
        j.current_stage = None;
        j.current_step = 0;
        j.current_total_steps = 0;
        j.progress_detail = None;
        j.error_message = None;
        j.output_path = None;
    });
    let mut cmd = json!({
        "type": "translate_manga_folder",
        "job_id": job_id,
        "folder_path": folder_path,
        "source_lang": job.source_lang,
        "target_lang": job.target_lang,
        "translator": job.translator,
        "output_folder": output_folder,
    });
    apply_job_options(&mut cmd, &job);
    if let Ok(form) = serde_json::from_slice::<Value>(&body) {
        apply_retry_overrides(&mut cmd, &form);
    }
    match suiren.send(cmd) {
        Ok(()) => {
            registry.update(&job_id, |j| j.status = "SUBMITTED".into());
        }
        Err(e) => {
            registry.fail(&job_id, &e);
        }
    }
    let job = registry.get(&job_id).unwrap_or(job);
    Ok(with_location(
        StatusCode::ACCEPTED,
        response_view(&job),
        &job.status_url,
    ))
}

pub async fn retry_single(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    registry: Inject<Registry>,
    Params(job_id): Params<String>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid job id"));
    }
    let job = match terminal_job_or_error(&registry, &job_id, "single") {
        Ok(job) => job,
        Err(resp) => return Ok(resp),
    };
    let mut source: Option<PathBuf> = None;
    for dir in [
        storage.uploads(&job_id),
        storage.results(&job_id).join("originals"),
    ] {
        if source.is_some() || !dir.is_dir() {
            continue;
        }
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file() && Storage::is_supported_image(&path) {
                    source = Some(path);
                    break;
                }
            }
        }
        if source.is_some() {
            break;
        }
    }
    let Some(src) = source else {
        return Ok(error(
            StatusCode::CONFLICT,
            "Original image is no longer available for this job",
        ));
    };
    let Some(file_path) = storage.engine_rel(&src) else {
        return Ok(error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Storage path is not mapped to the engine files root",
        ));
    };
    let _ = std::fs::remove_file(storage.results(&job_id).join("translated.png"));
    registry.update(&job_id, |j| {
        j.status = "QUEUED".into();
        j.total_images = 1;
        j.completed_images = 0;
        j.failed_images = 0;
        j.current_stage = None;
        j.current_step = 0;
        j.current_total_steps = 0;
        j.progress_detail = None;
        j.error_message = None;
        j.output_path = None;
    });
    let mut cmd = json!({
        "type": "translate_manga_image",
        "job_id": job_id,
        "file_path": file_path,
        "source_lang": job.source_lang,
        "target_lang": job.target_lang,
        "translator": job.translator,
        "save_step_outputs": false,
        "persist_result": false,
    });
    apply_job_options(&mut cmd, &job);
    if let Ok(form) = serde_json::from_slice::<Value>(&body) {
        apply_retry_overrides(&mut cmd, &form);
    }
    match suiren.send(cmd) {
        Ok(()) => {
            registry.update(&job_id, |j| j.status = "SUBMITTED".into());
        }
        Err(e) => {
            registry.fail(&job_id, &e);
        }
    }
    let job = registry.get(&job_id).unwrap_or(job);
    Ok(with_location(
        StatusCode::ACCEPTED,
        response_view(&job),
        &job.status_url,
    ))
}

pub async fn continue_batch(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    registry: Inject<Registry>,
    Params(job_id): Params<String>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid job id"));
    }
    let job = match registry.get(&job_id) {
        Some(job) if job.kind == "batch" => job,
        _ => return Ok(error(StatusCode::NOT_FOUND, "Not Found")),
    };
    let resumable = job.status == "FAILED" || (job.status == "COMPLETED" && job.failed_images > 0);
    if !resumable {
        return Ok(error(
            StatusCode::CONFLICT,
            if job.is_terminal() {
                "Job has nothing left to continue"
            } else {
                "Job is already running"
            },
        ));
    }
    let extracted = storage.extracted(&job_id);
    let translated = storage.translated(&job_id);
    let mut src_paths = Vec::new();
    collect_supported_images(&extracted, &mut src_paths);
    let mut done_paths = Vec::new();
    collect_supported_images(&translated, &mut done_paths);
    let done_stems: std::collections::HashSet<String> = done_paths
        .iter()
        .map(|p| stem(&p.file_name().unwrap_or_default().to_string_lossy()))
        .collect();
    let total = src_paths.len() as i64;
    if total == 0 {
        return Ok(error(
            StatusCode::CONFLICT,
            "Original images are no longer available for this job",
        ));
    }
    let mut missing: Vec<(String, String)> = Vec::new();
    let mut present = 0usize;
    for p in &src_paths {
        let page = stem(&p.file_name().unwrap_or_default().to_string_lossy());
        if done_stems.contains(&page) {
            present += 1;
            continue;
        }
        match storage.engine_rel(p) {
            Some(rel) => missing.push((page, rel)),
            None => {
                return Ok(error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Storage path is not mapped to the engine files root",
                ))
            }
        }
    }
    if missing.is_empty() {
        match storage.package_batch(&job_id) {
            Ok(archive) => {
                registry.update(&job_id, |j| {
                    j.status = "COMPLETED".into();
                    j.total_images = total;
                    j.completed_images = total;
                    j.failed_images = 0;
                    j.error_message = None;
                    j.output_path = Some(archive.to_string_lossy().into_owned());
                });
            }
            Err(e) => {
                registry.fail(&job_id, &format!("Result packaging failed: {e}"));
            }
        }
        let job = registry.get(&job_id).unwrap_or(job);
        return Ok(ok_json(response_view(&job)));
    }
    // Claim the job so a second click cannot race this resume.
    registry.update(&job_id, |j| {
        j.status = "TRANSLATING".into();
        j.total_images = total;
        j.completed_images = present as i64;
        j.failed_images = 0;
        j.error_message = None;
        j.output_path = None;
        j.current_stage = Some("continuing".into());
    });
    let cfg = job;
    let n_resume = missing.len();
    let resp_job_id = job_id.clone();
    let suiren: std::sync::Arc<Suiren> = suiren.into();
    let storage: std::sync::Arc<Storage> = storage.into();
    let registry: std::sync::Arc<Registry> = registry.into();
    tokio::spawn(async move {
        let mut done = present as i64;
        let mut failed = 0i64;
        for (page, file_path) in missing {
            registry.update(&job_id, |j| {
                j.current_image_path = Some(file_path.clone());
                j.current_stage = Some("continuing".into());
                j.progress_detail = Some(format!("page {page}"));
            });
            let rx = suiren.begin_retry(&job_id);
            let mut cmd = json!({
                "type": "translate_manga_image",
                "job_id": job_id.clone(),
                "file_path": file_path,
                "source_lang": cfg.source_lang,
                "target_lang": cfg.target_lang,
                "translator": cfg.translator,
                "save_step_outputs": false,
                "persist_result": false,
                "output_folder": format!("files/results/{job_id}/translated"),
                "retry_page": page,
            });
            apply_job_options(&mut cmd, &cfg);
            if suiren.send(cmd).is_err() {
                suiren.abandon_retry(&job_id);
                failed += 1;
                registry.update(&job_id, |j| {
                    j.completed_images = done;
                    j.failed_images = failed;
                });
                continue;
            }
            match timeout(Duration::from_secs(900), rx).await {
                Ok(Ok(result)) if result.get("error").is_none() => {
                    done += 1;
                }
                Ok(Ok(result)) => {
                    warn!(
                        "continue: page {page} failed: {}",
                        result.get("error").and_then(|v| v.as_str()).unwrap_or("engine retry failed")
                    );
                    suiren.abandon_retry(&job_id);
                    failed += 1;
                }
                Ok(Err(_)) => {
                    suiren.abandon_retry(&job_id);
                    failed += 1;
                }
                Err(_) => {
                    warn!("continue: page {page} timed out");
                    suiren.abandon_retry(&job_id);
                    failed += 1;
                }
            }
            registry.update(&job_id, |j| {
                j.completed_images = done;
                j.failed_images = failed;
            });
        }
        let archive = storage.package_batch(&job_id);
        registry.update(&job_id, |j| {
            j.completed_images = done;
            j.failed_images = failed;
            match archive {
                Ok(a) => {
                    j.status = "COMPLETED".into();
                    j.current_stage = None;
                    j.progress_detail = None;
                    j.output_path = Some(a.to_string_lossy().into_owned());
                    if failed > 0 {
                        j.error_message = Some(format!("{failed} page(s) failed during continue"));
                    }
                }
                Err(e) => {
                    j.status = "FAILED".into();
                    j.error_message = Some(format!("Result packaging failed: {e}"));
                }
            }
        });
    });
    Ok(json_response(
        StatusCode::ACCEPTED,
        json!({ "jobId": resp_job_id, "resumedPages": n_resume }),
    ))
}

pub async fn save_translated(
    storage: Inject<Storage>,
    registry: Inject<Registry>,
    Params((job_id, page)): Params<(String, String)>,
    image: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&page) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid job id or page"));
    }
    if image.is_empty() || image.len() > 25 * 1024 * 1024 {
        return Ok(error(StatusCode::BAD_REQUEST, "image body missing or too large"));
    }
    let out_root = storage.results(&job_id);
    if !out_root.is_dir() {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let file = out_root.join("translated").join(format!("{page}.png"));
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&file, &image)?;
    if registry.get(&job_id).is_some() {
        if let Err(e) = storage.package_batch(&job_id) {
            warn!("re-packaging after browser render failed for {job_id}: {e}");
        }
    }
    Ok(ok_json(json!({
        "jobId": job_id,
        "page": page,
        "bytes": image.len(),
    })))
}

/// Restore a page's background bitmap (editor undo for brush/generative
/// fill). Written to the editor-priority copy under translated/backgrounds,
/// which page_background's GET chain reads FIRST, so a later GET (and the
/// next editor reload) sees the restored pixels. translated/<page>.png is
/// deliberately left alone: the editor re-renders and re-saves the composite
/// as usual. Body = raw PNG bytes (same shape as save_translated).
pub async fn put_page_background(
    storage: Inject<Storage>,
    Params((job_id, page)): Params<(String, String)>,
    image: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&page) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid job id or page"));
    }
    if image.is_empty() || image.len() > 25 * 1024 * 1024 {
        return Ok(error(StatusCode::BAD_REQUEST, "image body missing or too large"));
    }
    let out_root = storage.results(&job_id);
    if !out_root.is_dir() {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let file = out_root
        .join("translated")
        .join("backgrounds")
        .join(format!("{page}.png"));
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&file, &image)?;
    Ok(ok_json(json!({
        "jobId": job_id,
        "page": page,
        "bytes": image.len(),
    })))
}

/// Manual pixel-edit layer (editor brush/eraser, Photoshop-style). A
/// user-owned layer stored OUT of the engine's artifacts tree: the engine
/// never reads or writes it, stage runs leave it alone, and the editor
/// composites it between the background and the text layers. Original scans
/// under originals/ stay untouched until the user explicitly saves.
pub async fn page_manual(
    storage: Inject<Storage>,
    Params((job_id, page)): Params<(String, String)>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&page) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid job id or page"));
    }
    let file = storage
        .results(&job_id)
        .join("manual")
        .join(format!("{page}.png"));
    if file.is_file() {
        return Ok(serve_file(&file, Some("no-store")));
    }
    Ok(error(StatusCode::NOT_FOUND, "Not Found"))
}

pub async fn put_page_manual(
    storage: Inject<Storage>,
    Params((job_id, page)): Params<(String, String)>,
    image: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&page) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid job id or page"));
    }
    if image.is_empty() || image.len() > 25 * 1024 * 1024 {
        return Ok(error(StatusCode::BAD_REQUEST, "image body missing or too large"));
    }
    let out_root = storage.results(&job_id);
    if !out_root.is_dir() {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let file = out_root.join("manual").join(format!("{page}.png"));
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&file, &image)?;
    Ok(ok_json(json!({
        "jobId": job_id,
        "page": page,
        "bytes": image.len(),
    })))
}

/// Persist editor blocks for a page (WYSIWYG save path: bitmap upload alone
/// would lose text edits when the editor reopens). Body = blocks JSON array,
/// or {blocks, base_version} where base_version is the x-blocks-version the
/// editor last loaded (409 blocks_changed on a stale write).
pub async fn put_page_blocks(
    storage: Inject<Storage>,
    Params((job_id, page)): Params<(String, String)>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&page) {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid job id or page"));
    }
    let value: Value = match serde_json::from_slice::<Value>(&body) {
        Ok(v) if v.is_array() || v.is_object() => v,
        Ok(_) => {
            return Ok(error(
                StatusCode::BAD_REQUEST,
                "body must be a blocks array or a {blocks, base_version} object",
            ))
        }
        Err(_) => {
            return Ok(error(StatusCode::BAD_REQUEST, "body must be valid JSON"))
        }
    };
    let base_version = value.get("base_version").and_then(Value::as_u64);
    let blocks = if value.is_array() {
        value.clone()
    } else {
        match value.get("blocks") {
            Some(b) if b.is_array() => b.clone(),
            _ => {
                return Ok(error(
                    StatusCode::BAD_REQUEST,
                    "object body must carry a blocks array",
                ))
            }
        }
    };
    let out_root = storage.results(&job_id);
    if !out_root.is_dir() {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    if let Some(v) = base_version {
        if blocks_version(&out_root, &page) != v {
            return Ok(error(StatusCode::CONFLICT, "blocks_changed"));
        }
    }
    let file = out_root.join("translated").join("blocks").join(format!("{page}.json"));
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&file, serde_json::to_vec(&blocks)?)?;
    Ok(ok_json(json!({
        "jobId": job_id,
        "page": page,
        "blocks": blocks.as_array().map_or(0, |a| a.len()),
        "version": blocks_version(&out_root, &page),
    })))
}

// ------------------------------------------------- registry-wide views

pub async fn list_jobs(registry: Inject<Registry>) -> laravel::Result<Response> {
    let mut jobs: Vec<Value> = registry.all().iter().map(response_view).collect();
    jobs.sort_by(|a, b| {
        b.get("createdAt")
            .and_then(Value::as_str)
            .unwrap_or("")
            .cmp(a.get("createdAt").and_then(Value::as_str).unwrap_or(""))
    });
    Ok(ok_json(json!({ "jobs": jobs })))
}

pub async fn health(
    registry: Inject<Registry>,
    suiren: Inject<Suiren>,
) -> laravel::Result<Response> {
    Ok(ok_json(json!({
        "api": true,
        "engine": suiren.connected(),
        "translator": suiren.translator_ready(),
        "jobs": registry.all().len(),
    })))
}

// ------------------------------------------------------------ content tags
//
// OPTIONAL feature, outside the translation pipeline: only runs when the
// user explicitly hits these endpoints (Suiren translates non-adult manga
// too — nothing tag-related ever fires on its own).

/// Library lane config. Per-request values from the Settings dialog win
/// over the process env (MANGA_LIBRARY_URL / MANGA_TAG_API_KEY remain the
/// headless/run-all.sh fallback).
#[derive(Clone, Default)]
struct TagCfg {
    url: String,
    key: String,
}

fn parse_tag_cfg(body: &[u8]) -> TagCfg {
    let mut cfg = TagCfg {
        url: std::env::var("MANGA_LIBRARY_URL").unwrap_or_default().trim().to_string(),
        key: std::env::var("MANGA_TAG_API_KEY").unwrap_or_default().trim().to_string(),
    };
    if let Ok(v) = serde_json::from_slice::<Value>(body) {
        if let Some(u) = v.get("libraryUrl").and_then(Value::as_str).map(str::trim) {
            if !u.is_empty() {
                cfg.url = u.to_string();
            }
        }
        if let Some(k) = v.get("libraryKey").and_then(Value::as_str).map(str::trim) {
            if !k.is_empty() {
                cfg.key = k.to_string();
            }
        }
    }
    cfg
}

/// Stored content tags for a job (null until auto-tag is run).
pub async fn get_tags(
    registry: Inject<Registry>,
    Params(job_id): Params<String>,
) -> laravel::Result<Response> {
    let Some(job) = registry.get(&job_id) else {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    };
    Ok(ok_json(json!({ "jobId": job_id, "tags": job.tags })))
}

/// Optional external tag lookup: the user pastes the source gallery/post URL.
/// Recognized shapes: nhentai gallery (unofficial API), MangaDex manga,
/// danbooru/e621 post. Anything else is GET as-is and tags are sniffed
/// generically (.tags[] or .tag_string*), so any JSON-emitting service works.
pub async fn external_tags(
    registry: Inject<Registry>,
    storage: Inject<Storage>,
    Params(job_id): Params<String>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || registry.get(&job_id).is_none() {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let url = serde_json::from_slice::<Value>(&body)
        .ok()
        .and_then(|v| {
            v.get("url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|u| u.starts_with("http://") || u.starts_with("https://"))
                .map(str::to_owned)
        });
    let Some(url) = url else {
        return Ok(error(
            StatusCode::BAD_REQUEST,
            "body must be {\"url\": \"https://…\"}",
        ));
    };
    let (host, api_tags) = match fetch_external_tags(&url).await {
        Ok(v) => v,
        Err(e) => {
            warn!("external tag lookup failed for {url}: {e}");
            return Ok(error(StatusCode::BAD_GATEWAY, format!("Tag lookup failed: {e}")));
        }
    };
    // Merge, don't replace: generated tags that are similar adopt the
    // source site's spelling; site tags the model missed are appended.
    let cfg = parse_tag_cfg(&body);
    let existing = registry.get(&job_id).and_then(|j| j.tags.clone());
    let mut doc = merge_api_tags(existing, &api_tags, &host);
    reconcile_vocab(&mut doc, &[], &cfg.url).await;
    registry.update(&job_id, |j| j.tags = Some(doc.clone()));
    sync_tags_to_library(&job_id, &storage, &doc, &cfg);
    Ok(ok_json(json!({ "jobId": job_id, "tags": doc })))
}

/// Map a user-pasted source URL to its JSON API endpoint (or keep it as-is).
fn external_api_url(url: &str) -> String {
    let host: String = url
        .split_once("://")
        .map(|(_, rest)| rest.chars().take_while(|c| *c != '/' && *c != '?').collect())
        .unwrap_or_default();
    if let Some(pos) = url.find("/gallery/") {
        let id: String = url[pos + 9..]
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        if !id.is_empty() {
            // nhentai-style downloader URL on any (mirror) host -> same-host API
            return format!("https://{host}/api/gallery/{id}");
        }
    }
    if let Some(pos) = url.find("/manga/") {
        let id: String = url[pos + 7..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '-')
            .collect();
        if !id.is_empty() {
            return if host.ends_with("mangadex.org") {
                format!("https://api.mangadex.org/manga/{id}?includes%5B%5D=tags")
            } else {
                url.to_string()
            };
        }
    }
    for site in ["danbooru.donmai.us", "e621.net", "e621.red"] {
        if host.ends_with(site) {
            if let Some(pos) = url.find("/posts/") {
                let id: String = url[pos + 7..]
                    .chars()
                    .take_while(char::is_ascii_digit)
                    .collect();
                if !id.is_empty() {
                    return format!("https://{host}/posts/{id}.json");
                }
            }
        }
    }
    url.to_string()
}

async fn fetch_external_tags(url: &str) -> Result<(String, Vec<String>), String> {
    let api = external_api_url(url);
    let host: String = api
        .split_once("://")
        .map(|(_, rest)| rest.chars().take_while(|c| *c != '/').collect())
        .unwrap_or_else(|| "external".into());
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(20))
        .user_agent("SuirenTranslate/0.4 (local desktop app)")
        .build()
        .map_err(|e| e.to_string())?;
    let res = client
        .get(&api)
        .send()
        .await
        .map_err(|e| format!("{api}: {e}"))?;
    if !res.status().is_success() {
        return Err(format!("{api} answered {}", res.status()));
    }
    let raw = res.text().await.map_err(|e| format!("{api}: bad JSON ({e})"))?;
    let v: Value = serde_json::from_str(&raw).map_err(|e| format!("{api}: bad JSON ({e})"))?;
    let tags = sniff_tags(&v);
    if tags.is_empty() {
        return Err(format!("{api}: no tags found in response"));
    }
    Ok((host, tags))
}

/// Pull tag names out of whichever common shape the JSON uses.
fn sniff_tags(v: &Value) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push = |raw: &str| {
        let t = raw.trim().to_lowercase();
        if !t.is_empty() && t.len() <= 64 && !out.contains(&t) {
            out.push(t);
        }
    };
    // danbooru/e621: space-separated strings
    for path in [
        "/post/tag_string_general",
        "/tag_string_general",
        "/post/tag_string",
        "/tag_string",
    ] {
        if let Some(s) = v.pointer(path).and_then(Value::as_str) {
            s.split_whitespace().for_each(&mut push);
        }
    }
    // nhentai / generic / .tags[] arrays; MangaDex /data/attributes/tags
    let arrays = [
        v.get("tags").and_then(Value::as_array),
        v.pointer("/data/attributes/tags").and_then(Value::as_array),
        v.pointer("/result").and_then(Value::as_array),
    ];
    for arr in arrays.into_iter().flatten() {
        for el in arr {
            match el {
                Value::String(s) => push(s),
                Value::Object(_) => {
                    // typed sources tag more than content (nhentai artist/
                    // language/category, MangaDex content/format) — keep only "tag"
                    if let Some(ty) = el.get("type").and_then(Value::as_str) {
                        if ty != "tag" {
                            continue;
                        }
                    }
                    let name = el
                        .get("name")
                        .or_else(|| el.get("attributes").and_then(|a| a.get("name")))
                        .or_else(|| el.get("tag"));
                    match name {
                        // nhentai/danbooru: name is a plain string
                        Some(Value::String(s)) => push(s),
                        // MangaDex: attributes.name = {en:...} or [..]
                        Some(Value::Object(m)) => {
                            if let Some(s) = m.get("en").and_then(Value::as_str) {
                                push(s);
                            }
                        }
                        Some(Value::Array(a)) => {
                            if let Some(Value::String(s)) = a.first() {
                                push(s);
                            }
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }
    out.truncate(100);
    out
}

// ---- Tag vocabulary reconciliation ---------------------------------------
//
// Model (WD) tags and source-site vocabularies (nhentai, MangaDex, booru,
// the manga-library taxonomy) name the same thing differently often enough
// that humans redo the mapping by hand. Rule: when a reference-vocabulary
// entry is *close enough* to a generated tag, rename the generated tag to
// the reference spelling; a library match additionally fills libraryTag.
// Matching stays conservative on purpose: normalized exact match, or
// Levenshtein similarity >= 0.87 (so "big breasts" vs "huge breasts" at
// ~0.73 is NOT merged — they are genuinely different tags).

fn norm_tag(t: &str) -> String {
    let base = t
        .to_lowercase()
        .replace('_', " ")
        .split_whitespace()
        .map(|w| {
            if w.len() > 3 && w.ends_with('s') && !w.ends_with("ss") {
                &w[..w.len() - 1]
            } else {
                w
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    // Known cross-vocabulary synonyms that string similarity can never
    // link. Keys/values are in the singularized form above. Deliberately
    // tiny: "huge breasts" stays distinct from "big breasts" (the library
    // treats them as different tags).
    const ALIASES: &[(&str, &str)] = &[
        ("large breast", "big breast"),
        ("fellatio", "blowjob"),
        ("deepthroat", "blowjob"),
        ("face sit", "facesitting"),
    ];
    ALIASES
        .iter()
        .find(|(from, _)| *from == base.as_str())
        .map_or(base, |(_, to)| (*to).to_owned())
}

fn lev(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = i;
        for j in 1..=b.len() {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

fn lev_ratio(a: &str, b: &str) -> f64 {
    let m = a.chars().count().max(b.chars().count());
    if m == 0 {
        return 1.0;
    }
    1.0 - lev(a, b) as f64 / m as f64
}

fn best_match(tag_norm: &str, vocab: &[String]) -> Option<String> {
    let mut best: Option<(f64, String)> = None;
    for v in vocab {
        let vn = norm_tag(v);
        if vn == tag_norm {
            return Some(v.clone());
        }
        let r = lev_ratio(&vn, tag_norm);
        if r >= 0.87 && best.as_ref().map_or(true, |(b, _)| r > *b) {
            best = Some((r, v.clone()));
        }
    }
    best.map(|(_, v)| v)
}

/// Library tag vocabulary (GET {MANGA_LIBRARY_URL}/api/v1/tags, anonymous),
/// cached hourly so auto-tag does not hit the network per job. Rows are
/// (name, library kind). Empty when the lane is unconfigured or unreachable.
async fn library_vocab(base: &str) -> Vec<(String, Option<String>)> {
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<
        Mutex<std::collections::HashMap<String, (std::time::Instant, Vec<(String, Option<String>)>)>>,
    > = OnceLock::new();
    let lock = CACHE.get_or_init(Default::default);
    let base = base.trim().trim_end_matches('/').to_string();
    if base.is_empty() {
        return Vec::new();
    }
    if let Some((at, v)) = lock.lock().unwrap().get(&base) {
        if at.elapsed() < std::time::Duration::from_secs(3600) {
            return v.clone();
        }
    }
    let api = format!("{base}/api/v1/tags?limit=1000");
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .user_agent("SuirenTranslate/0.4 (local desktop app)")
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            warn!("library tag vocab client: {e}");
            return Vec::new();
        }
    };
    let raw = match client.get(&api).send().await {
        Ok(res) => {
            if !res.status().is_success() {
                warn!("library tag vocab: {api} answered {}", res.status());
                return Vec::new();
            }
            match res.text().await {
                Ok(t) => t,
                Err(e) => {
                    warn!("library tag vocab: {api}: {e}");
                    return Vec::new();
                }
            }
        }
        Err(e) => {
            warn!("library tag vocab fetch failed: {e}");
            return Vec::new();
        }
    };
    let got: Vec<(String, Option<String>)> = serde_json::from_str::<Value>(&raw)
        .ok()
        .and_then(|v| {
            v.as_array().map(|arr| {
                arr.iter()
                    .filter_map(|o| {
                        o.get("name")
                            .and_then(Value::as_str)
                            .map(|n| (n.to_owned(), o.get("kind").and_then(Value::as_str).map(str::to_owned)))
                    })
                    .collect()
            })
        })
        .unwrap_or_default();
    lock.lock().unwrap().insert(base.clone(), (std::time::Instant::now(), got.clone()));
    got
}

/// Rename entries in a tags doc toward reference vocabularies. `api_vocab`
/// (source-site tags) renames first; the library vocabulary then sets
/// libraryTag (and normalizes spelling if nothing else matched).
async fn reconcile_vocab(doc: &mut Value, api_vocab: &[String], lib_url: &str) {
    let lib = library_vocab(lib_url).await;
    let lib: Vec<String> = lib.into_iter().map(|(n, _)| n).collect();
    let entries = match doc.get_mut("tags").and_then(Value::as_array_mut) {
        Some(e) => e,
        None => return,
    };
    for entry in entries.iter_mut() {
        let Some(tag) = entry.get("tag").and_then(Value::as_str).map(str::to_owned) else {
            continue;
        };
        let mut cur = tag.clone();
        if !api_vocab.is_empty() {
            if let Some(c) = best_match(&norm_tag(&cur), api_vocab) {
                entry["tag"] = json!(c);
                cur = c;
            }
        }
        if !lib.is_empty() {
            if let Some(c) = best_match(&norm_tag(&cur), &lib) {
                if entry.get("libraryTag").and_then(Value::as_str).map(str::to_owned) != Some(c.clone()) {
                    entry["libraryTag"] = json!(c);
                }
                if c != cur {
                    entry["tag"] = json!(c);
                }
            }
        }
    }
}

/// Fold source-site tags into an existing generated-tag doc instead of
/// replacing it: similar generated tags adopt the site's spelling, site
/// tags the model missed are appended without scores.
fn merge_api_tags(existing: Option<Value>, api_tags: &[String], host: &str) -> Value {
    let mut doc = match existing {
        Some(mut d) if d.get("tags").and_then(Value::as_array).is_some() => {
            d["source"] = json!("model+external");
            d
        }
        _ => json!({ "source": "external_api", "model": host }),
    };
    let entries = doc["tags"].as_array_mut().unwrap();
    for t in api_tags {
        let tn = norm_tag(t);
        let mut matched = false;
        for entry in entries.iter_mut() {
            let Some(tag) = entry.get("tag").and_then(Value::as_str).map(str::to_owned) else {
                continue;
            };
            let r = if norm_tag(&tag) == tn {
                1.0
            } else {
                lev_ratio(&norm_tag(&tag), &tn)
            };
            if r >= 0.87 {
                entry["tag"] = json!(t);
                entry["external"] = json!(true);
                matched = true;
                break;
            }
        }
        if !matched {
            entries.push(json!({ "tag": t, "external": true }));
        }
    }
    doc["model"] = json!(format!("{}+{}", doc.get("model").and_then(Value::as_str).unwrap_or("tags"), host));
    doc["generatedAt"] = json!(now_iso());
    doc
}

/// Run the content tagger for a job. Prefers tags the archive carries
/// itself (extract_archive parked ComicInfo.xml / meta.json under meta/);
/// otherwise spawns the WD tagger sidecar over sampled pages.
pub async fn autotag(
    registry: Inject<Registry>,
    storage: Inject<Storage>,
    Params(job_id): Params<String>,
    body: Bytes,
) -> laravel::Result<Response> {
    let Some(_job) = registry.get(&job_id) else {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    };
    let extracted = storage.extracted(&job_id);
    let target: PathBuf = if extracted.is_dir() {
        extracted
    } else {
        // single-image jobs: the input file itself
        let ups = storage.uploads(&job_id);
        IMAGE_EXTS
            .iter()
            .find_map(|e| {
                let p = ups.join(format!("input.{e}"));
                p.is_file().then_some(p)
            })
            .unwrap_or(extracted)
    };
    if !target.exists() {
        return Ok(error(StatusCode::NOT_FOUND, "No taggable upload found for this job"));
    }

    let mut doc = match tags_from_archive_meta(&storage.meta(&job_id)) {
        Some(parsed) => parsed,
        None => match run_taggerd(&storage, &registry, &job_id, &target).await {
            Ok(doc) => doc,
            Err(e) => {
                warn!("auto-tag failed for job {job_id}: {e}");
                return Ok(error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("Auto-tag failed: {e}"),
                ));
            }
        },
    };
    // Normalize spelling toward the library taxonomy when reachable.
    let cfg = parse_tag_cfg(&body);
    reconcile_vocab(&mut doc, &[], &cfg.url).await;
    registry.update(&job_id, |j| j.tags = Some(doc.clone()));
    sync_tags_to_library(&job_id, &storage, &doc, &cfg);
    Ok(ok_json(json!({ "jobId": job_id, "tags": doc })))
}

/// Opt-in library sync (phase 3): push predictions to the manga-library
/// human-review queue (POST /api/v1/tags/predicted/ingest, X-Api-Key).
/// Enabled by MANGA_LIBRARY_URL + MANGA_TAG_API_KEY; entries are matched by
/// sha256 of the original uploaded archive (uploads/<job>/input.zip).
/// Best-effort: hashing + POST run detached, failures only log. The library
/// never auto-applies a prediction, so even a blind push stays safe.
fn sync_tags_to_library(job_id: &str, storage: &Storage, doc: &Value, cfg: &TagCfg) {
    let base = {
        let t = cfg.url.trim();
        if t.is_empty() {
            return;
        }
        t.trim_end_matches('/')
    };
    let key = cfg.key.trim();
    if key.is_empty() {
        return;
    }
    let key = key.to_string();
    let archive = storage.uploads(job_id).join("input.zip");
    if !archive.is_file() {
        return; // single-image jobs have no archive hash to match on
    }
    let tags: Vec<Value> = doc
        .get("tags")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|t| {
                    let tag = t.get("tag").and_then(Value::as_str)?;
                    Some(json!({
                        "tag": tag,
                        "score": t.get("score").and_then(Value::as_f64),
                        "kind": t.get("kind").and_then(Value::as_str),
                    }))
                })
                .collect()
        })
        .unwrap_or_default();
    if tags.is_empty() {
        return;
    }
    let source = doc
        .get("source")
        .and_then(Value::as_str)
        .unwrap_or("wd_tagger")
        .to_string();
    let job = job_id.to_string();
    let url = format!("{base}/api/v1/tags/predicted/ingest");
    tokio::spawn(async move {
        let sha = match hash_file(&archive).await {
            Ok(s) => s,
            Err(e) => {
                warn!("tag sync for job {job}: archive hash failed: {e}");
                return;
            }
        };
        let body = json!({ "fileSha256": sha, "source": source, "tags": tags });
        let client = match reqwest::Client::builder()
            .timeout(Duration::from_secs(20))
            .build()
        {
            Ok(c) => c,
            Err(e) => {
                warn!("tag sync for job {job}: http client: {e}");
                return;
            }
        };
        match client
            .post(&url)
            .header("X-Api-Key", key)
            .header(header::CONTENT_TYPE, "application/json")
            .body(serde_json::to_vec(&body).unwrap_or_default())
            .send()
            .await
        {
            Ok(res) if res.status().is_success() => {
                info!("tag sync for job {job}: accepted by library");
            }
            Ok(res) => {
                let status = res.status();
                let detail = res.text().await.unwrap_or_default();
                warn!("tag sync for job {job}: library answered {status}: {detail}");
            }
            Err(e) => warn!("tag sync for job {job}: {e}"),
        }
    });
}

async fn hash_file(path: &std::path::Path) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    use tokio::io::AsyncReadExt;
    let mut file = tokio::fs::File::open(path).await.map_err(|e| e.to_string())?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf).await.map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Tags the archive shipped with: nhentai-style meta.json
/// (tags[{name,type}], content = type "tag") or ComicInfo.xml <Tags>.
fn tags_from_archive_meta(meta_dir: &Path) -> Option<Value> {
    if let Some(path) = find_meta_file(meta_dir, "meta.json") {
        let raw = std::fs::read_to_string(path).ok()?;
        let v: Value = serde_json::from_str(&raw).ok()?;
        let tags: Vec<Value> = v
            .get("tags")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter(|t| t.get("type").and_then(Value::as_str) == Some("tag"))
                    .filter_map(|t| t.get("name").and_then(Value::as_str))
                    .map(|name| json!({ "tag": name }))
                    .collect()
            })
            .unwrap_or_default();
        if !tags.is_empty() {
            return Some(json!({
                "source": "archive_meta",
                "generatedAt": now_iso(),
                "tags": tags,
            }));
        }
    }
    if let Some(path) = find_meta_file(meta_dir, "ComicInfo.xml") {
        let xml = std::fs::read_to_string(path).ok()?;
        let start = xml.find("<Tags>")? + "<Tags>".len();
        let end = start + xml[start..].find("</Tags>")?;
        let tags: Vec<Value> = xml[start..end]
            .split(',')
            .map(|t| t.trim())
            .filter(|t| !t.is_empty())
            .map(|t| json!({ "tag": t }))
            .collect();
        if !tags.is_empty() {
            return Some(json!({
                "source": "archive_meta",
                "generatedAt": now_iso(),
                "tags": tags,
            }));
        }
    }
    None
}

fn find_meta_file(dir: &Path, name: &str) -> Option<PathBuf> {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p
                .file_name()
                .map(|n| n.to_string_lossy().eq_ignore_ascii_case(name))
                .unwrap_or(false)
            {
                return Some(p);
            }
        }
    }
    None
}

/// Spawn the WD tagger sidecar (engine-rust taggerd) and map its
/// entry-level aggregate to the stored camelCase shape.
async fn run_taggerd(storage: &Storage, registry: &Registry, job_id: &str, target: &Path) -> Result<Value, String> {
    let bin = resolve_taggerd(storage).ok_or("taggerd binary not found (set TAGGERD_PATH)")?;
    // base_util root_path() falls back to CWD: run from the engine root so
    // the tagger finds/installs models under <engine>/models/tagger/.
    let engine_root = storage.root.parent().ok_or("storage root has no parent")?;
    let mut cmd = tokio::process::Command::new(&bin);
    cmd.current_dir(engine_root)
        .arg(target)
        .args(["--sample", "16", "--top", "40"]);
    if std::env::var_os("ORT_DYLIB_PATH").is_none() {
        let dylib = engine_root.join("ort-dylib").join("libonnxruntime.so");
        if dylib.exists() {
            cmd.env("ORT_DYLIB_PATH", dylib);
        }
    }
    use std::process::Stdio;
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn taggerd: {e}"))?;
    let mut so = child.stdout.take().unwrap();
    let se = child.stderr.take().unwrap();
    let (stdout, status, err_tail) = match timeout(
        Duration::from_secs(1_140),
        async {
            let mut lines = BufReader::new(se).lines();
            let mut err_tail: Vec<String> = Vec::new();
            while let Ok(Some(line)) = lines.next_line().await {
                if let Some(rest) = line.strip_prefix("MODELDL\t") {
                    // <label>\t<done>\t<total> bytes — drive the library's
                    // model_download byte bar so a cold tagger model is visible.
                    let mut it = rest.split('\t');
                    it.next();
                    if let (Some(d), Some(t)) = (it.next(), it.next()) {
                        if let (Ok(d), Ok(t)) = (d.parse::<i64>(), t.parse::<i64>()) {
                            registry.update(job_id, |j| {
                                j.current_stage = Some("model_download".into());
                                j.current_step = d;
                                j.current_total_steps = t;
                            });
                        }
                    }
                } else if !line.trim().is_empty() {
                    if err_tail.len() >= 6 {
                        err_tail.remove(0);
                    }
                    err_tail.push(line);
                }
            }
            let mut buf = Vec::new();
            so.read_to_end(&mut buf).await.map_err(|e| e.to_string())?;
            let st = child.wait().await.map_err(|e| e.to_string())?;
            Ok::<_, String>((buf, st, err_tail))
        },
    )
    .await
    {
        Ok(res) => res.map_err(|e| format!("taggerd io: {e}"))?,
        Err(_) => {
            let _ = child.kill().await;
            registry.update(job_id, |j| {
                if j.current_stage.as_deref() == Some("model_download") {
                    j.current_stage = None;
                    j.current_step = 0;
                    j.current_total_steps = 0;
                }
            });
            return Err("taggerd timed out".to_string());
        }
    };
    registry.update(job_id, |j| {
        if j.current_stage.as_deref() == Some("model_download") {
            j.current_stage = None;
            j.current_step = 0;
            j.current_total_steps = 0;
        }
    });
    if !status.success() {
        let tail = err_tail
            .iter()
            .rev()
            .find(|l| !l.contains("[ORT]"))
            .cloned()
            .unwrap_or_else(|| "no stderr".into());
        return Err(format!("taggerd exited {status}: {tail}"));
    }
    let parsed: Value = serde_json::from_str(&String::from_utf8_lossy(&stdout))
        .map_err(|e| format!("taggerd JSON: {e}"))?;
    let entry = parsed
        .get("entry")
        .and_then(Value::as_array)
        .ok_or("taggerd output lacks entry aggregate")?;
    let tags: Vec<Value> = entry
        .iter()
        .map(|t| {
            // WD vocab uses underscores; users prefer real spaces. Matching
            // is unaffected (norm_tag collapses both forms).
            let name = t
                .get("tag")
                .and_then(Value::as_str)
                .map(|s| s.replace('_', " "));
            json!({
                "tag": name,
                "score": t.get("score"),
                "kind": t.get("kind"),
                "pages": t.get("pages"),
                "libraryTag": t.get("library_tag"),
            })
        })
        .collect();
    Ok(json!({
        "source": "wd_tagger",
        "model": parsed.get("model"),
        "generatedAt": now_iso(),
        "pagesSampled": parsed.get("pages").and_then(Value::as_array).map(|p| p.len()),
        "tags": tags,
    }))
}

fn resolve_taggerd(storage: &Storage) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("TAGGERD_PATH") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    // Packaged desktop layout: sidecar sits next to the service binary.
    if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(PathBuf::from)) {
        let cand = dir.join("taggerd");
        if cand.is_file() {
            return Some(cand);
        }
    }
    // Dev tree: storage root is <engine>/files, taggerd in <engine>/target/*.
    if let Some(engine_root) = storage.root.parent() {
        for profile in ["release", "debug"] {
            let cand = engine_root.join("target").join(profile).join("taggerd");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// Menu "Edit tags": replace the stored tag doc with user-curated entries
/// (rename/remove/add + WD-style kind). Reconciles toward the library
/// vocabulary when the lane is configured and re-pushes the predictions to
/// the library review queue best-effort — manual curation reaches the POC
/// exactly like auto-tag does.
pub async fn edit_tags(
    registry: Inject<Registry>,
    storage: Inject<Storage>,
    Params(job_id): Params<String>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || registry.get(&job_id).is_none() {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let Ok(v) = serde_json::from_slice::<Value>(&body) else {
        return Ok(error(StatusCode::BAD_REQUEST, "Invalid JSON body"));
    };
    let Some(list) = v.get("tags").and_then(Value::as_array) else {
        return Ok(error(StatusCode::BAD_REQUEST, "tags[] required"));
    };
    if list.len() > 300 {
        return Ok(error(StatusCode::BAD_REQUEST, "too many tags (max 300)"));
    }
    let mut seen: Vec<String> = Vec::new();
    let mut tags: Vec<Value> = Vec::new();
    for t in list {
        let Some(name) = t
            .get("tag")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.chars().count() <= 64)
        else {
            continue;
        };
        let key = name.to_lowercase();
        if seen.iter().any(|k| *k == key) {
            continue;
        }
        seen.push(key);
        let mut entry = json!({ "tag": name });
        if let Some(k) = t
            .get("kind")
            .and_then(Value::as_str)
            .filter(|k| matches!(*k, "general" | "character" | "copyright"))
        {
            entry["kind"] = json!(k);
        }
        if let Some(s) = t.get("score").and_then(Value::as_f64) {
            entry["score"] = json!(s);
        }
        if let Some(p) = t.get("pages").and_then(Value::as_u64) {
            entry["pages"] = json!(p);
        }
        tags.push(entry);
    }
    let mut doc = registry
        .get(&job_id)
        .and_then(|j| j.tags.clone())
        .unwrap_or_else(|| json!({ "source": "manual" }));
    doc["tags"] = json!(tags);
    doc["generatedAt"] = json!(now_iso());
    let cfg = parse_tag_cfg(&body);
    reconcile_vocab(&mut doc, &[], &cfg.url).await;
    registry.update(&job_id, |j| j.tags = Some(doc.clone()));
    sync_tags_to_library(&job_id, &storage, &doc, &cfg);
    Ok(ok_json(json!({ "jobId": job_id, "tags": doc })))
}

/// Compare view for the tag editor: reports how each given tag relates to
/// the connected library's vocabulary — exact (already curated; includes
/// the library kind), fuzzy (closest library spelling), or new.
/// {"connected": false} when the lane is not configured.
pub async fn compare_tags(
    Params(job_id): Params<String>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let v = match serde_json::from_slice::<Value>(&body) {
        Ok(v) => v,
        Err(_) => return Ok(error(StatusCode::BAD_REQUEST, "Invalid JSON body")),
    };
    let Some(list) = v.get("tags").and_then(Value::as_array) else {
        return Ok(error(StatusCode::BAD_REQUEST, "tags[] required"));
    };
    let base = v
        .get("libraryUrl")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .trim_end_matches('/')
        .to_string();
    if base.is_empty() {
        return Ok(ok_json(json!({ "connected": false })));
    }
    let vocab = library_vocab(&base).await;
    let names: Vec<String> = vocab.iter().map(|(n, _)| n.clone()).collect();
    let out: Vec<Value> = list
        .iter()
        .filter_map(|t| {
            t.as_str()
                .map(str::to_owned)
                .or_else(|| t.get("tag").and_then(Value::as_str).map(str::to_owned))
        })
        .map(|tag| {
            let tn = norm_tag(&tag);
            if let Some((n, k)) = vocab.iter().find(|(n, _)| norm_tag(n) == tn) {
                return json!({ "tag": tag, "state": "exact", "libraryTag": n, "libraryKind": k });
            }
            match best_match(&tn, &names) {
                Some(m) => {
                    let k = vocab.iter().find(|(n, _)| *n == m).and_then(|(_, k)| k.clone());
                    json!({ "tag": tag, "state": "fuzzy", "libraryTag": m, "libraryKind": k })
                }
                None => json!({ "tag": tag, "state": "new" }),
            }
        })
        .collect();
    Ok(ok_json(json!({
        "connected": true,
        "vocabSize": vocab.len(),
        // full vocabulary so the editor can autocomplete against it
        "vocab": vocab.iter().map(|(n, k)| json!({ "name": n, "kind": k })).collect::<Vec<_>>(),
        "tags": out,
    })))
}
