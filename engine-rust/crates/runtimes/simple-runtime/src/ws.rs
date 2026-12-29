// Suiren WebSocket engine — protocol-compatible replacement for the Python
// custom engine (suiren-engine/engine.py), so translation-service connects
// without changes. Contract (pinned by translation-service's
// SuirenMessageHandler / SuirenInitializationService / SuirenTranslationCoordinator):
//   - translator_status / manga_module_status shapes identical to engine.py
//   - idle == state "ready" AND active_jobs empty (coordinator gate)
//   - terminal events (manga_translation_result / _error /
//     manga_folder_complete) MUST be followed by a fresh idle
//     manga_module_status to release the service slot.

use std::{path::PathBuf, time::SystemTime};

use base64::{engine::general_purpose::STANDARD, Engine as _};
use futures_util::{SinkExt, StreamExt};
use log::{error, info, warn};
use parking_lot::Mutex;
use serde_json::{json, Value};
use tokio::{
    net::TcpListener,
    sync::mpsc::{self, UnboundedSender},
};
use tokio_tungstenite::{accept_async, tungstenite::Message};

use crate::{
    execute::PageState, settings::Settings, settings::Translator, setup::Models,
};

/// Editor artifacts: after a page is processed we persist the editable state
/// (blocks JSON + inpainted background PNG) under results/<jobId>/ so a UI
/// can hand-edit text placement and re-render via render_manga_page.
fn wire_manual_text(mut blocks: Vec<textline_merge::TextBlock>) -> Vec<textline_merge::TextBlock> {
    for b in blocks.iter_mut() {
        // `text` is the editor's single source of truth for what to draw
        b.translations.insert("last_trans".into(), "manual".into());
        b.translations.insert("manual".into(), b.text.clone());
    }
    blocks
}

pub struct EngineState {
    pub loaded_backends: Vec<String>,
    pub active_backend: Option<String>,
    pub source_lang: String,
    pub target_lang: String,
    pub module_state: String, // unloaded|loading|ready|running|error
    pub load_step: Option<String>,
    pub loaded_components: Vec<String>,
    pub active_jobs: Vec<Value>,
    pub error: Option<String>,
    pub loaded_at: Option<String>,
    pub last_used_at: Option<String>,
}

impl Default for EngineState {
    fn default() -> Self {
        Self {
            loaded_backends: vec![],
            active_backend: None,
            source_lang: "auto".into(),
            target_lang: "en".into(),
            module_state: "unloaded".into(),
            load_step: None,
            loaded_components: vec![],
            active_jobs: vec![],
            error: None,
            loaded_at: None,
            last_used_at: None,
        }
    }
}

fn now_utc() -> String {
    // one-shot chrono-free UTC timestamp "YYYY-MM-DDTHH:MM:SSZ"
    let secs = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let (d, s) = (secs / 86400, secs % 86400);
    let (y, m, day) = civil_from_days(d as i64);
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        y,
        m,
        day,
        s / 3600,
        (s % 3600) / 60,
        s % 60
    )
}

// Howard Hinnant's civil_from_days
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

static STATE: Mutex<Option<EngineState>> = Mutex::new(None);
/// Fan-out sink for all engine events. Broadcast to EVERY connected client
/// (was single-slot: a second WS connection stole the stream and its
/// disconnect silently cleared the live service's sink, freezing progress).
static EVENTS: Mutex<Vec<UnboundedSender<String>>> = Mutex::new(Vec::new());
/// The job currently being executed by the single job worker. ModelDb
/// downloads happen deep inside stage code with no job context of their
/// own; the download hook reads this to tag its progress events.
static CURRENT_JOB: Mutex<Option<String>> = Mutex::new(None);
/// One diffusion-weight prefetch at a time (duplicate clicks are no-ops).
static PRELOADING: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

fn state<R>(f: impl FnOnce(&EngineState) -> R) -> R {
    let mut guard = STATE.lock();
    let st = guard.get_or_insert_with(EngineState::default);
    f(st)
}

fn state_mut<R>(f: impl FnOnce(&mut EngineState) -> R) -> R {
    let mut guard = STATE.lock();
    let st = guard.get_or_insert_with(EngineState::default);
    f(st)
}

fn emit(payload: &Value) {
    let text = payload.to_string();
    // retain() also prunes sinks whose socket already died
    EVENTS.lock().retain(|tx| tx.send(text.clone()).is_ok());
}

fn translator_status(action: &str, backend: Option<String>) -> Value {
    state(|st| {
        json!({
            "type": "translator_status",
            "success": true,
            "action": action,
            "backend": backend.clone().unwrap_or_else(|| st.active_backend.clone().unwrap_or_default()),
            "active_backend": st.active_backend,
            "loaded_backends": st.loaded_backends,
            "source_lang": st.source_lang,
            "target_lang": st.target_lang,
        })
    })
}

fn module_status() -> Value {
    state(|st| {
        json!({
            "type": "manga_module_status",
            "state": st.module_state,
            "load_step": st.load_step,
            "loaded_components": st.loaded_components,
            "active_jobs": st.active_jobs,
            "translator_backend": st.active_backend.clone().unwrap_or_default(),
            "translator_ready": st.active_backend.is_some(),
            "error": st.error,
            "loaded_at": st.loaded_at,
            "last_used_at": st.last_used_at,
        })
    })
}

fn emit_status_busy(job_id: &str, kind: &str, path: &str, stage: &str) {
    state_mut(|st| {
        st.module_state = "running".into();
        st.active_jobs = vec![json!({
            "job_id": job_id,
            "type": kind,
            "file_path": path,
            "stage": stage,
            "started_at": st.loaded_at,
        })];
    });
    emit(&module_status());
}

fn emit_status_idle() {
    state_mut(|st| {
        st.module_state = "ready".into();
        st.active_jobs = vec![];
        st.last_used_at = Some(now_utc());
    });
    emit(&module_status());
}

/// Persist the editable state of a processed page: blocks JSON (with the
/// drawn translation surfaced as `text`) + the inpainted background.
/// Best-effort: an artifact failure never fails the page itself.
async fn save_page_artifacts(
    out_dir: &std::path::Path,
    stem: &str,
    exp: &mut export::Export,
    original: &std::path::Path,
) {
    let res: Result<(), String> = async {
        let blocks_dir = out_dir.join("blocks");
        let bg_dir = out_dir.join("backgrounds");
        tokio::fs::create_dir_all(&blocks_dir).await.map_err(|e| e.to_string())?;
        tokio::fs::create_dir_all(&bg_dir).await.map_err(|e| e.to_string())?;
        // keep the untouched scan so the editor can toggle "show original"
        let orig_dir = out_dir.join("originals");
        tokio::fs::create_dir_all(&orig_dir).await.map_err(|e| e.to_string())?;
        if let Ok(bytes) = tokio::fs::read(original).await {
            let _ = tokio::fs::write(orig_dir.join(format!("{stem}.png")), bytes).await;
        }
        // surface the drawn translation as `text` (the renderer reads
        // translations, never text, so this is safe to do in place)
        for b in exp.blocks.iter_mut() {
            // safety net for blocks that predate source_text: capture the
            // pre-translation text before it is overwritten
            if b.source_text.is_none() && !b.text.trim().is_empty() {
                b.source_text = Some(b.text.clone());
            }
            if let Some(last) = b.translations.get("last_trans").cloned() {
                if let Some(t) = b.translations.get(&last).cloned() {
                    if !t.trim().is_empty() {
                        b.text = t;
                    }
                }
            }
        }
        let json = serde_json::to_vec(&exp.blocks).map_err(|e| e.to_string())?;
        tokio::fs::write(blocks_dir.join(format!("{stem}.json")), json)
            .await
            .map_err(|e| e.to_string())?;
        let mut bg = exp.get_image();
        let overlay = exp.get_overlay();
        if bg.channels == overlay.channels && overlay.channels == 4 {
            // RGBA background: same compositing rule, keep background alpha
            for (a, b) in bg
                .data
                .chunks_exact_mut(4)
                .zip(overlay.data.chunks_exact(4))
            {
                if b[3] > 128 {
                    a[0] = b[0];
                    a[1] = b[1];
                    a[2] = b[2];
                }
            }
        } else if bg.channels == 3 && overlay.channels == 4 {
            // same compositing rule the renderer uses: alpha > 128 wins
            for (a, b) in bg
                .data
                .chunks_exact_mut(3)
                .zip(overlay.data.chunks_exact(4))
            {
                if b[3] > 128 {
                    a[0] = b[0];
                    a[1] = b[1];
                    a[2] = b[2];
                }
            }
        }
        let bg_path = bg_dir.join(format!("{stem}.png"));
        // channel count must match the encoder or image 0.25 asserts on save
        if bg.channels == 4 {
            image::RgbaImage::from_raw(bg.width as u32, bg.height as u32, bg.data)
                .ok_or("background buffer")
                .map(image::DynamicImage::ImageRgba8)?
                .save(&bg_path)
                .map_err(|e| format!("{e}"))?;
        } else if bg.channels == 3 {
            image::RgbImage::from_raw(bg.width as u32, bg.height as u32, bg.data)
                .ok_or("background buffer")
                .map(image::DynamicImage::ImageRgb8)?
                .save(&bg_path)
                .map_err(|e| format!("{e}"))?;
        } else {
            return Err(format!("unexpected background channels: {}", bg.channels));
        }
        Ok(())
    }
    .await;
    if let Err(e) = res {
        warn!("editor artifacts skipped for {stem}: {e}");
    }
}

/// Textless/passthrough page: empty blocks + original as the background, so
/// the manual editor can still add text boxes on pages nothing was detected.
async fn save_passthrough_artifacts(out_dir: &std::path::Path, stem: &str, src: &std::path::Path) {
    let res: Result<(), String> = async {
        let blocks_dir = out_dir.join("blocks");
        let bg_dir = out_dir.join("backgrounds");
        tokio::fs::create_dir_all(&blocks_dir).await.map_err(|e| e.to_string())?;
        tokio::fs::create_dir_all(&bg_dir).await.map_err(|e| e.to_string())?;
        tokio::fs::write(blocks_dir.join(format!("{stem}.json")), b"[]")
            .await
            .map_err(|e| e.to_string())?;
        // same originals/ layout as processed pages, so the editor toggle
        // works on textless pages too
        let orig_dir = out_dir.join("originals");
        tokio::fs::create_dir_all(&orig_dir).await.map_err(|e| e.to_string())?;
        if let Ok(bytes) = tokio::fs::read(src).await {
            let _ = tokio::fs::write(orig_dir.join(format!("{stem}.png")), bytes).await;
        }
        image::open(src)
            .map_err(|e| e.to_string())?
            .save(bg_dir.join(format!("{stem}.png")))
            .map_err(|e| e.to_string())?;
        Ok(())
    }
    .await;
    if let Err(e) = res {
        warn!("passthrough artifacts skipped for {stem}: {e}");
    }
}

/// Resolve a page's OCR-blocks + background files INDEPENDENTLY of each other.
///
/// The two layouts (results/<job>/… and results/<job>/translated/…) get mixed
/// by different flows: the editor's composite upload creates
/// translated/blocks/ without translated/backgrounds/, while the colouring
/// flow lands a pre-snapshot background in translated/backgrounds/ and leaves
/// the blocks at the root. A single directory probe then finds one file and
/// misses the other — which shows up as "no saved blocks: No such file" or, in
/// stage jobs, as an empty block list that silently skips the translate stage.
/// Reads must therefore look in both layouts; writes keep using `out_dir`.
fn page_inputs(results_root: &std::path::Path, page: &str) -> (std::path::PathBuf, std::path::PathBuf) {
    let png = format!("{page}.png");
    let js = format!("{page}.json");
    let bg = [
        results_root.join("translated").join("backgrounds").join(&png),
        results_root.join("backgrounds").join(&png),
    ];
    let blocks = [
        results_root.join("translated").join("blocks").join(&js),
        results_root.join("blocks").join(&js),
    ];
    let pick = |c: [std::path::PathBuf; 2]| -> std::path::PathBuf {
        c.iter()
            .find(|p| p.is_file())
            .cloned()
            .unwrap_or_else(move || c[0].clone())
    };
    // Prefer translated/ (the batch layout) when the file exists in both.
    (pick(bg), pick(blocks))
}

async fn run_render_page(cmd: &Value) {
    let job_id = cmd["job_id"].as_str().unwrap_or("").to_string();
    let page = cmd["page"].as_str().unwrap_or("").to_string();
    let page_ok = !page.is_empty()
        && page != "."
        && page != ".."
        && page.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'));
    if job_id.is_empty() || !page_ok {
        emit(&json!({
            "type": "manga_render_error", "job_id": job_id, "page": page,
            "error": "bad job_id or page name",
        }));
        emit_status_idle();
        return;
    }
    info!("render_page job start: {job_id} page={page}");
    emit_status_busy(&job_id, "render", &page, "render");

    let results_root = root().join("files").join("results").join(&job_id);
    // batch jobs render into results/<jobId>/translated, single jobs directly
    // under results/<jobId> — probe which layout this job used
    let mut out_dir = results_root.join("translated");
    // probe the background FILE, not the directories: the editor's composite
    // upload creates translated/blocks/ without ever writing
    // translated/backgrounds/, and a directory probe then strands follow-up
    // inpaint/export requests on a background path that never exists
    let in_translated = out_dir.join("backgrounds").join(format!("{page}.png")).is_file();
    if !in_translated {
        out_dir = results_root.clone();
    }
    let dest = {
        let d = out_dir.join(format!("{page}.png"));
        // project-flow stage jobs keep blocks/backgrounds directly under
        // results/<jobId>/, but the ZIP/CBZ packager reads translated/ —
        // render there so exports see the page.
        if !in_translated && results_root.join("translated").is_dir() {
            results_root.join("translated").join(format!("{page}.png"))
        } else {
            d
        }
    };
    // Reads resolve across both layouts; `out_dir` stays the write target.
    let (bg_path, blocks_path) = page_inputs(&results_root, &page);

    let result: Result<(u32, u32, Vec<(u16, u16, u16, u16)>), String> = async {
        let blocks: Vec<textline_merge::TextBlock> = if let Some(arr) = cmd.get("blocks") {
            let parsed: Vec<textline_merge::TextBlock> =
                serde_json::from_value(arr.clone()).map_err(|e| format!("bad blocks: {e}"))?;
            wire_manual_text(parsed)
        } else {
            let raw = tokio::fs::read(&blocks_path)
                .await
                .map_err(|e| format!("no saved blocks: {e}"))?;
            serde_json::from_slice(&raw).map_err(|e| format!("blocks parse: {e}"))?
        };
        let bg = match image::open(&bg_path) {
            Ok(img) => img,
            Err(e) => {
                // textless pages (covers, splash art) skip inpaint and never
                // get a background — render straight on the original instead
                let orig = ["png", "webp", "jpg"]
                    .iter()
                    .map(|ext| results_root.join("originals").join(format!("{page}.{ext}")))
                    .find(|p| p.is_file())
                    .ok_or_else(|| format!("open background (page never processed?): {e}"))?;
                image::open(&orig).map_err(|e| format!("open original for render: {e}"))?
            }
        };
        // phase 3: composite the editor's manual cleanup layer (PUT by the
        // service's manual/{page} route) over the clean background and under
        // the lettering. backgrounds/ is NEVER written by this — a render
        // stays a pure f(bg, manual, text): erasing strokes then re-rendering
        // restores the base pixels, and the client preview (base → manual →
        // blocks) matches the written artifact exactly.
        let bg = {
            let manual_path = results_root.join("manual").join(format!("{page}.png"));
            match tokio::fs::read(&manual_path).await {
                Ok(bytes) => match image::load_from_memory(&bytes) {
                    Ok(layer) => {
                        let layer = layer.to_rgba8();
                        if layer.width() == bg.width() && layer.height() == bg.height() {
                            let mut base = bg.to_rgba8();
                            image::imageops::overlay(&mut base, &layer, 0, 0);
                            info!("render {job_id}/{page}: manual layer composited");
                            image::DynamicImage::ImageRgba8(base)
                        } else {
                            warn!(
                                "render {job_id}/{page}: manual layer {}x{} != page {}x{} — skipped",
                                layer.width(),
                                layer.height(),
                                bg.width(),
                                bg.height()
                            );
                            bg
                        }
                    }
                    Err(e) => {
                        warn!("render {job_id}/{page}: manual layer unreadable: {e}");
                        bg
                    }
                },
                Err(_) => bg,
            }
        };
        let (w, h) = (bg.width(), bg.height());
        let empty = image::RgbaImage::from_pixel(w, h, image::Rgba([0, 0, 0, 0]));
        let mut exp = export::Export::new(bg, image::DynamicImage::ImageRgba8(empty), blocks, None);
        // backfill bubble outlines for pages saved before the field existed,
        // so editor renders make them highlightable
        if exp.blocks.iter().any(|b| b.bubble_polygon.is_none()) {
            let polys = png::bubble_polygons(&exp);
            for (b, p) in exp.blocks.iter_mut().zip(polys) {
                if b.bubble_polygon.is_none() {
                    b.bubble_polygon = p;
                }
            }
        }
        // remember the edits (+ outlines) as the new baseline for this page
        if let Ok(json) = serde_json::to_vec(&exp.blocks) {
            let _ = tokio::fs::write(&blocks_path, json).await;
        }
        let mut renderer = png::PngRenderer::with_fonts(Some(&root().join("fonts")));
        // editor render options: font_family, font_size, fg_color/bg_color/
        // outline_color (#rrggbb), outline_width (px)
        let opts = cmd.get("options");
        let opt_str = |k: &str| {
            opts.and_then(|o| o.get(k))
                .and_then(Value::as_str)
                .map(str::to_string)
        };
        let opt_f32 = |k: &str| {
            opts.and_then(|o| o.get(k))
                .and_then(Value::as_f64)
                .map(|v| v as f32)
        };
        let opt_hex = |k: &str| opt_str(k).as_deref().and_then(parse_hex_color);
        let opt_bool = |k: &str| opts.and_then(|o| o.get(k)).and_then(Value::as_bool);
        let fs_opt = opt_f32("font_size").filter(|v| (4.0..=512.0).contains(v));
        let cfg = png::PngRenderConfig {
            manual: true,
            family: opt_str("font_family").filter(|s| !s.is_empty()),
            fg_color: opt_hex("fg_color"),
            bg_color: opt_hex("bg_color"),
            outline_color: opt_hex("outline_color"),
            outline_width: opt_f32("outline_width").filter(|v| *v > 0.0),
            balanced_wrap: opt_bool("balanced_wrap").unwrap_or(true),
            font_size: fs_opt.unwrap_or(24.0),
            fixed_fontsize: fs_opt.is_some(),
            ..Default::default()
        };
        let out_img = renderer
            .render(exp, cfg)
            .to_image()
            .map_err(|e| format!("render: {e}"))?;
        let rects: Vec<(u16, u16, u16, u16)> =
            std::mem::take(&mut renderer.rendered_rects);
        out_img.save(&dest).map_err(|e| format!("save: {e}"))?;
        Ok((out_img.width(), out_img.height(), rects))
    }
    .await;

    match result {
        Ok((width, height, rects)) => {
            let rel = dest.strip_prefix(root()).unwrap_or(&dest).to_string_lossy().to_string();
            emit(&json!({
                "type": "manga_render_result",
                "job_id": job_id, "page": page,
                "output_path": rel, "width": width, "height": height,
                "rendered_rects": rects.iter().map(|(x, y, w, h)| json!({"x": x, "y": y, "w": w, "h": h})).collect::<Vec<_>>(),
            }));
            info!("render_page done: {job_id} page={page}");
        }
        Err(e) => {
            emit(&json!({
                "type": "manga_render_error", "job_id": job_id, "page": page, "error": e,
            }));
            error!("render_page failed: {job_id} page={page}: {e}");
        }
    }
    emit_status_idle();
}

/// Extract ONLY the bubble outlines for pages saved before `bubble_polygon`
/// existed: reads blocks json + inpainted background, computes each block's
/// balloon contour, rewrites the blocks json. No page re-render, so any
/// WYSIWYG lettering edits in the PNG stay untouched.
async fn run_extract_bubbles(cmd: &Value) {
    let job_id = cmd["job_id"].as_str().unwrap_or("").to_string();
    let page = cmd["page"].as_str().unwrap_or("").to_string();
    let page_ok = !page.is_empty()
        && page != "."
        && page != ".."
        && page.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'));
    if job_id.is_empty() || !page_ok {
        emit(&json!({
            "type": "bubbles_error", "job_id": job_id, "page": page,
            "error": "bad job_id or page name",
        }));
        return;
    }
    let results_root = root().join("files").join("results").join(&job_id);
    // Read-side resolution across both layouts (see page_inputs): blocks may
    // live at the job root while a later flow landed the background under
    // translated/backgrounds/.
    let (bg_path, blocks_path) = page_inputs(&results_root, &page);
    let result: Result<usize, String> = async {
        let raw = tokio::fs::read(&blocks_path)
            .await
            .map_err(|e| format!("no saved blocks: {e}"))?;
        let parsed: Vec<textline_merge::TextBlock> =
            serde_json::from_slice(&raw).map_err(|e| format!("blocks parse: {e}"))?;
        let bg = image::open(&bg_path).map_err(|e| format!("open background: {e}"))?;
        let (w, h) = (bg.width(), bg.height());
        let empty = image::RgbaImage::from_pixel(w, h, image::Rgba([0, 0, 0, 0]));
        let mut exp = export::Export::new(bg, image::DynamicImage::ImageRgba8(empty), parsed, None);
        let polys = png::bubble_polygons(&exp);
        let mut n = 0usize;
        for (b, p) in exp.blocks.iter_mut().zip(polys) {
            if b.bubble_polygon.is_none() {
                if p.is_some() {
                    n += 1;
                }
                b.bubble_polygon = p;
            }
        }
        if let Ok(json) = serde_json::to_vec(&exp.blocks) {
            let _ = tokio::fs::write(&blocks_path, json).await;
        }
        Ok(n)
    }
    .await;
    match result {
        Ok(n) => {
            info!("extract_bubbles {job_id} page={page}: +{n} outline(s)");
            emit(&json!({
                "type": "bubbles_done", "job_id": job_id, "page": page, "count": n,
            }));
        }
        Err(e) => {
            warn!("extract_bubbles {job_id} page={page} failed: {e}");
            emit(&json!({
                "type": "bubbles_error", "job_id": job_id, "page": page, "error": e,
            }));
        }
    }
}

/// Manual brush inpainting (editor): the client paints a mask over the
/// inpainted background; the model repaints just those pixels and the
/// background artifact is replaced in place.
// Region re-OCR: user marquee-selects an area on the ORIGINAL scan in the
// editor; we crop that rect out of the page's original image, run the same
// detector -> OCR -> merge -> translator chain on the crop, and emit the
// source lines + their translations so the editor can show them and/or insert
// them as text layers. Catches bubbles the full-page pass missed (SFX-heavy
// pages, small balloons) without re-rendering the whole page.
async fn run_ocr_region(models: &mut Models, cmd: &Value) {
    let job_id = cmd["job_id"].as_str().unwrap_or("").to_string();
    let page = cmd["page"].as_str().unwrap_or("").to_string();
    let page_ok = !page.is_empty()
        && page != "."
        && page != ".."
        && page.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'));
    let bad = |e: String| {
        emit(&json!({
            "type": "ocr_region_error", "job_id": job_id, "page": page, "error": e,
        }));
        emit_status_idle();
    };
    if job_id.is_empty() || !page_ok {
        bad("bad job_id or page name".into());
        return;
    }
    let rect: [f64; 4] = match cmd.get("rect").and_then(|v| serde_json::from_value(v.clone()).ok()) {
        Some(r) => r,
        None => {
            bad("missing rect [x,y,w,h]".into());
            return;
        }
    };
    info!("ocr_region job start: {job_id} page={page} rect={rect:?}");
    emit_status_busy(&job_id, "ocr_region", &page, "ocr");

    let result: Result<Vec<Value>, String> = async {
        // Locate the ORIGINAL scan for this page (never the inpainted result).
        let stem = page.split('.').next().unwrap_or(page.as_str());
        let results_root = root().join("files").join("results").join(&job_id);
        let mut candidates = vec![
            results_root.join("translated").join("originals").join(format!("{stem}.png")),
            results_root.join("originals").join(format!("{stem}.png")),
            results_root.join("translated").join("extracted").join(&page),
            results_root.join("extracted").join(&page),
        ];
        let up = root().join("files").join("uploads").join(&job_id);
        for ext in ["webp", "png", "jpg", "jpeg"] {
            candidates.push(up.join(format!("input.{ext}")));
            candidates.push(up.join("extracted").join(&page));
        }
        let src = candidates.into_iter().find(|p| p.is_file()).ok_or_else(|| {
            format!("no original scan found for page {page} (job {job_id})")
        })?;

        // the originals artifacts keep the ORIGINAL bytes under a .png name
        // (e.g. a webp upload) — infer the format from content, not extension
        let bytes = std::fs::read(&src).map_err(|e| format!("read original: {e}"))?;
        let full = image::load_from_memory(&bytes).map_err(|e| format!("open original: {e}"))?;
        let (fw, fh) = (full.width() as f64, full.height() as f64);
        let (mut x, mut y, mut w, mut h) = (rect[0], rect[1], rect[2], rect[3]);
        if w < 8.0 || h < 8.0 {
            return Err("selection too small".into());
        }
        x = x.clamp(0.0, fw - 8.0);
        y = y.clamp(0.0, fh - 8.0);
        w = w.min(fw - x);
        h = h.min(fh - y);
        // DBNet loses accuracy on tight crops (bubble edges cut off the
        // probability map) and on small crops even with upscaling. Large
        // selections crop directly; small ones run detection on the FULL page
        // and filter blocks to the selection afterwards — same quality as the
        // page pass, only the selected blocks get translated.
        let full_page_mode = w.max(h) < 700.0;
        let mut det_scale = 1.0f64;
        let img = if full_page_mode {
            let (img, alpha) = interface_image::RawImage::rgba(full.clone());
            let _ = alpha;
            img
        } else {
            let crop = full.crop_imm(x as u32, y as u32, w as u32, h as u32);
            // upscale mid-size crops so detection sees page-like pixel scale
            if w.max(h) < 1100.0 {
                det_scale = (1100.0 / w.max(h)).min(2.5);
            }
            let crop = if det_scale > 1.0 {
                crop.resize_exact(
                    (w * det_scale) as u32,
                    (h * det_scale) as u32,
                    image::imageops::FilterType::Lanczos3,
                )
            } else {
                crop
            };
            let (img, alpha) = interface_image::RawImage::rgba(crop);
            let _ = alpha;
            img
        };

        let settings = build_settings(cmd)?;
        let ip: crate::execute::ImageProcessor =
            std::sync::Arc::new(interface_image::CpuImageProcessor::default());

        apply_custom_openai(models, cmd).await?;

        let det = models
            .run_detector(&img, &settings.detector, &ip)
            .await
            .map_err(|e| format!("detect: {e}"))?;
        let areas = det.textlines;
        let block_level = det.block_level_regions;
        let balloon_edges = ::textline_merge::BalloonEdges::from_instances(
            &det.bubble_instances,
            img.width,
            img.height,
        );
        if areas.is_empty() {
            return Ok(vec![]);
        }
        let areas: Vec<std::sync::Arc<parking_lot::Mutex<_>>> =
            areas.into_iter().map(|a| std::sync::Arc::new(parking_lot::Mutex::new(a))).collect();
        let textlines = models
            .run_ocr(&img, &areas, &settings.ocr, &None, &ip)
            .await
            .map_err(|e| format!("ocr: {e}"))?;
        if textlines.is_empty() {
            return Ok(vec![]);
        }
        let regions = crate::execute::textline_merge::detector_regions(block_level, &areas, &textlines);
        let blocks = models
            .run_textline_merge(
                &textlines,
                img.width,
                img.height,
                &settings.ocr,
                &settings.translator,
                balloon_edges.as_ref(),
                regions.as_deref(),
            )
            .map_err(|e| format!("merge: {e}"))?;
        // full-page mode: keep only blocks whose center lands inside the
        // user's selection (page coords == detection coords there)
        let blocks: Vec<_> = blocks
            .into_iter()
            .filter(|b| {
                if !full_page_mode {
                    return true;
                }
                let (mut sx, mut sy, mut n) = (0.0f64, 0.0f64, 0.0f64);
                for quad in &b.lines {
                    for p in quad {
                        sx += p.x as f64;
                        sy += p.y as f64;
                        n += 1.0;
                    }
                }
                if n == 0.0 {
                    return false;
                }
                let (cx, cy) = (sx / n, sy / n);
                cx >= x && cx <= x + w && cy >= y && cy <= y + h
            })
            .collect();
        if blocks.is_empty() {
            return Ok(vec![]);
        }
        let blocks = models
            .run_pre_dict(blocks, &settings.translator)
            .map_err(|e| format!("pre_dict: {e}"))?;
        let blocks = models
            .run_translators(blocks, &settings.translator)
            .await
            .map_err(|e| format!("translate: {e}"))?;
        let blocks = models
            .run_post_dict(blocks, &settings.translator)
            .map_err(|e| format!("post_dict: {e}"))?;

        let target = cmd
            .get("target_lang")
            .and_then(|v| v.as_str())
            .unwrap_or("en")
            .to_lowercase();
        let ox = if full_page_mode { 0.0 } else { x };
        let oy = if full_page_mode { 0.0 } else { y };
        let lines = blocks
            .iter()
            .map(|b| {
                let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
                for quad in &b.lines {
                    for p in quad {
                        x0 = x0.min(p.x as f64);
                        y0 = y0.min(p.y as f64);
                        x1 = x1.max(p.x as f64);
                        y1 = y1.max(p.y as f64);
                    }
                }
                let trans = b
                    .translations
                    .get(&target)
                    .cloned()
                    .or_else(|| b.translations.values().next().cloned())
                    .unwrap_or_default();
                json!({
                    "x": ox + x0 / det_scale, "y": oy + y0 / det_scale,
                    "w": (x1 - x0).max(1.0) / det_scale, "h": (y1 - y0).max(1.0) / det_scale,
                    "src": b.text, "trans": trans,
                })
            })
            .collect();
        Ok(lines)
    }
    .await;

    match result {
        Ok(lines) => {
            info!("ocr_region done: {job_id} page={page}: {} line(s)", lines.len());
            emit(&json!({
                "type": "ocr_region_done", "job_id": job_id, "page": page, "lines": lines,
            }));
        }
        Err(e) => {
            warn!("ocr_region failed: {job_id} page={page}: {e}");
            emit(&json!({
                "type": "ocr_region_error", "job_id": job_id, "page": page, "error": e,
            }));
        }
    }
    emit_status_idle();
}

async fn run_inpaint_region(models: &Models, cmd: &Value) {
    // Editor fills always release their sd.cpp context at the end of
    // run_inpainter; clear any stale batch chunk-hold just in case.
    crate::execute::inpainter::set_chunk_hold(false);
    let job_id = cmd["job_id"].as_str().unwrap_or("").to_string();
    let page = cmd["page"].as_str().unwrap_or("").to_string();
    let page_ok = !page.is_empty()
        && page != "."
        && page != ".."
        && page.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'));
    if job_id.is_empty() || !page_ok {
        emit(&json!({
            "type": "inpaint_region_error", "job_id": job_id, "page": page,
            "error": "bad job_id or page name",
        }));
        emit_status_idle();
        return;
    }
    info!(
        "inpaint_region job start: {job_id} page={page} model={}",
        cmd["model"].as_str().unwrap_or("lama")
    );
    emit_status_busy(&job_id, "inpaint", &page, "inpaint");

    let results_root = root().join("files").join("results").join(&job_id);
    // Read-side resolution across both layouts (see page_inputs).
    let (bg_path, _) = page_inputs(&results_root, &page);

    let result: Result<(), String> = async {
        let b64 = cmd["mask"].as_str().ok_or("missing mask")?;
        let b64 = b64.split_once(',').map(|v| v.1).unwrap_or(b64);
        let bytes = STANDARD.decode(b64).map_err(|e| format!("mask base64: {e}"))?;
        let bg_img = image::open(&bg_path).map_err(|e| format!("open background: {e}"))?;
        let (w, h) = (bg_img.width(), bg_img.height());
        let mask_img = image::load_from_memory(&bytes)
            .map_err(|e| format!("mask decode: {e}"))?
            .resize_exact(w, h, image::imageops::FilterType::Triangle);
        let gray = mask_img.to_luma8();
        let mut mdata: Vec<u8> = Vec::with_capacity((w as usize) * (h as usize));
        for px in gray.pixels() {
            mdata.push(if px.0[0] > 127 { 255 } else { 0 });
        }
        if mdata.iter().all(|v| *v == 0) {
            return Err("mask is empty".into());
        }
        let mask = interface_image::Mask {
            width: w as u16,
            height: h as u16,
            data: mdata,
        };
        let rgb = bg_img.to_rgb8();
        let raw = interface_image::RawImage {
            data: rgb.into_raw(),
            width: w as u16,
            height: h as u16,
            channels: 3,
        };
        // Editor generative fill: model & prompt come from the caller. The mask
        // is exactly what the user painted, so skip the tiered auto-fill (it
        // would quietly replace deliberate strokes with paper fills) and skip
        // engine-side windowing (the diffusion modules window internally around
        // the mask; LaMa takes a single page pass).
        let model = cmd["model"].as_str().unwrap_or("lama");
        let cfg = crate::settings::InpainterSettings {
            inpainting_size: 2048,
            inpainter: match model {
                "auto" => crate::settings::Inpainter::Auto,
                "lama_large" => crate::settings::Inpainter::LamaLarge,
                "lama_mpe" => crate::settings::Inpainter::LamaMpe,
                "qwen_edit" | "qwen_edit_uncensored" => crate::settings::Inpainter::QwenEdit,
                "flux2_klein" => crate::settings::Inpainter::Flux2Klein,
                "flux3_klein" => crate::settings::Inpainter::Flux3Klein,
                _ => crate::settings::Inpainter::LamaAot,
            },
            prompt: cmd["prompt"]
                .as_str()
                .map(str::to_string)
                .filter(|s| !s.trim().is_empty()),
            variant: (model == "qwen_edit_uncensored").then(|| "uncensored".to_string()),
            windowed_inpaint: false,
            tiered_cleanup: false,
            ..Default::default()
        };
        let ip: crate::execute::ImageProcessor =
            std::sync::Arc::new(interface_image::CpuImageProcessor::default());
        let (out, _, route) = models
            .run_inpainter(&raw, mask.clone(), mask, &cfg, &ip, &[], &[])
            .await
            .map_err(|e| format!("inpaint: {e}"))?;
        // manual region re-pick: the user chose the model, so the stage
        // routes/<page>.json report (what the ROUTER did) stays untouched;
        // log this run for grep-ability only.
        info!(
            "Route(region): {}",
            serde_json::to_string(&route).unwrap_or_default()
        );
        let img = image::RgbImage::from_raw(out.width as u32, out.height as u32, out.data)
            .ok_or("output buffer")?;
        let mut buf = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut buf, image::ImageFormat::Png)
            .map_err(|e| format!("encode: {e}"))?;
        tokio::fs::write(&bg_path, buf.into_inner())
            .await
            .map_err(|e| format!("save background: {e}"))?;
        Ok(())
    }
    .await;

    match result {
        Ok(()) => {
            info!("inpaint_region done: {job_id} page={page}");
            emit(&json!({
                "type": "inpaint_region_done", "job_id": job_id, "page": page,
            }));
        }
        Err(e) => {
            warn!("inpaint_region failed: {job_id} page={page}: {e}");
            emit(&json!({
                "type": "inpaint_region_error", "job_id": job_id, "page": page, "error": e,
            }));
        }
    }
    emit_status_idle();
}

/// Editor "Colorize page": paint the current lettering-free background in
/// place with the Manga Light colorizer. Pages that already carry color are
/// a no-op (status "already_color"); the client refetches the background.
///
/// `colorizer: "flux2_klein"` switches to the reference-conditioned pass
/// (project reference library path): per-panel chain-ref generations
/// against one composed board, written to a SEPARATE `out` file — the
/// background is never touched; accepting a result is an explicit call on
/// the service side. The two modes share validation, progress and the
/// done/error event shape.
async fn run_colorize_page(models: &Models, cmd: &Value) {
    let job_id = cmd["job_id"].as_str().unwrap_or("").to_string();
    let page = cmd["page"].as_str().unwrap_or("").to_string();
    let page_ok = !page.is_empty()
        && page != "."
        && page != ".."
        && page.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'));
    if job_id.is_empty() || !page_ok {
        emit(&json!({
            "type": "colorize_page_error", "job_id": job_id, "page": page,
            "error": "bad job_id or page name",
        }));
        emit_status_idle();
        return;
    }
    if cmd.get("colorizer").and_then(Value::as_str) == Some("flux2_klein") {
        run_flux_colorize_page(models, cmd, &job_id, &page).await;
        return;
    }
    info!("colorize_page job start: {job_id} page={page}");
    emit_status_busy(&job_id, "colorize", &page, "colorize");

    // Read-side resolution across both layouts (see page_inputs), preferring
    // the editor's translated/backgrounds copy.
    let results_root = root().join("files").join("results").join(&job_id);
    let (bg_path, _) = page_inputs(&results_root, &page);

    let result: Result<&'static str, String> = async {
        let bg_img = image::open(&bg_path).map_err(|e| format!("open background: {e}"))?;
        let (w, h) = (bg_img.width(), bg_img.height());
        let rgb = bg_img.to_rgb8();
        let raw = interface_image::RawImage {
            data: rgb.into_raw(),
            width: w as u16,
            height: h as u16,
            channels: 3,
        };
        let cfg = crate::settings::ColorizationSettings {
            colorizer: Some(crate::settings::Colorizer::MangaLight),
            size: cmd.get("size").and_then(Value::as_u64).map(|v| v as u32),
            keep_ink: cmd.get("keep_ink").and_then(Value::as_bool),
            use_reference: cmd.get("use_reference").and_then(Value::as_bool),
            ..Default::default()
        };
        // Reference palette: nearest already-colored original of this job,
        // so painting a page from the editor keeps the chapter's colors.
        let reference = if cfg.use_reference.unwrap_or(true) {
            let mut pages: Vec<std::path::PathBuf> = std::fs::read_dir(results_root.join("originals"))
                .map(|rd| {
                    rd.filter_map(|e| e.ok().map(|e| e.path()))
                        .filter(|p| {
                            p.extension()
                                .and_then(|x| x.to_str())
                                .map(|x| matches!(x.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "webp"))
                                .unwrap_or(false)
                        })
                        .collect()
                })
                .unwrap_or_default();
            pages.sort();
            pages
                .iter()
                .position(|p| p.file_stem().map(|s| s.to_string_lossy().to_string()) == Some(page.clone()))
                .and_then(|i| crate::execute::colorizer::find_color_reference(&pages, i))
        } else {
            None
        };
        let ip: crate::execute::ImageProcessor =
            std::sync::Arc::new(interface_image::CpuImageProcessor::default());
        // run_colorizer reports Ok(None) for pages that already have color.
        let Some(out) = models
            .run_colorizer(&raw, &cfg, &ip, reference.as_ref())
            .await
            .map_err(|e| format!("colorize: {e}"))?
        else {
            return Ok("already_color");
        };
        let img = image::RgbImage::from_raw(out.width as u32, out.height as u32, out.data)
            .ok_or("output buffer")?;
        let mut buf = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut buf, image::ImageFormat::Png)
            .map_err(|e| format!("encode: {e}"))?;
        tokio::fs::write(&bg_path, buf.into_inner())
            .await
            .map_err(|e| format!("save background: {e}"))?;
        Ok("colored")
    }
    .await;

    match result {
        Ok(status) => {
            info!("colorize_page done: {job_id} page={page} status={status}");
            emit(&json!({
                "type": "colorize_page_done", "job_id": job_id, "page": page,
                "status": status,
            }));
        }
        Err(e) => {
            warn!("colorize_page failed: {job_id} page={page}: {e}");
            emit(&json!({
                "type": "colorize_page_error", "job_id": job_id, "page": page, "error": e,
            }));
        }
    }
    emit_status_idle();
}

/// Resolve engine-relative paths ("files/...") under the engine root,
/// rejecting traversal. Used for color reference boards handed in by the
/// service's project reference library.
fn resolve_engine_rel(rel: &str) -> Result<std::path::PathBuf, String> {
    if !rel.starts_with("files/") || rel.contains("..") {
        return Err(format!("unsafe path {rel}"));
    }
    Ok(root().join(rel))
}

fn open_raw(path: &std::path::Path) -> Result<interface_image::RawImage, String> {
    let img = image::open(path)
        .map_err(|e| format!("open {}: {e}", path.display()))?
        .into_rgb8();
    Ok(interface_image::RawImage {
        data: img.clone().into_raw(),
        width: img.width() as u16,
        height: img.height() as u16,
        channels: 3,
    })
}

/// Compose multiple reference crops into ONE color board (the LoRA's
/// second input — it consumes exactly two images, so several profiles
/// never go in as several inputs). Deterministic 2-column grid, white
/// gutters, capped long side; verified-hex swatches ride as a strip at
/// the bottom. Deliberately sparse: <= 6 items, no overlap, identities
/// stay distinguishable (reference board quality beats reference count).
fn compose_board(items: &[Value], swatches: &[Value], out_rel: &str) -> Result<usize, String> {
    if items.is_empty() || items.len() > 6 {
        return Err("compose takes 1..=6 items".into());
    }
    const CELL_W: u32 = 448;
    const CELL_MAX_H: u32 = 640;
    const GAP: u32 = 16;
    let mut cells: Vec<image::RgbImage> = Vec::new();
    for it in items {
        let rel = it
            .get("path")
            .and_then(Value::as_str)
            .ok_or("item needs a path")?;
        let raw = open_raw(&resolve_engine_rel(rel)?)?;
        let mut img =
            image::RgbImage::from_raw(raw.width as u32, raw.height as u32, raw.data)
                .ok_or("image buffer")?;
        if let Some(r) = it.get("rect") {
            let (x, y) = (
                r.get("x").and_then(Value::as_u64).unwrap_or(0) as u32,
                r.get("y").and_then(Value::as_u64).unwrap_or(0) as u32,
            );
            let (w, h) = (
                r.get("w").and_then(Value::as_u64).unwrap_or(0) as u32,
                r.get("h").and_then(Value::as_u64).unwrap_or(0) as u32,
            );
            if w == 0 || h == 0 || x + w > img.width() || y + h > img.height() {
                return Err("crop rect outside the image".into());
            }
            let mut cropped = image::RgbImage::new(w, h);
            for dy in 0..h {
                for dx in 0..w {
                    cropped.put_pixel(dx, dy, *img.get_pixel(x + dx, y + dy));
                }
            }
            img = cropped;
        }
        let scale = (CELL_W as f64 / img.width() as f64)
            .min(CELL_MAX_H as f64 / img.height() as f64)
            .min(1.0f64).max(0.0);
        let (tw, th) = (
            ((img.width() as f64 * scale).round().max(1.0)) as u32,
            ((img.height() as f64 * scale).round().max(1.0)) as u32,
        );
        cells.push(image::imageops::resize(
            &img,
            tw.max(16),
            th.max(16),
            image::imageops::FilterType::Lanczos3,
        ));
    }
    let cols = 2usize;
    let rows = cells.len().div_ceil(cols);
    let row_h: Vec<u32> = (0..rows)
        .map(|r| {
            cells[r * cols..(r * cols + cols).min(cells.len())]
                .iter()
                .map(|c| c.height())
                .max()
                .unwrap_or(0)
        })
        .collect();
    let swatch_h = if swatches.is_empty() { 0 } else { 56 };
    let board_w = cols as u32 * CELL_W + GAP * 3;
    let board_h: u32 = row_h.iter().sum::<u32>() + GAP * (rows as u32 + 1) + swatch_h;
    let mut board = image::RgbImage::from_pixel(board_w, board_h, image::Rgb([255, 255, 255]));
    for (i, cell) in cells.iter().enumerate() {
        let (r, c) = (i / cols, i % cols);
        let x = GAP + (c as u32) * (CELL_W + GAP) + (CELL_W - cell.width()) / 2;
        let y = GAP + (0..r).map(|k| row_h[k] + GAP).sum::<u32>();
        for dy in 0..cell.height() {
            for dx in 0..cell.width() {
                board.put_pixel(x + dx, y + dy, *cell.get_pixel(dx, dy));
            }
        }
    }
    if !swatches.is_empty() {
        let hexes: Vec<(u8, u8, u8)> = swatches
            .iter()
            .filter_map(|v| v.as_str().and_then(parse_hex_color))
            .collect();
        if !hexes.is_empty() {
            let seg = board_w / hexes.len() as u32;
            let y0 = board_h - swatch_h + GAP / 2;
            for (i, (r, g, b)) in hexes.iter().enumerate() {
                for dx in 0..seg {
                    let x = i as u32 * seg + dx;
                    if x >= board_w {
                        break;
                    }
                    for dy in 0..(swatch_h - GAP) {
                        board.put_pixel(x, y0 + dy, image::Rgb([*r, *g, *b]));
                    }
                }
            }
        }
    }
    let mut buf = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(board)
        .write_to(&mut buf, image::ImageFormat::Png)
        .map_err(|e| format!("encode: {e}"))?;
    let dest = resolve_engine_rel(out_rel)?;
    // the caller (service color workspace) may name a board inside a folder
    // that does not exist yet — the engine owns creating it
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("board dir: {e}"))?;
    }
    std::fs::write(&dest, buf.into_inner()).map_err(|e| format!("save: {e}"))?;
    Ok(items.len())
}

/// Reference-library tools the service cannot do offline (image ops in
/// the engine's Python-free domain): crop-with-lineage, palette analysis
/// (same k-means as the harmonizer) and board composition. Responds
/// `ref_tool_result {req_id, ok, ...}`.
async fn run_ref_tool(cmd: &Value) {
    let req_id = cmd.get("req_id").and_then(Value::as_str).unwrap_or("").to_string();
    let op = cmd.get("op").and_then(Value::as_str).unwrap_or("").to_string();
    let respond = |payload: Value| {
        let mut obj = payload.as_object().cloned().unwrap_or_default();
        obj.insert("type".into(), json!("ref_tool_result"));
        obj.insert("req_id".into(), json!(req_id));
        emit(&Value::Object(obj));
    };
    match op.as_str() {
        "crop" => {
            let out = match (
                cmd.get("path").and_then(Value::as_str),
                cmd.get("out").and_then(Value::as_str),
            ) {
                (Some(src), Some(out)) => {
                    let (x, y) = (
                        cmd.get("x").and_then(Value::as_u64).unwrap_or(0) as u32,
                        cmd.get("y").and_then(Value::as_u64).unwrap_or(0) as u32,
                    );
                    let (w, h) = (
                        cmd.get("w").and_then(Value::as_u64).unwrap_or(0) as u32,
                        cmd.get("h").and_then(Value::as_u64).unwrap_or(0) as u32,
                    );
                    (|| -> Result<(), String> {
                        let raw = open_raw(&resolve_engine_rel(src)?)?;
                        let img = image::RgbImage::from_raw(
                            raw.width as u32,
                            raw.height as u32,
                            raw.data,
                        )
                        .ok_or("image buffer")?;
                        if w == 0 || h == 0 || x + w > img.width() || y + h > img.height() {
                            return Err("crop rect outside the image".into());
                        }
                        let cropped = image::imageops::crop_imm(&img, x, y, w, h).to_image();
                        let mut buf = std::io::Cursor::new(Vec::new());
                        image::DynamicImage::ImageRgb8(cropped)
                            .write_to(&mut buf, image::ImageFormat::Png)
                            .map_err(|e| format!("encode: {e}"))?;
                        std::fs::write(resolve_engine_rel(out)?, buf.into_inner())
                            .map_err(|e| format!("save: {e}"))?;
                        Ok(())
                    })()
                }
                _ => Err("crop needs path and out".into()),
            };
            match out {
                Ok(()) => respond(json!({"ok": true})),
                Err(e) => respond(json!({"ok": false, "error": e})),
            }
        }
        "palette" => match cmd.get("path").and_then(Value::as_str) {
            Some(src) => match resolve_engine_rel(src).and_then(|p| open_raw(&p)) {
                Ok(raw) => {
                    let pal = crate::execute::colorizer::palette_clusters(&raw);
                    respond(json!({
                        "ok": true,
                        "palette": pal
                            .iter()
                            .map(|(hex, share)| json!({"hex": hex, "share": share}))
                            .collect::<Vec<_>>(),
                    }))
                }
                Err(e) => respond(json!({"ok": false, "error": e})),
            },
            None => respond(json!({"ok": false, "error": "palette needs path"})),
        },
        "compose" => {
            let items = cmd
                .get("items")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let swatches = cmd
                .get("swatches")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            match cmd.get("out").and_then(Value::as_str) {
                Some(out) => match compose_board(&items, &swatches, out) {
                    Ok(n) => respond(json!({"ok": true, "items": n})),
                    Err(e) => respond(json!({"ok": false, "error": e})),
                },
                None => respond(json!({"ok": false, "error": "compose needs out"})),
            }
        }
        "faces" => match cmd.get("path").and_then(Value::as_str) {
            Some(src) => match resolve_engine_rel(src) {
                Ok(p) => {
                    let min = cmd.get("min_score").and_then(Value::as_f64).map(|v| v as f32);
                    match crate::execute::faces::detect_faces(&p, min).await {
                        Ok(faces) => respond(json!({ "ok": true, "faces": faces })),
                        Err(e) => respond(json!({ "ok": false, "error": format!("{e}") })),
                    }
                }
                Err(e) => respond(json!({ "ok": false, "error": e })),
            },
            None => respond(json!({ "ok": false, "error": "faces needs path" })),
        },
        "garments" => match cmd.get("path").and_then(Value::as_str) {
            Some(src) => match resolve_engine_rel(src) {
                Ok(p) => {
                    let min = cmd.get("min_score").and_then(Value::as_f64).map(|v| v as f32);
                    match crate::execute::garments::detect_garments(&p, min).await {
                        Ok(garments) => respond(json!({ "ok": true, "garments": garments })),
                        Err(e) => respond(json!({ "ok": false, "error": format!("{e}") })),
                    }
                }
                Err(e) => respond(json!({ "ok": false, "error": e })),
            },
            None => respond(json!({ "ok": false, "error": "garments needs path" })),
        },
        other => respond(json!({ "ok": false, "error": format!("unknown ref_tool op {other}") })),
    }
}

/// The FLUX.2-klein-base-9B + mngclranm reference-conditioned pass for
/// one editor page. Writes an independent generation; the lettering-free
/// background is never overwritten (Part 10.2 of the feature spec).
async fn run_flux_colorize_page(models: &Models, cmd: &Value, job_id: &str, page: &str) {
    info!("flux colorize_page job start: {job_id} page={page}");
    emit_status_busy(&job_id, "colorize", page, "colorize");

    // Same background probe as the manga-light path: color the cleaned,
    // lettering-free background, not the raw scan.
    let results_root = root().join("files").join("results").join(job_id);
    let mut bg_dir = results_root.join("translated");
    if !bg_dir.join("backgrounds").join(format!("{page}.png")).is_file() {
        bg_dir = results_root.clone();
    }
    let bg_path = bg_dir.join("backgrounds").join(format!("{page}.png"));

    // Output default: an independent colorout file; the service passes a
    // concrete out when it tracks the generation in colorjobs.json.
    let out_rel = match cmd.get("out").and_then(Value::as_str) {
        Some(o) => resolve_engine_rel(o),
        None => Err("flux coloring needs an explicit out path".to_string()),
    };

    let refs: Vec<String> = cmd
        .get("reference_paths")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();

    // Deterministic seeds are recorded in the job metadata; random ones
    // are picked here so the done event can report what was used.
    let seed = cmd.get("seed").and_then(Value::as_i64).unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos() as i64 ^ (d.as_secs() as i64 * 1000))
            .unwrap_or(42)
    });
    let prompt = cmd
        .get("prompt")
        .and_then(Value::as_str)
        .filter(|p| !p.trim().is_empty())
        .unwrap_or("mngclranm")
        .to_string();

    let result: Result<Value, String> = async {
        let out_rel = out_rel?;
        if refs.is_empty() || refs.len() > 6 {
            return Err("flux coloring needs 1..=6 reference paths".into());
        }
        let raw = open_raw(&bg_path)?;
        let mut reference_paths = Vec::new();
        for r in &refs {
            reference_paths.push(resolve_engine_rel(r)?);
        }
        // Board = the single reference when there is one; otherwise the
        // engine composes the several profiles into ONE board first (the
        // model consumes two images, never N).
        let board_rel = if reference_paths.len() == 1 {
            refs[0].clone()
        } else {
            let board_path = out_rel.with_file_name("board.png");
            let rel = board_path
                .strip_prefix(root())
                .map_err(|_| "board path escaped the engine root".to_string())?
                .to_string_lossy()
                .replace('\\', "/");
            let rel = format!("files/{}", rel.trim_start_matches('/'));
            let items: Vec<Value> = refs
                .iter()
                .map(|p| json!({"path": p}))
                .collect();
            compose_board(&items, &[], &rel).map_err(|e| format!("board compose: {e}"))?;
            rel
        };

        // One sd.cpp context at a time: hand back anything the diffusion
        // inpainters might still hold before the coloring context loads.
        for id in [
            crate::settings::Inpainter::QwenEdit,
            crate::settings::Inpainter::Flux2Klein,
            crate::settings::Inpainter::Flux3Klein,
        ] {
            models.get_inpainter(id).release_weights().await;
        }

        let cfg = crate::settings::ColorizationSettings {
            colorizer: Some(crate::settings::Colorizer::Flux2Klein),
            size: cmd.get("size").and_then(Value::as_u64).map(|v| v as u32),
            keep_ink: cmd.get("keep_ink").and_then(Value::as_bool),
            use_reference: Some(false),
            lora_weight: cmd.get("lora_weight").and_then(Value::as_f64),
            steps: cmd.get("steps").and_then(Value::as_u64).map(|v| v as u32),
            cfg: cmd.get("cfg").and_then(Value::as_f64),
            seed: Some(seed),
            panels: cmd.get("panels").and_then(Value::as_bool),
            chain_ref: cmd.get("chain_ref").and_then(Value::as_bool),
            reference_paths: vec![board_rel.clone()],
            prompt: Some(prompt.clone()),
        };
        let board = open_raw(&resolve_engine_rel(&board_rel)?)?;
        let ip: crate::execute::ImageProcessor =
            std::sync::Arc::new(interface_image::CpuImageProcessor::default());
        let started = std::time::Instant::now();
        let out = models
            .flux_colorize(
                &raw,
                &cfg,
                &board,
                &crate::settings::DetectorSettings::default(),
                &ip,
                |n, total| {
                    emit(&json!({
                        "type": "colorize_progress",
                        "job_id": job_id, "page": page,
                        "current": n, "total": total,
                    }));
                },
            )
            .await
            .map_err(|e| format!("colorize: {e}"))?;
        // Hand the multi-GB context back before returning to the editor.
        models.get_colorizer(crate::settings::Colorizer::Flux2Klein).unload().await;
        let img = image::RgbImage::from_raw(out.width as u32, out.height as u32, out.data)
            .ok_or("output buffer")?;
        let mut buf = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut buf, image::ImageFormat::Png)
            .map_err(|e| format!("encode: {e}"))?;
        if let Some(parent) = out_rel.parent() {
            let _ = tokio::fs::create_dir_all(parent).await;
        }
        tokio::fs::write(&out_rel, buf.into_inner())
            .await
            .map_err(|e| format!("save: {e}"))?;
        Ok(json!({
            "out": out_rel,
            "seed": seed,
            "prompt": prompt,
            "elapsed_ms": started.elapsed().as_millis() as u64,
        }))
    }
    .await;

    // Belt for the error path too: never leave the context held.
    models.get_colorizer(crate::settings::Colorizer::Flux2Klein).unload().await;

    match result {
        Ok(extra) => {
            info!("flux colorize_page done: {job_id} page={page}");
            let mut obj = serde_json::Map::new();
            obj.insert("type".into(), json!("colorize_page_done"));
            obj.insert("job_id".into(), json!(job_id));
            obj.insert("page".into(), json!(page));
            obj.insert("status".into(), json!("colored"));
            for (k, v) in extra.as_object().expect("object") {
                obj.insert(k.clone(), v.clone());
            }
            emit(&Value::Object(obj));
        }
        Err(e) => {
            warn!("flux colorize_page failed: {job_id} page={page}: {e}");
            emit(&json!({
                "type": "colorize_page_error", "job_id": job_id, "page": page, "error": e,
            }));
        }
    }
    emit_status_idle();
}

fn parse_hex_color(s: &str) -> Option<(u8, u8, u8)> {
    let s = s.trim().trim_start_matches('#');
    if s.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&s[0..2], 16).ok()?;
    let g = u8::from_str_radix(&s[2..4], 16).ok()?;
    let b = u8::from_str_radix(&s[4..6], 16).ok()?;
    Some((r, g, b))
}

fn emit_progress(job_id: &str, stage: &str) {
    state_mut(|st| {
        if let Some(job) = st.active_jobs.first_mut() {
            job["stage"] = json!(stage);
        }
    });
    emit(&json!({
        "type": "manga_translation_progress",
        "job_id": job_id,
        "stage": stage,
        "current": 1,
        "total": 0,
        "detail": stage,
    }));
}

pub(crate) fn root() -> PathBuf {
    std::env::var("ENGINE_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::current_dir().unwrap_or_default())
        .canonicalize()
        .unwrap_or_default()
}

/// --- editor stage runner (stage_page) -------------------------------------
/// Re-runs a SUBSET of the pipeline on an already-processed page, in place:
/// artifacts (blocks JSON / backgrounds PNG / originals) are read from the
/// job's results dir, the selected stages run in pipeline order, and the
/// artifacts are written back. Lets the editor redo detection without a
/// full retry, re-OCR after box edits, translate edited source text, or
/// re-inpaint after boxes moved — per page or per selected stage only.
fn quad_pts_f(quad: &[interface_detector::textlines::MyPoint; 4]) -> [(f64, f64); 4] {
    [
        (quad[0].x as f64, quad[0].y as f64),
        (quad[1].x as f64, quad[1].y as f64),
        (quad[2].x as f64, quad[2].y as f64),
        (quad[3].x as f64, quad[3].y as f64),
    ]
}

fn block_quads_f(b: &textline_merge::TextBlock) -> Vec<[(f64, f64); 4]> {
    b.lines.iter().map(quad_pts_f).collect()
}

fn in_quad(q: &[(f64, f64); 4], x: f64, y: f64) -> bool {
    // convex quad containment: consistent cross-product signs on every edge
    let mut pos = false;
    let mut neg = false;
    for i in 0..4 {
        let (ax, ay) = q[i];
        let (bx, by) = q[(i + 1) % 4];
        let c = (bx - ax) * (y - ay) - (by - ay) * (x - ax);
        if c > 0.0 {
            pos = true;
        } else if c < 0.0 {
            neg = true;
        }
        if pos && neg {
            return false;
        }
    }
    true
}

fn block_center(b: &textline_merge::TextBlock) -> (f64, f64) {
    let (mut sx, mut sy, mut n) = (0.0f64, 0.0f64, 0.0f64);
    for q in &b.lines {
        for p in q {
            sx += p.x as f64;
            sy += p.y as f64;
            n += 1.0;
        }
    }
    if n == 0.0 {
        (0.0, 0.0)
    } else {
        (sx / n, sy / n)
    }
}

fn block_contains(b: &textline_merge::TextBlock, x: f64, y: f64) -> bool {
    block_quads_f(b).iter().any(|q| in_quad(q, x, y))
}

fn block_bbox_i(b: &textline_merge::TextBlock) -> (i64, i64, i64, i64) {
    let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
    for q in &b.lines {
        for p in q {
            x0 = x0.min(p.x);
            y0 = y0.min(p.y);
            x1 = x1.max(p.x);
            y1 = y1.max(p.y);
        }
    }
    (x0, y0, x1, y1)
}

/// Rasterize one block's line quads (slightly inflated) into the mask.
fn fill_one_block_mask(
    mdata: &mut [u8],
    w: u32,
    h: u32,
    b: &textline_merge::TextBlock,
) -> usize {
    let mut painted = 0usize;
    for quad in &b.lines {
        let q = quad_pts_f(quad);
        // inflate ~10% around the quad center so glyph edges/descenders
        // are inside the mask (the pipeline mask was dilated the same way)
        let cx = (q[0].0 + q[1].0 + q[2].0 + q[3].0) / 4.0;
        let cy = (q[0].1 + q[1].1 + q[2].1 + q[3].1) / 4.0;
        let q: [(f64, f64); 4] = [
            (cx + (q[0].0 - cx) * 1.1, cy + (q[1].1 - cy) * 1.1),
            (cx + (q[1].0 - cx) * 1.1, cy + (q[1].1 - cy) * 1.1),
            (cx + (q[2].0 - cx) * 1.1, cy + (q[2].1 - cy) * 1.1),
            (cx + (q[3].0 - cx) * 1.1, cy + (q[3].1 - cy) * 1.1),
        ];
        let x0 = q.iter().map(|p| p.0).fold(f64::INFINITY, f64::min).max(0.0) as u32;
        let y0 = q.iter().map(|p| p.1).fold(f64::INFINITY, f64::min).max(0.0) as u32;
        let x1 = q.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max).min(w as f64 - 1.0) as u32;
        let y1 = q.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max).min(h as f64 - 1.0) as u32;
        for y in y0..=y1 {
            for x in x0..=x1 {
                if in_quad(&q, x as f64 + 0.5, y as f64 + 0.5) {
                    mdata[(y * w + x) as usize] = 255;
                }
            }
        }
        painted += 1;
    }
    painted
}

/// Count mask pixels landing inside a block's (un-inflated) line quads.
/// Used to detect blocks the detector mask does not cover at all (detector
/// miss, or a box the user added/moved in the editor) so those — and only
/// those — fall back to quad rasterization.
/// Drop small mask components that sit far from EVERY detected text quad.
/// The detector's prob map occasionally fires on non-text structure (observed:
/// the protrusion where one balloon's edge pokes into the gap between two
/// balloons); after the 3px grow such a blob straddles thin balloon outlines
/// and LaMa paints the lines out instead of continuing them. Glyph components
/// always overlap or nearly overlap the quad OCR built from them, so
/// requiring bbox proximity to some line quad (default margin 2px — page-06
/// balloon-outline strips sat 4px off their quads at page resolution) plus a
/// small size cap (a missed REAL text region is bigger than the cap) filters
/// the strays without erasing genuinely missed lettering.
/// SUIREN_MASK_FP=0 disables; SUIREN_FP_MARGIN=N overrides the margin.
fn filter_stray_mask_components(
    mdata: &mut [u8],
    w: u32,
    h: u32,
    blocks: &[textline_merge::TextBlock],
) -> (usize, usize) {
    if std::env::var("SUIREN_MASK_FP").map(|v| v == "0").unwrap_or(false) {
        return (0, 0);
    }
    let margin: f64 = std::env::var("SUIREN_FP_MARGIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2.0);
    // axis-aligned rects of every OCR/detect line quad, inflated by margin
    let mut rects: Vec<(f64, f64, f64, f64)> = Vec::new();
    for b in blocks {
        for quad in &b.lines {
            let q = quad_pts_f(quad);
            let x0 = q.iter().map(|p| p.0).fold(f64::INFINITY, f64::min) - margin;
            let y0 = q.iter().map(|p| p.1).fold(f64::INFINITY, f64::min) - margin;
            let x1 = q.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max) + margin;
            let y1 = q.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max) + margin;
            rects.push((x0.max(0.0), y0.max(0.0), x1.min(w as f64 - 1.0), y1.min(h as f64 - 1.0)));
        }
    }
    let wi = w as usize;
    let mut seen = vec![false; wi * h as usize];
    let mut stack: Vec<u32> = Vec::new();
    let (mut dropped_n, mut dropped_px) = (0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            let idx = y as usize * wi + x as usize;
            if mdata[idx] == 0 || seen[idx] {
                continue;
            }
            // flood-fill this component (4-connected), collecting bbox+area
            seen[idx] = true;
            stack.clear();
            stack.push(idx as u32);
            let (mut x0, mut y0, mut x1, mut y1) = (x, y, x, y);
            let mut area = 0usize;
            let mut comp: Vec<u32> = Vec::new();
            while let Some(i) = stack.pop() {
                comp.push(i);
                area += 1;
                let cy = i / wi as u32;
                let cx = i % wi as u32;
                x0 = x0.min(cx);
                y0 = y0.min(cy);
                x1 = x1.max(cx);
                y1 = y1.max(cy);
                if cx > 0 {
                    let n = i - 1;
                    if mdata[n as usize] != 0 && !seen[n as usize] {
                        seen[n as usize] = true;
                        stack.push(n);
                    }
                }
                if cx + 1 < w {
                    let n = i + 1;
                    if mdata[n as usize] != 0 && !seen[n as usize] {
                        seen[n as usize] = true;
                        stack.push(n);
                    }
                }
                if cy > 0 {
                    let n = i - wi as u32;
                    if mdata[n as usize] != 0 && !seen[n as usize] {
                        seen[n as usize] = true;
                        stack.push(n);
                    }
                }
                if cy + 1 < h {
                    let n = i + wi as u32;
                    if mdata[n as usize] != 0 && !seen[n as usize] {
                        seen[n as usize] = true;
                        stack.push(n);
                    }
                }
            }
            let near = rects.iter().any(|(rx0, ry0, rx1, ry1)| {
                x0 as f64 <= *rx1 && x1 as f64 >= *rx0 && y0 as f64 <= *ry1 && y1 as f64 >= *ry0
            });
            let small = area <= 4000 && x1 - x0 <= 150 && y1 - y0 <= 150;
            if !near && small {
                dropped_n += 1;
                dropped_px += area;
                for i in comp {
                    mdata[i as usize] = 0;
                }
            }
        }
    }
    (dropped_n, dropped_px)
}

fn block_quad_coverage(mdata: &[u8], w: u32, h: u32, b: &textline_merge::TextBlock) -> usize {
    let mut n = 0usize;
    for quad in &b.lines {
        let q = quad_pts_f(quad);
        let x0 = q.iter().map(|p| p.0).fold(f64::INFINITY, f64::min).max(0.0) as u32;
        let y0 = q.iter().map(|p| p.1).fold(f64::INFINITY, f64::min).max(0.0) as u32;
        let x1 = q.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max).min(w as f64 - 1.0).max(0.0) as u32;
        let y1 = q.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max).min(h as f64 - 1.0).max(0.0) as u32;
        for y in y0..=y1 {
            for x in x0..=x1 {
                if mdata[(y * w + x) as usize] != 0 && in_quad(&q, x as f64 + 0.5, y as f64 + 0.5) {
                    n += 1;
                }
            }
        }
    }
    n
}

/// Persist the detector's pixel-level text mask (prob map at page resolution)
/// as a grayscale PNG next to the blocks, so inpaint-only re-inks follow the
/// real glyphs instead of re-rasterizing OCR boxes.
fn save_text_mask(
    mask: &interface_image::Mask,
    dir: &std::path::Path,
    page: &str,
) -> Result<(), String> {
    let dir = dir.join("masks");
    std::fs::create_dir_all(&dir).map_err(|e| format!("mask dir: {e}"))?;
    let (w, h) = (mask.width as u32, mask.height as u32);
    let img = image::GrayImage::from_vec(w, h, mask.data.clone()).ok_or("mask shape")?;
    img.save(dir.join(format!("{page}.png"))).map_err(|e| format!("mask save: {e}"))
}

/// Load a persisted text mask, scaled to the page size, binarized.
fn load_page_mask(path: &std::path::Path, w: u32, h: u32) -> Option<Vec<u8>> {
    let img = image::open(path).ok()?.to_luma8();
    let img = if img.width() == w && img.height() == h {
        img
    } else {
        image::imageops::resize(&img, w, h, image::imageops::FilterType::Triangle)
    };
    Some(
        img.into_raw()
            .into_iter()
            .map(|v| if v > 127 { 255 } else { 0 })
            .collect(),
    )
}

/// Grow a binary page mask by `passes` 3x3 steps (Koharu lettering grow=3:
/// just enough for the anti-aliased stroke edge, no wide dilation that drags
/// balloon outlines and screentone into the repaint window).
fn grow_mask(mdata: &mut [u8], w: u32, h: u32, passes: u32) {
    for _ in 0..passes {
        let prev = mdata.to_vec();
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                if prev[idx] != 0 {
                    continue;
                }
                let y0 = y.saturating_sub(1);
                let y1 = (y + 1).min(h - 1);
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                'nb: for yy in y0..=y1 {
                    for xx in x0..=x1 {
                        if prev[(yy * w + xx) as usize] != 0 {
                            mdata[idx] = 255;
                            break 'nb;
                        }
                    }
                }
            }
        }
    }
}

/// Rasterize every block line quad (slightly inflated) into a page mask.
fn fill_block_mask(mdata: &mut [u8], w: u32, h: u32, blocks: &[textline_merge::TextBlock]) -> usize {
    let mut painted = 0usize;
    for b in blocks {
        painted += fill_one_block_mask(mdata, w, h, b);
    }
    painted
}

fn point_in_poly(x: f64, y: f64, poly: &[[f64; 2]]) -> bool {
    let mut c = false;
    let n = poly.len();
    for i in 0..n {
        let [x1, y1] = poly[i];
        let [x2, y2] = poly[(i + 1) % n];
        if (y1 > y) != (y2 > y) && x < (x2 - x1) * (y - y1) / (y2 - y1) + x1 {
            c = !c;
        }
    }
    c
}

fn dist_to_outline(x: f64, y: f64, poly: &[[f64; 2]]) -> f64 {
    let mut best = f64::MAX;
    let n = poly.len();
    for i in 0..n {
        let [x1, y1] = poly[i];
        let [x2, y2] = poly[(i + 1) % n];
        let (dx, dy) = (x2 - x1, y2 - y1);
        let l2 = dx * dx + dy * dy;
        let t = if l2 == 0.0 {
            0.0
        } else {
            (((x - x1) * dx + (y - y1) * dy) / l2).clamp(0.0, 1.0)
        };
        let d = ((x - (x1 + t * dx)).powi(2) + (y - (y1 + t * dy)).powi(2)).sqrt();
        if d < best {
            best = d;
        }
    }
    best
}

/// Ink backstop for inpaint: build a page mask of lettering-like ink the
/// detector pixel mask missed — DARK pixels with a BRIGHT local surround
/// (box-mean over r=12), strictly INSIDE a balloon interior and >=12px from
/// its outline. Catches handwritten SFX columns, thin kana strokes, connector
/// bars and anti-aliased edges that RF-DETR's prob map under-covers, which
/// otherwise survive inpainting as faint ghost smudges (the mask, not the
/// model, is the root cause: LaMa only repaints what is masked). The result
/// is grown separately and ORed onto the main mask, so stray-filter/grow/
/// quad-fallback semantics stay untouched. Per-balloon area guard (25%): a
/// balloon crossed by art (chibi bodies) is never half-erased.
/// Disable with SUIREN_INK_FILL=0.
fn balloon_ink_mask(w: u32, h: u32, luma: &image::GrayImage, blocks: &[textline_merge::TextBlock]) -> Vec<u8> {
    let (w, h) = (w as usize, h as usize);
    // summed-area table for the bright-surround test
    let stride = w + 1;
    let mut sat = vec![0u64; stride * (h + 1)];
    for y in 0..h {
        for x in 0..w {
            sat[(y + 1) * stride + (x + 1)] = sat[y * stride + (x + 1)]
                + sat[(y + 1) * stride + x]
                - sat[y * stride + x]
                + luma.get_pixel(x as u32, y as u32)[0] as u64;
        }
    }
    const R: usize = 12;
    let s = |x: usize, y: usize| sat[y * stride + x];
    let box_mean = |cx: usize, cy: usize| -> f64 {
        let x0 = cx.saturating_sub(R);
        let y0 = cy.saturating_sub(R);
        let x1 = (cx + R + 1).min(w);
        let y1 = (cy + R + 1).min(h);
        let area = ((x1 - x0) * (y1 - y0)) as f64;
        (s(x1, y1) + s(x0, y0) - s(x1, y0) - s(x0, y1)) as f64 / area
    };
    let mut out = vec![0u8; w * h];
    for blk in blocks {
        let poly = match &blk.bubble_polygon {
            Some(p) if p.len() >= 3 => p,
            _ => continue,
        };
        let minx = poly.iter().map(|p| p[0]).fold(f64::MAX, f64::min).max(0.0) as usize;
        let maxx = poly.iter().map(|p| p[0]).fold(f64::MIN, f64::max).min(w as f64 - 1.0) as usize;
        let miny = poly.iter().map(|p| p[1]).fold(f64::MAX, f64::min).max(0.0) as usize;
        let maxy = poly.iter().map(|p| p[1]).fold(f64::MIN, f64::max).min(h as f64 - 1.0) as usize;
        let mut cand: Vec<usize> = Vec::new();
        for y in miny..=maxy {
            for x in minx..=maxx {
                if luma.get_pixel(x as u32, y as u32)[0] >= 120 {
                    continue;
                }
                if box_mean(x, y) <= 165.0 {
                    continue;
                }
                let (fx, fy) = (x as f64, y as f64);
                if !point_in_poly(fx, fy, poly) || dist_to_outline(fx, fy, poly) < 12.0 {
                    continue;
                }
                cand.push(y * w + x);
            }
        }
        let area = ((maxx - minx + 1) * (maxy - miny + 1)) as f64;
        if cand.len() as f64 > 0.25 * area {
            continue; // balloon crossed by art — do not touch
        }
        for idx in cand {
            out[idx] = 255;
        }
    }
    out
}

async fn run_stage_page(models: &mut Models, cmd: &Value) {
    let job_id = cmd["job_id"].as_str().unwrap_or("").to_string();
    let page = cmd["page"].as_str().unwrap_or("").to_string();
    let page_ok = !page.is_empty()
        && page != "."
        && page != ".."
        && page.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'));
    let bad = |e: String| {
        emit(&json!({
            "type": "manga_stage_error", "job_id": job_id, "page": page, "error": e,
        }));
        emit_status_idle();
    };
    if job_id.is_empty() || !page_ok {
        bad("bad job_id or page name".into());
        return;
    }
    // User stop pending? Consume it and skip this page entirely (the web
    // loop breaks on the first error, so one-shot is enough).
    if local_llama::take_abort() {
        bad("aborted by user".into());
        return;
    }
    let wanted: Vec<String> = cmd
        .get("stages")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_lowercase)).collect())
        .unwrap_or_default();
    const VALID: [&str; 5] = ["detect", "ocr", "translate", "inpaint", "render"];
    if wanted.is_empty() || wanted.iter().any(|s| !VALID.contains(&s.as_str())) {
        bad("stages must be a subset of [detect, ocr, translate, inpaint, render]".into());
        return;
    }
    let has = |s: &str| wanted.iter().any(|v| v == s);
    info!("stage_page job start: {job_id} page={page} stages={wanted:?}");
    emit_status_busy(&job_id, "stage", &page, "stage");

    let result: Result<(), String> = async {
        let settings = build_settings(cmd)?;
        let results_root = root().join("files").join("results").join(&job_id);
        let mut out_dir = results_root.join("translated");
        if !out_dir.join("backgrounds").join(format!("{page}.png")).is_file() {
            out_dir = results_root.clone();
        }
        // Writes stay in the probed layout (masks/routes beside it), but the
        // two inputs resolve independently: a colour/pre-snapshot background
        // under translated/ must not strand blocks that live at the job root —
        // an empty block list silently SKIPS the translate stage.
        let (bg_path, blocks_path) = page_inputs(&results_root, &page);
        let orig_path = [
            results_root.join("translated").join("originals"),
            results_root.join("originals"),
            root().join("files").join("uploads").join(&job_id).join("extracted"),
        ]
        .into_iter()
        .flat_map(|dir| {
            let page = page.clone();
            [".png", ".webp", ".jpg", ".jpeg", ".bmp"]
                .into_iter()
                .map(move |ext| dir.join(format!("{page}{ext}")))
        })
        .find(|p| p.is_file());
        if !blocks_path.is_file() && !bg_path.is_file() && orig_path.is_none() {
            return Err(format!("no page artifacts found for page {page} (job {job_id})"));
        }
        let mut blocks: Vec<textline_merge::TextBlock> = match tokio::fs::read(&blocks_path).await {
            Ok(bytes) => serde_json::from_slice(&bytes).map_err(|e| format!("blocks json: {e}"))?,
            Err(_) => Vec::new(),
        };
        let save_blocks = |blocks: &[textline_merge::TextBlock]| -> Result<(), String> {
            if let Some(dir) = blocks_path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            std::fs::write(&blocks_path, serde_json::to_vec(blocks).map_err(|e| e.to_string())?)
                .map_err(|e| format!("save blocks: {e}"))
        };

        // Base image for detect/ocr: ALWAYS the original scan. The inpainted
        // background has no source text left to find — bg-first made
        // "detect → inpaint → OCR" a dead end (OCR read the erased page and
        // found nothing), and on finished pages it would OCR the rendered
        // translated lettering instead of the source. The background stays
        // the inpaint stage's own base/output; original is required, with bg
        // only as fallback for legacy jobs lacking a seeded original.
        let base_src = match orig_path.as_ref() {
            Some(p) if p.is_file() => p.clone(),
            _ => {
                if bg_path.is_file() {
                    bg_path.clone()
                } else {
                    orig_path.clone().ok_or("no base image for page")?
                }
            }
        };
        let ip: crate::execute::ImageProcessor =
            std::sync::Arc::new(interface_image::CpuImageProcessor::default());

        // Symmetric to the translate stage's eviction: a resident GGUF
        // translator (up to ~5.5 GB on 8 GB cards) leaves no room for the
        // TRT detector/OCR sessions to reload — detect/ocr then OOM or
        // crawl. Evict llama only when this run actually (re)loads those
        // sessions; the translate stage reloads llama with full offload
        // when it runs.
        let keep_warm_global = std::env::var("SUIREN_KEEP_WARM")
            .map(|v| v == "1" || v == "always")
            .unwrap_or(false);
        // Koharu-style: an inpaint run on a page with no boxes carries its
        // own detection — "Inpaint" alone on a fresh project erases the
        // source text instead of skipping (text-less pages still skip later).
        let auto_detect = has("inpaint") && blocks.is_empty();
        if (has("detect") || has("ocr") || has("inpaint") || auto_detect)
            && local_llama::is_loaded()
            && !keep_warm_global
        {
            local_llama::release();
        }
        if has("detect") || auto_detect {
            let full = image::load_from_memory(
                &tokio::fs::read(&base_src).await.map_err(|e| format!("read base: {e}"))?,
            )
            .map_err(|e| format!("open base: {e}"))?;
            let (img, alpha) = interface_image::RawImage::rgba(full);
            let _ = alpha;
            let det = models
                .run_detector(&img, &settings.detector, &ip)
                .await
                .map_err(|e| format!("detect: {e}"))?;
            // Persist the detector's pixel-level text mask right away — the
            // inpaint stage inks the real glyphs from this file instead of
            // re-rasterizing OCR boxes.
            if let Err(e) = save_text_mask(&det.mask, &out_dir, &page) {
                warn!("stage detect: text mask save: {e}");
            }
            let old = std::mem::take(&mut blocks);
            let mut fresh: Vec<textline_merge::TextBlock> = Vec::new();
            for q in det.textlines {
                let pts = q.pts();
                if pts.len() != 4 {
                    continue;
                }
                let quad = [pts[0], pts[1], pts[2], pts[3]];
                let mut b = textline_merge::TextBlock::review_stub(quad, q.score());
                let (cx, cy) = block_center(&b);
                // carry human text/translations/styles into the new box
                if let Some(o) = old.iter().find(|o| block_contains(o, cx, cy)) {
                    b.text = o.text.clone();
                    b.source_text = o.source_text.clone();
                    b.translations = o.translations.clone();
                    // Review-stub default is skip_translate=true; a box the
                    // user (or a previous OCR pass) already cleared for
                    // translation must stay translated-in-eligible, or a
                    // translate-only rerun silently drops every carried box.
                    b.skip_translate = o.skip_translate;
                    b.font_size = o.font_size;
                    b.fixed_size = o.fixed_size;
                    b.angle = o.angle;
                    b.skew_x = o.skew_x;
                    b.onomatopoeia = o.onomatopoeia;
                    b.fg_color = o.fg_color.clone();
                    b.bg_color = o.bg_color.clone();
                    b.bubble_polygon = o.bubble_polygon.clone();
                }
                fresh.push(b);
            }
            // keep manually added boxes that no new detection covers
            for o in old {
                let (cx, cy) = block_center(&o);
                if !fresh.iter().any(|n| block_contains(n, cx, cy)) {
                    fresh.push(o);
                }
            }
            blocks = fresh;
            // Fresh detection owns the bubble outlines: assign from the
            // detector's bubble segmentation (RF-DETR bubble class) rather
            // than carrying stale polygons over from a previous run.
            crate::execute::bubbles::assign_detected_bubbles(
                &mut blocks,
                det.bubbles.as_ref(),
                &det.bubble_instances,
            );
            save_blocks(&blocks)?;
            emit(&json!({"type": "manga_stage_progress", "job_id": job_id, "page": page, "stage": "detect", "blocks": blocks.len()}));
            // Stage-boundary GPU orchestration: the detector session stays
            // RESIDENT now — measured reload on the next stage press was
            // 3-8 s (ORT re-creating TRT CUDA contexts), while detector +
            // OCR + LaMa coexist on 8 GB cards (~6 GB total). Only the
            // 7B translator forces eviction, done by the translate stage
            // before its load. SUIREN_STAGE_UNLOAD=1 restores the old
            // per-stage eviction for memory-starved cards.
            if base_util::onnx::stage_unload_forced() {
                models.get_detector(settings.detector.detector).unload().await;
            }
        }

        if has("ocr") {
            let full = image::load_from_memory(
                &tokio::fs::read(&base_src).await.map_err(|e| format!("read base: {e}"))?,
            )
            .map_err(|e| format!("open base: {e}"))?;
            let (img, alpha) = interface_image::RawImage::rgba(full);
            let _ = alpha;
            let mut done = 0usize;
            for b in blocks.iter_mut() {
                let (x0, y0, x1, y1) = block_bbox_i(b);
                let (w, h) = (x1 - x0, y1 - y0);
                if w < 8 || h < 8 {
                    continue;
                }
                let quad = interface_detector::textlines::Quadrilateral::from_rect(x0, y0, w, h, 1.0, h > w);
                let areas = vec![std::sync::Arc::new(parking_lot::Mutex::new(quad))];
                let lines = models
                    .run_ocr(&img, &areas, &settings.ocr, &None, &ip)
                    .await
                    .map_err(|e| format!("ocr: {e}"))?;
                let joined: Vec<String> =
                    lines.iter().map(|l| l.text.trim().to_string()).filter(|t| !t.is_empty()).collect();
                if joined.is_empty() {
                    continue;
                }
                let src = joined.join(if h > w { "\n" } else { " " });
                if b.source_text.is_none() {
                    b.source_text = Some(b.text.clone());
                }
                // the scan's new text replaces the source; the drawn text is
                // only reset when there is no translation to keep
                if b.translations.is_empty() {
                    b.text = src.clone();
                }
                b.source_text = Some(src);
                // Stage-panel detect creates boxes as review stubs
                // (skip_translate=true); freshly OCR'd text IS machine
                // translatable, so clear the flag or the translate stage's
                // !skip_translate filter silently drops every block.
                b.skip_translate = false;
                done += 1;
            }
            save_blocks(&blocks)?;
            emit(&json!({"type": "manga_stage_progress", "job_id": job_id, "page": page, "stage": "ocr", "blocks": done}));
            // Stay resident like the detector (see detect note above);
            // SUIREN_STAGE_UNLOAD=1 restores per-stage eviction.
            if base_util::onnx::stage_unload_forced() {
                models.get_ocr(settings.ocr.ocr).unload().await;
            }
        }

        // Koharu pipeline order: detect → ocr → inpaint → translate.
        // Erasing happens before translating; a text-less page skips the
        // inpaint/translate stages instead of failing, so one cover page
        // never aborts a project-wide stage run.
        if has("inpaint") {
            if local_llama::aborted() {
                return Err("aborted by user".into());
            }
            let base = if bg_path.is_file() { bg_path.clone() } else { orig_path.clone().ok_or("inpaint: no base image")? };
            let bg_img = image::open(&base).map_err(|e| format!("open background: {e}"))?;
            let (w, h) = (bg_img.width(), bg_img.height());
            let mut mdata = vec![0u8; (w as usize) * (h as usize)];
            // Mask priority: the detector's pixel-level text mask (follows
            // actual glyph shapes; prob map persisted at detect time, grown
            // 3px like the pipeline's Koharu policy) > OCR quad
            // rasterization (legacy box behavior; only when no mask file
            // exists yet, or per-block when the detector covers none of the
            // block — e.g. a box the user added or moved in the editor).
            let mask_png = out_dir.join("masks").join(format!("{page}.png"));
            let mask_src = match load_page_mask(&mask_png, w, h) {
                Some(mut m) => {
                    let (dn, dpx) = filter_stray_mask_components(&mut m, w, h, blocks.as_slice());
                    if dn > 0 {
                        info!("stage inpaint: dropped {dn} stray mask component(s) ({dpx} px) far from any text quad");
                    }
                    let grow = std::env::var("SUIREN_MASK_GROW")
                        .ok()
                        .and_then(|v| v.parse::<u32>().ok())
                        .unwrap_or(6);
                    grow_mask(&mut m, w, h, grow);
                    let mut missed = 0usize;
                    for b in blocks.iter() {
                        if block_quad_coverage(&m, w, h, b) == 0 {
                            fill_one_block_mask(&mut m, w, h, b);
                            missed += 1;
                        }
                    }
                    if missed > 0 {
                        info!("stage inpaint: detector mask covers none of {missed} block(s) — quads rasterized as fallback");
                    }
                    // Ink backstop: the detector prob map under-covers thin
                    // handwritten strokes (connector bars, kana tails, AA
                    // edges) which then survive inpainting as ghost smudges
                    // — LaMa only repaints masked px. Additive only: ink is
                    // found on the base page, grown separately, ORed in.
                    if std::env::var("SUIREN_INK_FILL").map(|v| v != "0").unwrap_or(true) {
                        let ink_luma = bg_img.to_luma8();
                        let mut ink = balloon_ink_mask(w, h, &ink_luma, blocks.as_slice());
                        grow_mask(&mut ink, w, h, grow);
                        let mut added = 0usize;
                        for (idx, v) in ink.iter().enumerate() {
                            if *v != 0 && m[idx] == 0 {
                                m[idx] = 255;
                                added += 1;
                            }
                        }
                        if added > 0 {
                            info!("stage inpaint: ink backstop added {added} lettering-like px inside balloons");
                        }
                    }
                    mdata = m;
                    "detector mask"
                }
                None => {
                    fill_block_mask(&mut mdata, w, h, &blocks);
                    "ocr quads"
                }
            };
            if mdata.iter().all(|v| *v == 0) {
                // Pages without any text (covers, splash art) have nothing to
                // erase: skip the stage and continue the run (this used to be
                // an error that killed every later page).
                emit(&json!({"type": "manga_stage_progress", "job_id": job_id, "page": page, "stage": "inpaint", "skipped": true}));
            } else {
                let npx = mdata.iter().filter(|v| **v != 0).count();
                info!("stage inpaint: {npx} mask px ({mask_src}) for page {page} of job {job_id}");
                let mask = interface_image::Mask { width: w as u16, height: h as u16, data: mdata };
                let rgb = bg_img.to_rgb8();
                let raw = interface_image::RawImage {
                    data: rgb.into_raw(),
                    width: w as u16,
                    height: h as u16,
                    channels: 3,
                };
                // explicit editor model wins (fillModel + prompt from the panel);
                // otherwise the job's stored inpainter config is used
                let cfg = match cmd.get("inpaint_model").and_then(|v| v.as_str()) {
                    Some(m) => crate::settings::InpainterSettings {
                        inpainting_size: 2048,
                        inpainter: match m {
                            "auto" => crate::settings::Inpainter::Auto,
                            "lama_large" => crate::settings::Inpainter::LamaLarge,
                            "lama_mpe" => crate::settings::Inpainter::LamaMpe,
                            "qwen_edit" | "qwen_edit_uncensored" => crate::settings::Inpainter::QwenEdit,
                            "flux2_klein" => crate::settings::Inpainter::Flux2Klein,
                            "flux3_klein" => crate::settings::Inpainter::Flux3Klein,
                            _ => crate::settings::Inpainter::LamaAot,
                        },
                        prompt: cmd["prompt"]
                            .as_str()
                            .map(str::to_string)
                            .filter(|s| !s.trim().is_empty()),
                        variant: (m == "qwen_edit_uncensored").then(|| "uncensored".to_string()),
                        // LaMa-family picks get the same cascade the pipeline
                        // runs: flat/gradient regions resolve without the
                        // model and the model works in native-scale windows.
                        // Only diffusion picks stay bypass-everything (the
                        // user opted into the generative model for the whole
                        // mask, and the sidecar costs minutes per call).
                        windowed_inpaint: !matches!(
                            m,
                            "qwen_edit" | "qwen_edit_uncensored" | "flux2_klein" | "flux3_klein"
                        ),
                        tiered_cleanup: !matches!(
                            m,
                            "qwen_edit" | "qwen_edit_uncensored" | "flux2_klein" | "flux3_klein"
                        ),
                        ..Default::default()
                    },
                    None => settings.inpainter,
                };
                // Keep-warm truce: only drop the hot TRT detector (~2.7 GB) +
                // OCR arena when the inpainter is actually big — LaMa Large /
                // diffusion OOM alongside them on 8 GB cards (bedcf08). Small
                // LaMa variants coexist, so the next detect/OCR run pays zero
                // reload (Koharu keeps everything resident for that speed).
                // SUIREN_TRUCE=1 forces the old always-unload behaviour;
                // SUIREN_KEEP_WARM=1 never unloads (≥12 GB cards).
                let big = matches!(
                    cfg.inpainter,
                    crate::settings::Inpainter::LamaLarge
                        | crate::settings::Inpainter::QwenEdit
                        | crate::settings::Inpainter::Flux2Klein
                        | crate::settings::Inpainter::Flux3Klein
                );
                let warm = std::env::var("SUIREN_KEEP_WARM")
                    .map(|v| v == "1" || v == "always")
                    .unwrap_or(false)
                    || !base_util::onnx::small_gpu();
                let truce = std::env::var("SUIREN_TRUCE")
                    .map(|v| v == "1" || v == "always")
                    .unwrap_or(false);
                if !warm && (big || truce) {
                    models.get_detector(settings.detector.detector).unload().await;
                    models.get_ocr(settings.ocr.ocr).unload().await;
                }
                let (out, _, route) = models
                    .run_inpainter(&raw, mask.clone(), mask, &cfg, &ip, &[], &[])
                    .await
                    .map_err(|e| format!("inpaint: {e}"))?;
                // P5: persist the route report per page so the editor can draw
                // the routing overlay (region boxes + chosen strategy) from the
                // service passthrough GET /routes/<page>. Best-effort: routing
                // must never fail a page because its diagnostic couldn't be saved.
                {
                    let routes_dir = out_dir.join("routes");
                    if std::fs::create_dir_all(&routes_dir).is_ok() {
                        let _ = std::fs::write(
                            routes_dir.join(format!("{page}.json")),
                            serde_json::to_vec(&route).unwrap_or_default(),
                        );
                    }
                    emit(&json!({
                        "type": "route_report",
                        "job_id": job_id,
                        "page": page,
                        "report": route,
                    }));
                }
                let img = image::RgbImage::from_raw(out.width as u32, out.height as u32, out.data)
                    .ok_or("output buffer")?;
                let mut buf = std::io::Cursor::new(Vec::new());
                image::DynamicImage::ImageRgb8(img)
                    .write_to(&mut buf, image::ImageFormat::Png)
                    .map_err(|e| format!("encode: {e}"))?;
                if let Some(dir) = bg_path.parent() {
                    let _ = tokio::fs::create_dir_all(dir).await;
                }
                tokio::fs::write(&bg_path, buf.into_inner()).await.map_err(|e| format!("save background: {e}"))?;
                emit(&json!({"type": "manga_stage_progress", "job_id": job_id, "page": page, "stage": "inpaint"}));
                // Evict the inpainter after the stage (LaMa ~2 GB) so the
                // translate stage's translator gets the full card.
                if base_util::onnx::small_gpu() {
                    // cfg.inpainter may be the virtual `Auto` id, which is never
                    // registered in the Inpainters map — resolve first or get() panics.
                    models
                        .get_inpainter(crate::execute::route::selector::resolve_model(
                            cfg.inpainter.clone(),
                        ))
                        .unload()
                        .await;
                }
            }
        }

        if has("translate") {
            if local_llama::aborted() {
                return Err("aborted by user".into());
            }
            if blocks.is_empty() {
                // Nothing was detected/OCR'd — a silent skip, not a
                // run-breaking error. Name the file we looked at: this is the
                // single most confusing silent no-op in the stage flow.
                warn!(
                    "stage_page {job_id} page={page}: translate skipped, no blocks loaded from {}",
                    blocks_path.display()
                );
                emit(&json!({"type": "manga_stage_progress", "job_id": job_id, "page": page, "stage": "translate", "skipped": true, "reason": "no text blocks on disk — run detect+ocr for this page first"}));
                return Ok(());
            }
            apply_custom_openai(models, cmd).await?;
            // Stage runs must mirror execute_page: the in-process GGUF
            // translator sizes its GPU offload from FREE VRAM, and ORT TRT
            // sessions (detector ~2.7 GB + Hayate OCR ~1.5-2 GB) never hand
            // their arenas back. With them resident the 7B decodes mostly
            // on CPU (~30 s/page — measured in profiling). Evict them before
            // the load; the next detect/ocr stage reloads transparently
            // (TRT engine cache ~2 s). Skipped when the translator is
            // already resident (fitted, stay warm) or SUIREN_KEEP_WARM=1.
            let warm = std::env::var("SUIREN_KEEP_WARM")
                .map(|v| v == "1" || v == "always")
                .unwrap_or(false);
            let uses_local_llama = match &settings.translator.target {
                crate::settings::Target::Single(list) => list
                    .as_slice()
                    .iter()
                    .any(|t| matches!(t.translator, crate::settings::Translator::LocalLlama)),
                _ => false,
            };
            if uses_local_llama && !warm && !local_llama::is_loaded() {
                models.get_detector(settings.detector.detector).unload().await;
                models.get_ocr(settings.ocr.ocr).unload().await;
                if let Some(up) = settings.upscaler.upscaler {
                    models.get_upscaler(up).unload().await;
                }
            }
            for b in blocks.iter_mut() {
                if b.source_text.is_none() {
                    b.source_text = Some(b.text.clone());
                }
                // Re-runs must not trip run_translator_list's empty-
                // translations assert; the stage panel replaces the previous
                // machine translation by design.
                b.translations.clear();
                // skip_translate=true only ever comes from engine review
                // stubs (detect placeholders, sub-threshold review gates) —
                // the editor has no toggle for it. A stub that has since
                // grown real text (carried over, OCR'd, or typed) must join
                // the translation run; only genuinely text-less placeholders
                // stay skipped, else a translate-only rerun silently
                // translates "some" blocks and strands the rest.
                if b.skip_translate && !b.text.trim().is_empty() {
                    b.skip_translate = false;
                }
            }
            blocks = models
                .run_translators(blocks, &settings.translator)
                .await
                .map_err(|e| format!("translate: {e}"))?;
            // surface the newest translation as the drawn text (same rule as
            // save_page_artifacts)
            for b in blocks.iter_mut() {
                if let Some(k) = b.translations.get("last_trans").cloned() {
                    if let Some(v) = b.translations.get(&k).cloned() {
                        if !v.trim().is_empty() {
                            b.text = v;
                        }
                    }
                }
            }
            // Koharu behavior: SFX left in Japanese script by the translator
            // are romanized, not kept in kana. Per-run policy from the
            // Tahap panel: auto|keep|off.
            {
                let mode = cmd
                    .get("sfx_mode")
                    .and_then(|v| v.as_str())
                    .unwrap_or("auto");
                crate::execute::sfx::romanize_untranslated_sfx(&mut blocks, mode);
            }
            save_blocks(&blocks)?;
            // Draw the page now: stage runs only saved blocks before, so
            // project-flow ZIP/CBZ exports contained no images at all.
            run_render_page(
                &json!({
                    "job_id": job_id,
                    "page": page,
                    "options": cmd.get("options").cloned().unwrap_or(Value::Null),
                }),
            )
            .await;
            emit(&json!({"type": "manga_stage_progress", "job_id": job_id, "page": page, "stage": "translate"}));
        }
        if has("render") {
            // Standalone re-render (font/lettering changes, or pages
            // translated before stage-render existed). Needs translated
            // blocks; silently skips pages that have none.
            let blocks_here = blocks_path.clone();
            if std::fs::File::open(&blocks_here).is_ok() {
                run_render_page(
                    &json!({
                        "job_id": job_id,
                        "page": page,
                        "options": cmd.get("options").cloned().unwrap_or(Value::Null),
                    }),
                )
                .await;
            }
            emit(&json!({"type": "manga_stage_progress", "job_id": job_id, "page": page, "stage": "render"}));
        }
        Ok(())
    }
    .await;

    match result {
        Ok(()) => {
            info!("stage_page done: {job_id} page={page} stages={wanted:?}");
            emit(&json!({"type": "manga_stage_result", "job_id": job_id, "page": page, "stages": wanted}));
        }
        Err(e) => {
            warn!("stage_page failed: {job_id} page={page}: {e}");
            emit(&json!({"type": "manga_stage_error", "job_id": job_id, "page": page, "error": e}));
        }
    }
    emit_status_idle();
}

const SUPPORTED_BACKENDS: [&str; 4] = ["offline", "google", "custom_openai", "local_llama"];

/// BYOK + self-heal: if the submit carries `custom_openai` overrides, rebuild
/// the translator with them; otherwise recreate from env when the instance is
/// missing (llama-server was not up at engine boot).
async fn apply_custom_openai(models: &mut Models, cmd: &Value) -> Result<(), String> {
    let c = cmd.get("custom_openai");
    let pick = |k: &str| {
        c.and_then(|v| v.get(k))
            .and_then(|v| v.as_str())
            .map(str::to_owned)
    };
    let (base, key, model) = (pick("api_base"), pick("api_key"), pick("model"));
    let explicit = base.is_some() || key.is_some() || model.is_some();
    if !explicit && models.has_translator(Translator::CustomOpenAi) {
        return Ok(());
    }
    // In-engine translator mode: the :8180 sidecar is intentionally absent,
    // and run_translator_item substitutes the loaded local_llama at fetch
    // time. Don't burn the retry budget on an endpoint that never exists.
    if !explicit && models.has_translator(Translator::LocalLlama) {
        return Ok(());
    }
    match retry_custom_openai(models, base, key, model).await {
        Ok(()) => {
            info!("custom_openai translator (re)initialised");
            Ok(())
        }
        Err(e) => {
            warn!("custom_openai translator init failed: {e}");
            // BYOK was explicitly requested: never silently fall back to the
            // local default — fail the job instead. Self-heal (no explicit
            // config) keeps the old translator and lets the job proceed.
            if explicit {
                Err(format!("custom_openai endpoint unreachable: {e}"))
            } else {
                Ok(())
            }
        }
    }
}

/// llama-server may still be loading its GGUF when a job is submitted
/// (seconds-to-a-minute after launch, and the settings toggles restart it
/// in-place). The /v1/models probe answers 503/refused during that window,
/// so one failed init means nothing — poll until the endpoint warms up.
async fn retry_custom_openai(
    models: &mut Models,
    base: Option<String>,
    key: Option<String>,
    model: Option<String>,
) -> Result<(), anyhow::Error> {
    let mut last = anyhow::anyhow!("custom_openai init never attempted");
    for attempt in 0..10u32 {
        match models
            .set_custom_openai(base.clone(), key.clone(), model.clone())
            .await
        {
            Ok(()) => return Ok(()),
            Err(e) => {
                if attempt == 0 {
                    info!("translator endpoint not ready yet: {e}; waiting for llama-server");
                }
                last = e;
                tokio::time::sleep(std::time::Duration::from_millis(2000)).await;
            }
        }
    }
    Err(last)
}

/// A running job pins its backend, so health/translator_status is truthful
/// without any client having sent set_translator.
fn mark_backend_active(backend: &str) {
    state_mut(|st| {
        if !st.loaded_backends.contains(&backend.to_string()) {
            st.loaded_backends.push(backend.to_string());
        }
        st.active_backend = Some(backend.to_string());
    });
}

// Mirrors engine.py build_config: every backend routes to Hy-MT3 via
// llama-server; DBNet 2048 + MangaOcr + LamaAot 1024 + FitText + Png render.
/// Boot prewarm: run the default detector once on a neutral dummy frame.
/// This builds/loads the TRT engine + CUDA arena at boot; on small cards
/// the detector is unloaded right after (VRAM neutral — the expensive
/// part, the on-disk engine cache, stays warm for the first real page).
async fn pre_warm(models: &mut Models) {
    let settings = match build_settings(&json!({})) {
        Ok(s) => s,
        Err(e) => {
            warn!("boot prewarm: settings failed: {e}");
            return;
        }
    };
    let frame = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
        256,
        256,
        image::Rgb([128, 128, 128]),
    ));
    let (img, _) = interface_image::RawImage::rgba(frame);
    let ip: crate::execute::ImageProcessor =
        std::sync::Arc::new(interface_image::CpuImageProcessor::default());
    // Two passes: the first builds/loads the engine, the second absorbs the
    // CUDA-context / execution-warmup cost that otherwise lands on the
    // user's first real page (observed: first detect 6.7 s vs ~2 s warm).
    let mut first: Result<(), String> = Ok(());
    for i in 0..2 {
        if let Err(e) = models.run_detector(&img, &settings.detector, &ip).await {
            if i == 0 {
                first = Err(format!("{e}"));
            }
        }
    }
    match first {
        Ok(_) => info!("boot prewarm: detector ready ({} warm)", format!("{:?}", settings.detector.detector)),
        Err(e) => warn!("boot prewarm: detector failed: {e}"),
    }
    if base_util::onnx::small_gpu() {
        models.get_detector(settings.detector.detector).unload().await;
    }
}

fn build_settings(cmd: &Value) -> Result<Settings, String> {
    let target = cmd
        .get("target_lang")
        .and_then(|v| v.as_str())
        .unwrap_or("en")
        .to_lowercase();
    if target.len() != 2 && !["en", "id"].contains(&target.as_str()) {
        // LanguageWrapper accepts 2-letter ISO codes; longer names rejected
        // like python's "Unsupported target language".
    }
    let backend = cmd.get("translator").and_then(|v| v.as_str()).unwrap_or("offline");
    if !SUPPORTED_BACKENDS.contains(&backend) {
        return Err(format!("Unsupported translator backend: {backend}"));
    }

    let src = cmd
        .get("source_lang")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_lowercase();
    let cjk = matches!(
        src.as_str(),
        "" | "ja" | "jp" | "japanese" | "zh" | "chs" | "cht" | "ko" | "kor" | "auto" | "all"
    );
    // Per-job OCR backend: an explicit "ocr" on the WS cmd (sent by the
    // upload form's OCR selector) always wins; otherwise pick by source
    // language — MangaOcr only works on CJK lettering and hallucinates
    // kana over Western/English text. Since 2026-12 the stack default for
    // EVERY source language is HayaiOCR (best on both scripts here).
    let ocr: Value = match cmd.get("ocr").and_then(|v| v.as_str()).unwrap_or("") {
        // Stack default (2026-12, user request): HayaiOCR for every source
        // language — cleanest on both CJK lettering and Western hand-lettering.
        s if s.is_empty() => json!("Hayai"),
        "tesseract" => json!("Tesseract"),
        "master" => json!("Master"),
        "mangaocr" | "manga_ocr" | "mocr" => json!("MangaOcr"),
        "baberu" => json!("Baberu"),
        "hayai" => json!("Hayai"),
        "ocr48px" => json!("Ocr48px"),
        "ctc48px" => json!("Ctc48px"),
        "native" => json!("Native"),
        other => {
            warn!("unknown ocr={other:?} — falling back to Hayai");
            json!("Hayai")
        }
    };

    // Per-job detector: "dbnet" opts back into legacy textline detection;
    // the stack default (2026-12, user request) is RF-DETR comic-layout
    // (whole text blocks + bubbles, strong on Western lettering).
    let detector: Value = match cmd.get("detector").and_then(|v| v.as_str()).unwrap_or("") {
        s if s.is_empty() || s == "auto" => json!("RfDetr"),
        "rfdetr" => json!("RfDetr"),
        "dbnet" => json!("DBNet"),
        "paddle" => json!("Paddle"),
        "ctd" => json!("Ctd"),
        other => {
            warn!("unknown detector={other:?} — falling back to RfDetr");
            json!("RfDetr")
        }
    };

    // diffusion inpainters repaint everything under the mask, so the mask
    // must hug the glyphs: wide unclip + heavy dilation bit into faces and
    // made the model hallucinate blank skin there. LaMa paths keep the
    // generous mask (it only texture-fills).
    let inpainter = cmd.get("inpainter").and_then(|v| v.as_str()).unwrap_or("lama");
    let is_diff = inpainter.starts_with("diffusion");
    // "diffusion_uncensored" = chatrlabs Omni weights (full model, real CFG);
    // the Settings uncensored checkbox was dropped because the model pick
    // itself now carries the variant, like the fill panel dropdown.
    let uncensored = inpainter == "diffusion_uncensored";

    let dfl = crate::settings::DecensorSettings::default();
    let settings: Settings = serde_json::from_value(json!({
        "upscaler": { "upscaler": null, "patch_size": null, "padding": 0 },
        "detector": {
            "detector": detector,
            "preprocessor": {
                "invert": false, "gamma_correct": false, "rotate": false, "auto_rotate": false
            },
            "options": {
                "detect_size": 2048,
                "unclip_ratio": if is_diff { 1.8 } else { 2.3 },
                // diffusion can afford slightly looser detection: thin vertical
                // columns near artwork were missed at 0.5/0.7 and left glyph
                // remnants; 0.4/0.6 caught them with no extra false masks
                "text_threshold": if is_diff { 0.4 } else { 0.5 },
                "box_threshold": if is_diff { 0.6 } else { 0.7 },
                // Koharu-style onomatopoeia controls (Settings → Pipeline):
                // RF-DETR gates its manga109 onomatopoeia class with these;
                // DBNet uses them for the zero-area SFX retry below
                "onomatopoeia": cmd.get("onomatopoeia").and_then(|v| v.as_bool()).unwrap_or(true),
                "onomatopoeia_threshold": cmd.get("onomatopoeia_threshold").and_then(|v| v.as_f64()).unwrap_or(0.0)
            },
            // lowered-threshold retry on zero-area pages (hand-drawn SFX);
            // follows the onomatopoeia toggle, explicit "sfx_pass" still wins
            "sfx_pass": cmd.get("sfx_pass").and_then(|v| v.as_bool())
                .unwrap_or_else(|| cmd.get("onomatopoeia").and_then(|v| v.as_bool()).unwrap_or(true)),
            // font-style match for flagged SFX blocks; false = global font
            "sfx_style": cmd.get("sfx_style").and_then(|v| v.as_bool()).unwrap_or(true),
            // Koharu-style review gate: detected areas scoring below this
            // stay un-inpainted as manual-edit stubs; 0 = disabled
            "review_below": cmd.get("review_below").and_then(|v| v.as_f64()).unwrap_or(0.0)
        },
        "ocr": { "ocr": ocr, "use_mocr_merge": false, "min_text_length": 1,
                 "filter_text": [], "prob": 0.2 },
        "mask_refinement": {
            "ignore_bubble": 0,
            "dilation_offset": if is_diff { 4.0 } else { 20.0 },
            "kernel_size": 3,
            "furigana": false, "method": "FitText"
        },
        "inpainter": {
            "inpainter": match inpainter {
                "auto" => json!("Auto"),
                "lama_large" => json!("LamaLarge"),
                "lama_mpe" => json!("LamaMpe"),
                _ => if is_diff { json!("QwenEdit") } else { json!("LamaAot") },
            },
            "variant": if uncensored { json!("uncensored") } else { serde_json::Value::Null },
            "inpainting_size": 2048,
            "inpaint_color": [255, 255, 255], "mask": "RefinedMask",
            // per-window passes make no sense for the diffusion sidecar
            "windowed_inpaint": !is_diff,
            // user opted into the diffusion model: never bypass it with the
            // cheap flat-region fill
            "tiered_cleanup": !is_diff,
            // consumed by prompt-capable (diffusion) inpainters; LaMa ignores it
            "prompt": cmd.get("inpaint_prompt").and_then(|v| v.as_str())
        },
        "decensor": {
            "enabled": cmd.get("decensor").and_then(|v| v.as_bool()).unwrap_or(false),
            "backend": match cmd.get("decensor_backend").and_then(|v| v.as_str()) {
                // the model that redraws bars; only one sd.cpp context is
                // resident at a time, so this one hands VRAM back when done
                Some("flux2_klein") | Some("Flux2Klein") => "Flux2Klein",
                Some("flux3_klein") | Some("Flux3Klein") => "Flux3Klein",
                Some("qwen_edit") | Some("QwenEdit") => "QwenEdit",
                _ => match dfl.backend {
                    crate::settings::Inpainter::Flux2Klein => "Flux2Klein",
                    crate::settings::Inpainter::Flux3Klein => "Flux3Klein",
                    _ => "QwenEdit",
                },
            },
            "use_uncensored": cmd.get("decensor_uncensored").and_then(|v| v.as_bool()).unwrap_or_else(|| dfl.use_uncensored),
            "prompt": cmd.get("decensor_prompt").and_then(|v| v.as_str()),
            "white_prompt": cmd.get("decensor_white_prompt").and_then(|v| v.as_str()),
            "negative": cmd.get("decensor_negative").and_then(|v| v.as_str()),
            "max_regions": cmd.get("decensor_max_regions").and_then(|v| v.as_u64()).unwrap_or(dfl.max_regions as u64),
            "dilate_px": cmd.get("decensor_dilate").and_then(|v| v.as_u64()).unwrap_or(dfl.dilate_px as u64),
            "window_context": cmd.get("decensor_context").and_then(|v| v.as_u64()).unwrap_or(dfl.window_context as u64),
            "bar_group_px": cmd.get("decensor_bar_group").and_then(|v| v.as_u64()).unwrap_or(dfl.bar_group_px as u64),
            "seg_model": cmd.get("decensor_seg").and_then(|v| v.as_bool()).unwrap_or(dfl.seg_model),
            "seg_threshold": cmd.get("decensor_seg_threshold").and_then(|v| v.as_f64()).unwrap_or(dfl.seg_threshold),
            "seg_mosaic": cmd.get("decensor_mosaic").and_then(|v| v.as_bool()).unwrap_or(dfl.seg_mosaic)
        },
        "colorization": {
            // paints black-and-white pages after the inpainter; the model
            // download is lazy, so enabling it costs nothing when off
            "colorizer": match (
                cmd.get("colorize").and_then(|v| v.as_bool()).unwrap_or(false),
                cmd.get("colorize_model").and_then(|v| v.as_str()),
            ) {
                (true, Some("flux2_klein")) | (_, Some("flux2_klein")) => json!("Flux2Klein"),
                (true, _) => json!("MangaLight"),
                (false, _) => serde_json::Value::Null,
            },
            "size": null,
            "keep_ink": null,
            "use_reference": cmd.get("color_use_reference").and_then(|v| v.as_bool()),
            "lora_weight": cmd.get("color_lora_weight").and_then(|v| v.as_f64()),
            "steps": cmd.get("color_steps").and_then(|v| v.as_u64()).map(|v| v as u32),
            "cfg": cmd.get("color_cfg").and_then(|v| v.as_f64()),
            "seed": cmd.get("color_seed").and_then(|v| v.as_i64()),
            "panels": cmd.get("color_panels").and_then(|v| v.as_bool()),
            "chain_ref": cmd.get("color_chain_ref").and_then(|v| v.as_bool()),
            "reference_paths": cmd
                .get("color_reference_paths")
                .cloned()
                .unwrap_or_else(|| json!([])),
            "prompt": cmd.get("color_prompt").and_then(|v| v.as_str()),
        },
        "translator": {
            "target": {
                "translator": if backend == "local_llama" { "LocalLlama" } else { "CustomOpenAi" },
                "target": target
            },
            "filter_lang": [],
            "pre_dict": null,
            "proofread": cmd
                .get("proofread")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            "inject_prompt": cmd.get("inject_prompt").and_then(|v| v.as_str())
        },
        "render": { "renderer": "Png" }
    }))
    .map_err(|e| format!("settings build failed: {e}"))?;
    Ok(settings)
}

async fn run_single(models: &mut Models, cmd: &Value) {
    let job_id = cmd["job_id"].as_str().unwrap_or("").to_string();
    // Free any llama VRAM left over from a previous job before this page's
    // detect/inpaint stages run (local_llama reloads lazily at translate).
    local_llama::release();
    mark_backend_active(
        cmd.get("translator")
            .and_then(|v| v.as_str())
            .unwrap_or("custom_openai"),
    );
    let file_path = cmd["file_path"].as_str().unwrap_or("").to_string();
    // Batch page retry: the caller can point the output at an existing batch
    // job's translated/ folder so the rerun replaces that page in place.
    let retry_page = cmd
        .get("retry_page")
        .and_then(|v| v.as_str())
        .map(String::from);
    let render_cfg = parse_render_opts(cmd);
    let src = root().join(&file_path);
    let out_rel = cmd.get("output_folder").and_then(|v| v.as_str());
    let out_dir = match out_rel {
        Some(r) => root().join(r),
        None => root().join("files").join("results").join(&job_id),
    };
    let retrying = retry_page.is_some();
    let emit_err = |stage: &str, error: String| {
        let mut ev = json!({
            "type": if retrying { "manga_page_retry_error" } else { "manga_translation_error" },
            "job_id": job_id, "stage": stage, "error": error,
        });
        if let Some(p) = &retry_page {
            ev["page"] = json!(p);
        }
        emit(&ev);
        emit_status_idle();
    };
    if let Err(e) = apply_custom_openai(models, cmd).await {
        emit_err("translator", e);
        return;
    }
    if !src.is_file() {
        emit_err("preprocess", format!("file not found: {file_path}"));
        return;
    }
    emit_status_busy(&job_id, "single", &file_path, "preprocess");

    let settings = match build_settings(cmd) {
        Ok(s) => s,
        Err(e) => {
            emit_err("preprocess", e);
            return;
        }
    };

    let _ = tokio::fs::create_dir_all(&out_dir).await;
    let stem = src.file_stem().map(|v| v.to_string_lossy().to_string()).unwrap_or_default();
    let dest = out_dir.join(format!("{stem}.png"));

    emit_progress(&job_id, "processing");
    // A single page has no chapter before it: start the context fresh.
    models.reset_translation_history();
    let img = match image::open(&src) {
        Ok(v) => v,
        Err(e) => {
            emit_err("preprocess", format!("image open failed: {e}"));
            return;
        }
    };
    let exp: Option<export::Export> = match models.execute(img, &settings, None).await {
        Ok(Some(v)) => Some(v),
        Ok(None) => {
            if !retrying {
                emit_err("detect", "no translatable content detected".into());
                return;
            }
            // Retrying a textless page: mirror folder-job passthrough so the
            // batch output keeps the original instead of a failure.
            let re = image::open(&src)
                .map_err(|e| e.to_string())
                .and_then(|i| i.save(&dest).map_err(|e| e.to_string()));
            if let Err(e) = re {
                emit_err("detect", format!("passthrough: {e}"));
                return;
            }
            save_passthrough_artifacts(&out_dir, &stem, &src).await;
            None
        }
        Err(e) => {
            emit_err("processing", format!("{e}"));
            return;
        }
    };

    if let Some(mut exp) = exp {
        // persist bubble outline polygons so the editor can highlight the
        // real bubble shape when a layer is clicked (display-only field).
        // Engine-assigned polygons (detector bubble segmentation) win; the
        // heuristic only fills blocks the detector put in no balloon.
        let polys = png::bubble_polygons(&exp);
        for (b, p) in exp.blocks.iter_mut().zip(polys) {
            if b.bubble_polygon.is_none() {
                b.bubble_polygon = p;
            }
        }
        save_page_artifacts(&out_dir, &stem, &mut exp, &src).await;
        emit_progress(&job_id, "rendering");
        let mut renderer = png::PngRenderer::with_fonts(Some(&root().join("fonts")));
        let rendered = renderer.render(exp, render_cfg);
        let out_img = match rendered.to_image() {
            Ok(v) => v,
            Err(e) => {
                emit_err("render", format!("render failed: {e}"));
                return;
            }
        };
        if let Err(e) = out_img.save(&dest) {
            emit_err("render", format!("save failed: {e}"));
            return;
        }
    }

    let bytes = tokio::fs::read(&dest).await.unwrap_or_default();
    let rel = dest.strip_prefix(root()).unwrap_or(&dest).to_path_buf();
    let mut ev = json!({
        "type": if retrying { "manga_page_retry_result" } else { "manga_translation_result" },
        "job_id": job_id,
        "file_path": file_path,
        // base64 payload only needed by the single-job flow
        "translated_image_base64": if retrying { String::new() } else { STANDARD.encode(&bytes) },
        "output_path": rel.to_string_lossy(),
        "width": 0,
        "height": 0,
    });
    if let Some(img) = image::open(&dest).ok() {
        ev["width"] = json!(img.width());
        ev["height"] = json!(img.height());
    }
    if let Some(p) = &retry_page {
        ev["page"] = json!(p);
    }
    emit(&ev);
    // done with this page: hand the VRAM back to the GPU for other stages
    local_llama::release();
    info!("single job done: {job_id}");
    emit_status_idle();
}

const IMAGE_EXTS: [&str; 5] = [".png", ".jpg", ".jpeg", ".webp", ".bmp"];

/// Parse optional render options ({font_family, font_size, fg_color,
/// bg_color, outline_color, outline_width}) from a command into a config.
/// Pipeline heuristics stay on (manual:false) — this is pre-translate styling.
fn parse_render_opts(cmd: &Value) -> png::PngRenderConfig {
    let opts = cmd.get("options");
    let opt_str = |k: &str| {
        opts.and_then(|o| o.get(k))
            .and_then(|v| v.as_str())
            .map(str::to_string)
    };
    let opt_f32 = |k: &str| {
        opts.and_then(|o| o.get(k))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
    };
    let opt_hex = |k: &str| opt_str(k).as_deref().and_then(parse_hex_color);
    let opt_bool = |k: &str| opts.and_then(|o| o.get(k)).and_then(Value::as_bool);
    let fs_opt = opt_f32("font_size").filter(|v| (4.0..=512.0).contains(v));
    if let Some(f) = opt_str("font_family").filter(|s| !s.is_empty()) {
        info!("render options: family={f} font_size={:?}", fs_opt);
    }
    png::PngRenderConfig {
        family: opt_str("font_family").filter(|s| !s.is_empty()),
        fg_color: opt_hex("fg_color"),
        bg_color: opt_hex("bg_color"),
        outline_color: opt_hex("outline_color"),
        outline_width: opt_f32("outline_width").filter(|v| *v > 0.0),
        balanced_wrap: opt_bool("balanced_wrap").unwrap_or(true),
        font_size: fs_opt.unwrap_or(24.0),
        fixed_fontsize: fs_opt.is_some(),
        ..Default::default()
    }
}

async fn run_folder(models: &mut Models, cmd: &Value) {
    let job_id = cmd["job_id"].as_str().unwrap_or("").to_string();
    info!("folder job start: {job_id}");
    local_llama::release();
    mark_backend_active(
        cmd.get("translator")
            .and_then(|v| v.as_str())
            .unwrap_or("custom_openai"),
    );
    let folder_rel = cmd["folder_path"].as_str().unwrap_or("").to_string();
    let out_rel = cmd["output_folder"].as_str().unwrap_or("").to_string();
    let render_cfg = parse_render_opts(cmd);
    let folder = root().join(&folder_rel);
    let out_dir = root().join(&out_rel);
    if let Err(e) = apply_custom_openai(models, cmd).await {
        emit(&json!({
            "type": "manga_translation_error",
            "job_id": job_id, "stage": "translator", "error": e,
        }));
        emit_status_idle();
        return;
    }
    if !folder.is_dir() {
        emit(&json!({
            "type": "manga_translation_error",
            "job_id": job_id, "stage": "preprocess",
            "error": format!("folder not found: {folder_rel}"),
        }));
        emit_status_idle();
        return;
    }
    let _ = tokio::fs::create_dir_all(&out_dir).await;

    let mut entries: Vec<PathBuf> = match std::fs::read_dir(&folder) {
        Ok(rd) => rd
            .filter_map(|v| v.ok())
            .map(|v| v.path())
            .filter(|v| {
                v.is_file()
                    && v.extension()
                        .map(|e| {
                            let e = format!(".{}", e.to_string_lossy().to_lowercase());
                            IMAGE_EXTS.contains(&e.as_str())
                        })
                        .unwrap_or(false)
            })
            .collect(),
        Err(e) => {
            emit(&json!({
                "type": "manga_translation_error",
                "job_id": job_id, "stage": "preprocess",
                "error": format!("folder read failed: {e}"),
            }));
            emit_status_idle();
            return;
        }
    };
    entries.sort();
    let total = entries.len();

    emit(&json!({
        "type": "manga_folder_images_found",
        "job_id": job_id, "total": total,
    }));

    let settings = match build_settings(cmd) {
        Ok(s) => s,
        Err(e) => {
            emit(&json!({
                "type": "manga_translation_error",
                "job_id": job_id, "stage": "preprocess", "error": e,
            }));
            emit_status_idle();
            return;
        }
    };

    let mut succeeded = 0usize;
    let mut failed = 0usize;
    emit_status_busy(&job_id, "folder", &folder_rel, "preprocess");
    // Pages of one folder job translate in order; each page may read the
    // ones before it (cross-page terminology consistency).
    models.reset_translation_history();

    let stems: Vec<String> = entries
        .iter()
        .map(|p| {
            p.file_stem()
                .map(|v| v.to_string_lossy().to_string())
                .unwrap_or_default()
        })
        .collect();

    // Stage batching per chunk: pass A (upscale + detect + OCR) → pass B
    // (translate every page in reading order) → pass C (mask refinement +
    // inpaint + render). Pages wait between passes as PageState in RAM, so
    // pass B loads the multi-GB translator ONCE per chunk instead of
    // reloading it once per page; the chunk cap keeps that RAM wait bounded.
    // Terminology history keeps accumulating across chunks (not reset).
    // The cap is adaptive: a resident page costs roughly (upscaled RGB +
    // several full-resolution masks) ≈ 20 bytes per SOURCE pixel, so the
    // chunk grows to the whole chapter whenever MemAvailable comfortably
    // covers it (one translator load, one context), and only shrinks on
    // small machines or huge scans.
    let stage_chunk = {
        let mut max_px: u64 = 0;
        for p in entries.iter().take(12) {
            if let Ok((w, h)) = image::image_dimensions(p) {
                max_px = max_px.max(w as u64 * h as u64);
            }
        }
        if max_px == 0 {
            max_px = 2_000 * 3_000; // unreadable headers: assume a big scan
        }
        let per_page = max_px * 20;
        let avail = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|m| {
                m.lines()
                    .find_map(|l| l.strip_prefix("MemAvailable:"))
                    .and_then(|v| {
                        v.trim()
                            .trim_end_matches(" kB")
                            .trim()
                            .parse::<u64>()
                            .ok()
                    })
                    .map(|kb| kb * 1024)
            })
            .unwrap_or(8 << 30);
        let budget = (avail / 2).max(2 << 30);
        (budget / per_page).max(4).min(total as u64).max(1) as usize
    };
    info!(
        "batch stage chunk: {stage_chunk}/{total} page(s) resident (budgeted RAM between passes)"
    );
    // Optional stage subset for "prep-only" jobs: the submit form can drop
    // translate and/or the inpaint+render pass so the user gets editable
    // blocks (detect + OCR always run) without paying for the heavy tail.
    // Absent stages == full pipeline (default).
    let stage_sel: Vec<String> = cmd
        .get("stages")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_lowercase)).collect())
        .unwrap_or_else(|| vec!["translate".into(), "finish".into()]);
    let run_translate = stage_sel.iter().any(|s| s == "translate");
    let run_finish = stage_sel.iter().any(|s| s == "finish");
    if !run_translate || !run_finish {
        info!("folder stages subset active: translate={run_translate} finish={run_finish}");
    }
    for chunk_start in (0..total).step_by(stage_chunk) {
        let end = (chunk_start + stage_chunk).min(total);

        // ---- pass A: pre-translate stages ----
        let mut states: Vec<Option<PageState>> = Vec::with_capacity(end - chunk_start);
        for idx in chunk_start..end {
            let img_path = &entries[idx];
            let rel = img_path.strip_prefix(root()).unwrap_or(img_path).to_string_lossy().to_string();
            state_mut(|st| {
                if let Some(job) = st.active_jobs.first_mut() {
                    job["stage"] = json!(format!("preprocess {}/{total}", idx + 1));
                }
            });
            emit(&json!({
                "type": "manga_folder_image_started",
                "job_id": job_id, "image_path": rel,
                "image_index": idx, "total_images": total,
            }));

            let pre = match image::open(img_path) {
                Ok(img) => models.execute_pre(img, &settings, None).await,
                Err(e) => Err(anyhow::anyhow!("open: {e}")),
            };
            match pre {
                Ok(Some(page)) => states.push(Some(page)),
                Ok(None) => {
                    // Textless page: pass the ORIGINAL through to the output
                    // dir (re-encoded as PNG) so batch exports have no page
                    // gaps; counted as success instead of failed. Its output
                    // is already final, so it completes right here.
                    let pass = async {
                        image::open(img_path)
                            .map_err(|e| format!("passthrough open: {e}"))?
                            .save(out_dir.join(format!("{}.png", stems[idx])))
                            .map_err(|e| format!("passthrough save: {e}"))?;
                        Ok::<(), String>(())
                    }
                    .await;
                    if let Err(e) = pass {
                        failed += 1;
                        states.push(None);
                        error!("folder image failed: {img_path:?}: {e}");
                        emit(&json!({
                            "type": "manga_folder_image_failed",
                            "job_id": job_id, "image_path": rel,
                            "image_index": idx, "total_images": total,
                        }));
                        continue;
                    }
                    save_passthrough_artifacts(&out_dir, &stems[idx], img_path).await;
                    succeeded += 1;
                    states.push(None);
                    warn!("no content: passed original through unchanged: {img_path:?}");
                    let dest = out_dir.join(format!("{}.png", stems[idx]));
                    let rel_out = dest.strip_prefix(root()).unwrap_or(&dest).to_string_lossy().to_string();
                    emit(&json!({
                        "type": "manga_folder_image_complete",
                        "job_id": job_id, "image_path": rel,
                        "image_index": idx, "total_images": total,
                        "output_path": rel_out,
                    }));
                }
                Err(e) => {
                    failed += 1;
                    states.push(None);
                    error!("folder image failed: {img_path:?}: {e}");
                    emit(&json!({
                        "type": "manga_folder_image_failed",
                        "job_id": job_id, "image_path": rel,
                        "image_index": idx, "total_images": total,
                    }));
                }
            }
        }

        // ---- pass B: translate in reading order ----
        // The translator model loads lazily on the first page of the chunk
        // and stays loaded for all pages of the chunk (fit-to-free against
        // VRAM that no inpaint stage is currently holding).
        for (i, slot) in states.iter_mut().enumerate() {
            if !run_translate {
                break;
            }
            let Some(page) = slot else { continue };
            let idx = chunk_start + i;
            state_mut(|st| {
                if let Some(job) = st.active_jobs.first_mut() {
                    job["stage"] = json!(format!("translate {}/{total}", idx + 1));
                }
            });
            if let Err(e) = models.execute_translate(page, &settings).await {
                let img_path = &entries[idx];
                let rel = img_path.strip_prefix(root()).unwrap_or(img_path).to_string_lossy().to_string();
                *slot = None;
                failed += 1;
                error!("folder image translate failed: {img_path:?}: {e}");
                emit(&json!({
                    "type": "manga_folder_image_failed",
                    "job_id": job_id, "image_path": rel,
                    "image_index": idx, "total_images": total,
                }));
            }
        }
        // Whole chunk translated (incl. proofread passes): hand the VRAM the
        // in-process GGUF occupies back to the GPU so the refined-mask +
        // windowed inpaint stages run at native scale.
        local_llama::release();

        // ---- pass C: inpaint + render ----
        if !run_finish {
            // prep-only job: persist editable artifacts without touching the
            // background or rendering text — the original scan is the page
            // and the (translated or source) blocks drive the editor.
            for (i, slot) in states.into_iter().enumerate() {
                let Some(page) = slot else { continue };
                let idx = chunk_start + i;
                let img_path = &entries[idx];
                let rel = img_path.strip_prefix(root()).unwrap_or(img_path).to_string_lossy().to_string();
                let stem = &stems[idx];
                let dest = out_dir.join(format!("{stem}.png"));
                let outcome: Result<(), String> = async {
                    let blocks_dir = out_dir.join("blocks");
                    let bg_dir = out_dir.join("backgrounds");
                    let orig_dir = out_dir.join("originals");
                    tokio::fs::create_dir_all(&blocks_dir).await.map_err(|e| e.to_string())?;
                    tokio::fs::create_dir_all(&bg_dir).await.map_err(|e| e.to_string())?;
                    tokio::fs::create_dir_all(&orig_dir).await.map_err(|e| e.to_string())?;
                    let bytes = tokio::fs::read(img_path).await.map_err(|e| e.to_string())?;
                    tokio::fs::write(orig_dir.join(format!("{stem}.png")), bytes.clone())
                        .await
                        .map_err(|e| e.to_string())?;
                    tokio::fs::write(
                        blocks_dir.join(format!("{stem}.json")),
                        serde_json::to_vec(&page.textblocks).map_err(|e| e.to_string())?,
                    )
                    .await
                    .map_err(|e| e.to_string())?;
                    let full = image::load_from_memory(&bytes).map_err(|e| e.to_string())?;
                    full.save(&bg_dir.join(format!("{stem}.png")).as_path()).map_err(|e| e.to_string())?;
                    full.save(&dest).map_err(|e| e.to_string())?;
                    Ok(())
                }
                .await;
                match outcome {
                    Ok(()) => {
                        succeeded += 1;
                        let rel_out = dest.strip_prefix(root()).unwrap_or(&dest).to_string_lossy().to_string();
                        emit(&json!({
                            "type": "manga_folder_image_complete",
                            "job_id": job_id, "image_path": rel,
                            "image_index": idx, "total_images": total,
                            "output_path": rel_out,
                        }));
                    }
                    Err(e) => {
                        failed += 1;
                        error!("folder image prep-only failed: {img_path:?}: {e}");
                        emit(&json!({
                            "type": "manga_folder_image_failed",
                            "job_id": job_id, "image_path": rel,
                            "image_index": idx, "total_images": total,
                        }));
                    }
                }
            }
            continue;
        }
        // Warm-hold: one sd.cpp context for the whole inpaint chunk
        // instead of a multi-GB reload per page. Released once at chunk
        // end below, before the next chunk's detector/OCR sessions.
        crate::execute::inpainter::set_chunk_hold(true);
        for (i, slot) in states.into_iter().enumerate() {
            let Some(page) = slot else { continue };
            let idx = chunk_start + i;
            let img_path = &entries[idx];
            let rel = img_path.strip_prefix(root()).unwrap_or(img_path).to_string_lossy().to_string();
            state_mut(|st| {
                if let Some(job) = st.active_jobs.first_mut() {
                    job["stage"] = json!(format!("inpaint {}/{total}", idx + 1));
                }
            });
            let stem = &stems[idx];
            let dest = out_dir.join(format!("{stem}.png"));

            // Reference palette for the colorizer: the nearest already-colored
            // original page (a colored cover anchors the whole chapter).
            // Gated on the colorizer actually running, so plain jobs pay
            // nothing for the scan.
            let color_ref = if settings.colorization.colorizer.is_some()
                && settings.colorization.use_reference.unwrap_or(true)
            {
                crate::execute::colorizer::find_color_reference(&entries, idx)
            } else {
                None
            };

            let outcome: Result<(), String> = async {
                let mut exp = models
                    .execute_post(
                        page,
                        &settings,
                        None,
                        // P5 editor overlay: batch jobs have no debug dir, so
                        // persist the route report per page for GET /routes.
                        Some(out_dir.join("routes").join(format!("{stem}.json"))),
                        color_ref.as_ref(),
                    )
                    .await
                    .map_err(|e| format!("{e}"))?;
                let polys = png::bubble_polygons(&exp);
                for (b, p) in exp.blocks.iter_mut().zip(polys) {
                    if b.bubble_polygon.is_none() {
                        b.bubble_polygon = p;
                    }
                }
                save_page_artifacts(&out_dir, stem, &mut exp, img_path).await;
                let mut renderer = png::PngRenderer::with_fonts(Some(&root().join("fonts")));
                let rendered = renderer.render(exp, render_cfg.clone());
                let out_img = rendered.to_image().map_err(|e| format!("render: {e}"))?;
                out_img.save(&dest).map_err(|e| format!("save: {e}"))?;
                Ok(())
            }
            .await;

            match outcome {
                Ok(()) => {
                    succeeded += 1;
                    let rel_out = dest.strip_prefix(root()).unwrap_or(&dest).to_string_lossy().to_string();
                    emit(&json!({
                        "type": "manga_folder_image_complete",
                        "job_id": job_id, "image_path": rel,
                        "image_index": idx, "total_images": total,
                        "output_path": rel_out,
                    }));
                }
                Err(e) => {
                    failed += 1;
                    error!("folder image failed: {img_path:?}: {e}");
                    emit(&json!({
                        "type": "manga_folder_image_failed",
                        "job_id": job_id, "image_path": rel,
                        "image_index": idx, "total_images": total,
                    }));
                }
            }
        }
        // Chunk end: hand the sd.cpp context back before the next
        // chunk's detector/OCR sessions (or before job teardown).
        models.release_inpainter_chunk(&settings.inpainter).await;
    }

    emit(&json!({
        "type": "manga_folder_complete",
        "job_id": job_id,
        "total": total,
        "succeeded": succeeded,
        "failed": failed,
        "output_folder": out_rel,
    }));
    local_llama::release();
    info!("folder job done: {job_id} ok={succeeded} fail={failed}");
    emit_status_idle();
}

enum Job {
    Single(Value),
    Folder(Value),
    Render(Value),
    InpaintRegion(Value),
    Colorize(Value),
    RefTool(Value),
    Bubbles(Value),
    OcrRegion(Value),
    Stage(Value),
    Prewarm,
}

async fn handle_command(job_tx: &mpsc::UnboundedSender<Job>, msg: &Value) {
    let t = msg.get("type").and_then(|v| v.as_str()).unwrap_or("");
    info!("cmd: {t}");
    match t {
        "get_translator_status" => emit(&translator_status("status", None)),
        "load_translator" => {
            let backend = msg
                .get("backend")
                .and_then(|v| v.as_str())
                .unwrap_or("offline")
                .to_string();
            if !SUPPORTED_BACKENDS.contains(&backend.as_str()) {
                emit(&json!({
                    "type": "translator_status",
                    "success": false,
                    "action": "loaded",
                    "backend": backend,
                    "active_backend": state(|st| st.active_backend.clone()),
                    "loaded_backends": state(|st| st.loaded_backends.clone()),
                    "source_lang": state(|st| st.source_lang.clone()),
                    "target_lang": state(|st| st.target_lang.clone()),
                    "error": format!("backend not available: {backend}"),
                }));
                return;
            }
            state_mut(|st| {
                if !st.loaded_backends.contains(&backend) {
                    st.loaded_backends.push(backend.clone());
                }
            });
            emit(&translator_status("loaded", Some(backend)));
        }
        "set_translator" => {
            let backend = msg
                .get("backend")
                .and_then(|v| v.as_str())
                .unwrap_or("offline")
                .to_string();
            let loaded = state(|st| st.loaded_backends.contains(&backend));
            if !loaded {
                emit(&json!({
                    "type": "translator_status",
                    "success": false,
                    "action": "activated",
                    "backend": backend,
                    "active_backend": state(|st| st.active_backend.clone()),
                    "loaded_backends": state(|st| st.loaded_backends.clone()),
                    "source_lang": state(|st| st.source_lang.clone()),
                    "target_lang": state(|st| st.target_lang.clone()),
                    "error": format!("backend not loaded: {backend}"),
                }));
                return;
            }
            let target = msg.get("target_lang").and_then(|v| v.as_str());
            state_mut(|st| {
                st.active_backend = Some(backend.clone());
                if let Some(v) = target {
                    st.target_lang = v.to_string();
                }
            });
            emit(&translator_status("activated", Some(backend)));
        }
        "get_manga_module_status" => emit(&module_status()),
        "load_manga_module" => {
            let src = msg.get("source_lang").and_then(|v| v.as_str()).unwrap_or("auto");
            let tgt = msg.get("target_lang").and_then(|v| v.as_str()).unwrap_or("en");
            state_mut(|st| {
                st.source_lang = src.to_string();
                st.target_lang = tgt.to_string();
                st.module_state = "loading".into();
                st.error = None;
            });
            for step in ["detector", "ocr", "inpainter", "translator"] {
                state_mut(|st| st.load_step = Some(step.into()));
                emit(&module_status());
            }
            state_mut(|st| {
                st.module_state = "ready".into();
                st.loaded_components =
                    vec!["detector".into(), "ocr".into(), "inpainter".into(), "translator".into()];
                st.loaded_at = Some(now_utc());
                st.load_step = None;
            });
            emit(&module_status());
            info!("manga module ready: {src} -> {tgt}");
        }
        "translate_manga_image" => {
            let _ = job_tx.send(Job::Single(msg.clone()));
        }
        "translate_manga_folder" => {
            let _ = job_tx.send(Job::Folder(msg.clone()));
        }
        "render_manga_page" => {
            let _ = job_tx.send(Job::Render(msg.clone()));
        }
        "inpaint_region" => {
            let _ = job_tx.send(Job::InpaintRegion(msg.clone()));
        }
        "colorize_page" => {
            let _ = job_tx.send(Job::Colorize(msg.clone()));
        }
        "ref_tool" => {
            let _ = job_tx.send(Job::RefTool(msg.clone()));
        }
        "extract_bubbles" => {
            let _ = job_tx.send(Job::Bubbles(msg.clone()));
        }
        "ocr_region" => {
            let _ = job_tx.send(Job::OcrRegion(msg.clone()));
        }
        "stage_page" => {
            let _ = job_tx.send(Job::Stage(msg.clone()));
        }
        "abort" => {
            // Koharu-style Stop button: cuts the in-flight translator decode
            // and makes the next stage_page dispatch a no-op error.
            local_llama::request_abort();
            info!("stage abort requested via ws");
        }
        "preload_inpainter" => {
            // Background weight fetch for the diffusion inpainter so the
            // first job does not stall on ~11 GB of first-use downloads.
            // Never blocks the command loop or a running job.
            let model = msg.get("model").and_then(|v| v.as_str()).unwrap_or("qwen_edit");
            if model != "qwen_edit" {
                emit(&json!({
                    "type": "inpainter_prefetch", "status": "error",
                    "error": format!("preload not supported for {model}"),
                }));
                return;
            }
            if PRELOADING.swap(true, std::sync::atomic::Ordering::SeqCst) {
                emit(&json!({ "type": "inpainter_prefetch", "status": "already_running" }));
                return;
            }
            emit(&json!({ "type": "inpainter_prefetch", "status": "started" }));
            tokio::spawn(async {
                let result = tokio::task::spawn_blocking(|| {
                    qwen_edit::QwenEditInpainter::new().preload_weights()
                })
                .await;
                PRELOADING.store(false, std::sync::atomic::Ordering::SeqCst);
                match result {
                    Ok(Ok(())) => emit(&json!({ "type": "inpainter_prefetch", "status": "done" })),
                    Ok(Err(e)) => emit(&json!({
                        "type": "inpainter_prefetch", "status": "error", "error": format!("{e:#}"),
                    })),
                    Err(e) => emit(&json!({
                        "type": "inpainter_prefetch", "status": "error", "error": format!("prefetch task: {e}"),
                    })),
                }
            });
        }
        other => {
            info!("ignoring command: {other}");
        }
    }
}

pub async fn main(port: u16, mut models: Models) -> anyhow::Result<()> {
    let listener = TcpListener::bind(("0.0.0.0", port)).await?;
    info!("suiren ws engine listening on :{port} (root={})", root().display());
    // In-engine translator (local_llama): there is no HTTP endpoint to
    // probe, so seed the active backend from what actually loaded into
    // Models — otherwise the translator chip stays red until the first
    // job happens to mark it active.
    if models.has_translator(Translator::LocalLlama) {
        mark_backend_active("local_llama");
        info!("boot translator seed: local_llama loaded in-engine");
    }
    // The default translation route (Suiren) wraps the OpenAI-compatible
    // backend; probe it at boot so the dashboard translator chip is honest.
    {
        let base = std::env::var("CUSTOM_OPENAI_API_BASE")
            .unwrap_or_else(|_| "http://localhost:8180/v1".to_string());
        let url = format!("{}/models", base.trim_end_matches('/'));
        let reachable = matches!(
            tokio::time::timeout(
                std::time::Duration::from_secs(3),
                reqwest::Client::new().get(&url).send(),
            )
            .await,
            Ok(Ok(resp)) if resp.status().is_success()
        );
        if reachable {
            mark_backend_active("custom_openai");
        }
        info!("boot translator probe {url}: {}", reachable);
        // llama/Strata may come up long after the engine (the desktop app
        // starts it once the GGUF loads) — re-probe until it answers, then
        // push a fresh module_status so the service health cache flips green
        // without any job or restart.
        tokio::spawn(async move {
            let client = reqwest::Client::new();
            loop {
                tokio::time::sleep(std::time::Duration::from_secs(10)).await;
                if state(|st| st.active_backend.is_some()) {
                    break;
                }
                let ok = matches!(
                    tokio::time::timeout(
                        std::time::Duration::from_secs(3),
                        client.get(&url).send(),
                    )
                    .await,
                    Ok(Ok(resp)) if resp.status().is_success()
                );
                if ok {
                    info!("translator endpoint {url} came up; marking active");
                    mark_backend_active("custom_openai");
                    emit(&module_status());
                }
            }
        });
    }

    // Make lazy ModelDb weight downloads visible to the UI: forward the
    // downloader's progress as a WS event tagged with the running job
    // (the editor fill toast + jobs page mirror it through the service).
    interface_model::db::set_download_progress_hook(std::sync::Arc::new(
        |file, current, total| {
            let job_id = CURRENT_JOB.lock().clone().unwrap_or_default();
            emit(&json!({
                "type": "model_download_progress",
                "job_id": job_id,
                "file": file,
                "current": current,
                "total": total,
            }));
        },
    ));

    let (job_tx, mut job_rx) = mpsc::unbounded_channel::<Job>();
    tokio::spawn(async move {
        // One-shot boot prewarm: when the queue sits idle for a moment
        // (right after boot, before the user picks a file), spin the
        // detector up once so the first page never pays the TRT engine
        // build (~90 s cold) or session load inline. Disable with
        // SUIREN_PREWARM=0.
        let mut prewarm_pending =
            std::env::var("SUIREN_PREWARM").map(|v| v != "0").unwrap_or(true);
        loop {
            let job = if prewarm_pending {
                match tokio::time::timeout(
                    std::time::Duration::from_secs(3),
                    job_rx.recv(),
                )
                .await
                {
                    Ok(Some(j)) => Some(j),
                    Ok(None) => break,
                    Err(_) => {
                        prewarm_pending = false;
                        Some(Job::Prewarm)
                    }
                }
            } else {
                job_rx.recv().await
            };
            let Some(job) = job else { break };
            if matches!(job, Job::Prewarm) {
                pre_warm(&mut models).await;
                continue;
            }
            let cmd = match &job {
                Job::Single(c)
                | Job::Folder(c)
                | Job::Render(c)
                | Job::InpaintRegion(c)
                | Job::Colorize(c)
                | Job::RefTool(c)
                | Job::Bubbles(c)
                | Job::OcrRegion(c)
                | Job::Stage(c) => c,
                Job::Prewarm => continue,
            };
            *CURRENT_JOB.lock() =
                cmd.get("job_id").and_then(Value::as_str).map(str::to_string);
            match job {
                Job::Single(cmd) => run_single(&mut models, &cmd).await,
                Job::Folder(cmd) => run_folder(&mut models, &cmd).await,
                Job::Render(cmd) => run_render_page(&cmd).await,
                Job::InpaintRegion(cmd) => run_inpaint_region(&models, &cmd).await,
                Job::Colorize(cmd) => run_colorize_page(&models, &cmd).await,
                Job::RefTool(cmd) => run_ref_tool(&cmd).await,
                Job::Bubbles(cmd) => run_extract_bubbles(&cmd).await,
                Job::OcrRegion(cmd) => run_ocr_region(&mut models, &cmd).await,
                Job::Stage(cmd) => run_stage_page(&mut models, &cmd).await,
                Job::Prewarm => continue,
            }
            *CURRENT_JOB.lock() = None;
        }
    });

    loop {
        let Ok((stream, addr)) = listener.accept().await else {
            continue;
        };
        let job_tx = job_tx.clone();
        tokio::spawn(async move {
            let ws = match accept_async(stream).await {
                Ok(v) => v,
                Err(e) => {
                    warn!("ws handshake failed from {addr}: {e}");
                    return;
                }
            };
            info!("translation-service connected ({addr})");
            let (mut sink, mut stream) = ws.split();
            let (tx, mut rx) = mpsc::unbounded_channel::<String>();
            EVENTS.lock().push(tx.clone());
            // Push current status immediately on connect so the service's
            // health cache (translator_ready etc.) is fresh without waiting
            // for the next job event.
            let _ = tx.send(module_status().to_string());

            let sender = tokio::spawn(async move {
                while let Some(payload) = rx.recv().await {
                    if sink.send(Message::Text(payload.into())).await.is_err() {
                        break;
                    }
                }
            });

            while let Some(frame) = stream.next().await {
                match frame {
                    Ok(Message::Text(raw)) => {
                        let Ok(msg) = serde_json::from_str::<Value>(&raw) else {
                            warn!("non-json frame");
                            continue;
                        };
                        handle_command(&job_tx, &msg).await;
                    }
                    Ok(Message::Close(_)) | Err(_) => break,
                    _ => {}
                }
            }

            // Remove ONLY this connection's sink — other clients keep streaming.
            EVENTS.lock().retain(|cur| !cur.same_channel(&tx));
            sender.abort();
            info!("translation-service disconnected ({addr})");
        });
    }
}