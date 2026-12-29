//! WebSocket client for the Rust Suiren engine (ws://…:30790) + event →
//! registry mapping. Replaces the Java SuirenWebsocketClient +
//! SuirenMessageHandler + Render/Retry trackers. The engine serializes all
//! jobs on its side, so this client is a thin command pump plus waiters.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine as _;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;
use tracing::{info, warn};

use crate::registry::Registry;
use crate::storage::Storage;

pub struct Suiren {
    url: String,
    sink_tx: Mutex<Option<mpsc::UnboundedSender<String>>>,
    render_waiters: Mutex<HashMap<String, oneshot::Sender<Value>>>,
    retry_waiters: Mutex<HashMap<String, oneshot::Sender<Value>>>,
    /// one-shot replies for job-less engine operations (reference library
    /// crop/palette/compose), keyed by a request id the service chose
    op_waiters: Mutex<HashMap<String, oneshot::Sender<Value>>>,
    registry: Arc<Registry>,
    storage: Arc<Storage>,
    /// latest `manga_module_status` payload — powers the /v1/health endpoint
    last_module_status: Mutex<Option<Value>>,
}

impl Suiren {
    pub fn new(
        url: String,
        registry: Arc<Registry>,
        storage: Arc<Storage>,
    ) -> Self {
        Self {
            url,
            sink_tx: Mutex::new(None),
            render_waiters: Mutex::new(HashMap::new()),
            retry_waiters: Mutex::new(HashMap::new()),
            op_waiters: Mutex::new(HashMap::new()),
            registry,
            storage,
            last_module_status: Mutex::new(None),
        }
    }

    pub fn connected(&self) -> bool {
        self.sink_tx.lock().unwrap().is_some()
    }

    /// engine reports `translator_ready` inside every module status push
    pub fn translator_ready(&self) -> bool {
        self.last_module_status
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|v| v.get("translator_ready"))
            .and_then(Value::as_bool)
            .unwrap_or(false)
    }

    pub fn send(&self, cmd: Value) -> Result<(), String> {
        self.sink_tx
            .lock()
            .unwrap()
            .as_ref()
            .ok_or_else(|| "engine WebSocket is not connected".to_string())?
            .send(cmd.to_string())
            .map_err(|_| "engine WebSocket send queue is closed".to_string())
    }

    pub fn begin_render(&self, job_id: &str, page: &str) -> oneshot::Receiver<Value> {
        let (tx, rx) = oneshot::channel();
        self.render_waiters
            .lock()
            .unwrap()
            .insert(format!("{job_id}@{page}"), tx);
        rx
    }

    pub fn abandon_render(&self, job_id: &str, page: &str) {
        self.render_waiters
            .lock()
            .unwrap()
            .remove(&format!("{job_id}@{page}"));
    }

    pub fn begin_op(&self, req_id: &str) -> oneshot::Receiver<Value> {
        let (tx, rx) = oneshot::channel();
        self.op_waiters
            .lock()
            .unwrap()
            .insert(req_id.to_string(), tx);
        rx
    }

    pub fn abandon_op(&self, req_id: &str) {
        self.op_waiters.lock().unwrap().remove(req_id);
    }

    pub fn begin_retry(&self, job_id: &str) -> oneshot::Receiver<Value> {
        let (tx, rx) = oneshot::channel();
        self.retry_waiters
            .lock()
            .unwrap()
            .insert(job_id.to_string(), tx);
        rx
    }

    pub fn abandon_retry(&self, job_id: &str) {
        self.retry_waiters.lock().unwrap().remove(job_id);
    }

    /// Reconnecting command pump; spawned once at boot.
    pub async fn connect_loop(self: Arc<Self>) {
        loop {
            match connect_async(&self.url).await {
                Ok((ws, _)) => {
                    info!("connected to Suiren engine at {}", self.url);
                    let (mut sink, mut stream) = ws.split();
                    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<String>();
                    *self.sink_tx.lock().unwrap() = Some(cmd_tx);
                    let status_cmd = json!({ "type": "get_manga_module_status" }).to_string();
                    let mut keepalive = tokio::time::interval(Duration::from_secs(30));
                    keepalive.tick().await;

                    loop {
                        tokio::select! {
                            cmd = cmd_rx.recv() => {
                                let Some(cmd) = cmd else { break };
                                if sink.send(Message::Text(cmd.into())).await.is_err() {
                                    break;
                                }
                            }
                            frame = stream.next() => {
                                match frame {
                                    Some(Ok(Message::Text(raw))) => self.handle_event(&raw),
                                    Some(Ok(Message::Close(_))) | Some(Err(_)) | None => break,
                                    _ => {}
                                }
                            }
                            _ = keepalive.tick() => {
                                if sink.send(Message::Text(status_cmd.clone().into())).await.is_err() {
                                    break;
                                }
                            }
                        }
                    }
                }
                Err(e) => warn!("engine WebSocket connect failed: {e}"),
            }
            *self.sink_tx.lock().unwrap() = None;
            tokio::time::sleep(Duration::from_secs(3)).await;
        }
    }

    fn handle_event(&self, raw: &str) {
        let Ok(msg) = serde_json::from_str::<Value>(raw) else {
            warn!("non-JSON engine frame");
            return;
        };
        let ty = msg.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let job_id = msg.get("job_id").and_then(|v| v.as_str()).unwrap_or("");

        match ty {
            "manga_folder_images_found" => {
                let total = msg.get("total").and_then(|v| v.as_i64()).unwrap_or(0);
                self.registry.update_if_active(job_id, |job| {
                    job.total_images = total;
                    job.status = "TRANSLATING".into();
                });
            }
            "manga_folder_image_started" => {
                self.registry.update_if_active(job_id, |job| {
                    job.status = "TRANSLATING".into();
                    // Surface the stage immediately: the first page's
                    // detector load (weight download + TRT engine build on
                    // first use) can take minutes, and without this the job
                    // sits at SUBMITTED with no stage until it finishes.
                    let idx = msg
                        .get("image_index")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0);
                    let total = msg
                        .get("total_images")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0);
                    if total > 0 {
                        job.current_stage = Some(format!("preprocess {}/{}", idx + 1, total));
                    }
                    job.current_image_path = msg
                        .get("image_path")
                        .and_then(|v| v.as_str())
                        .map(String::from);
                    job.current_image_index =
                        msg.get("image_index").and_then(|v| v.as_i64()).unwrap_or(0);
                    if let Some(t) = msg.get("total_images").and_then(|v| v.as_i64()) {
                        job.total_images = t;
                    }
                });
            }
            "manga_folder_image_progress" => {
                self.registry.update_if_active(job_id, |job| {
                    job.current_stage = Some(
                        msg.get("stage")
                            .and_then(|v| v.as_str())
                            .unwrap_or("unknown")
                            .to_string(),
                    );
                    job.current_step = msg.get("current").and_then(|v| v.as_i64()).unwrap_or(0);
                    job.current_total_steps = msg.get("total").and_then(|v| v.as_i64()).unwrap_or(0);
                    job.progress_detail = msg
                        .get("detail")
                        .and_then(|v| v.as_str())
                        .map(String::from);
                    job.current_image_path = msg
                        .get("image_path")
                        .or_else(|| msg.get("file_path"))
                        .and_then(|v| v.as_str())
                        .map(String::from)
                        .or_else(|| job.current_image_path.clone());
                    job.current_image_index = msg
                        .get("image_index")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(job.current_image_index);
                });
            }
            "manga_folder_image_complete" => {
                self.registry.update_if_active(job_id, |job| {
                    job.completed_images += 1;
                    job.current_image_index =
                        msg.get("image_index").and_then(|v| v.as_i64()).unwrap_or(0);
                });
            }
            "manga_folder_complete" => {
                let total = msg.get("total").and_then(|v| v.as_i64()).unwrap_or(0);
                let succeeded = msg.get("succeeded").and_then(|v| v.as_i64()).unwrap_or(0);
                let failed = msg.get("failed").and_then(|v| v.as_i64()).unwrap_or(0);
                let taken = self.registry.update_if_active(job_id, |job| {
                    job.total_images = total;
                    job.completed_images = succeeded;
                    job.failed_images = failed;
                    job.status = "PACKAGING".into();
                    job.current_stage = Some("packaging".into());
                });
                if !taken {
                    return;
                }
                match self.storage.package_batch(job_id) {
                    Ok(archive) => {
                        self.registry.update(job_id, |job| {
                            job.status = "COMPLETED".into();
                            job.current_stage = None;
                            job.output_path = Some(archive.to_string_lossy().into_owned());
                        });
                        info!("batch packaged: {job_id}");
                    }
                    Err(e) => {
                        self.registry.fail(job_id, &format!("Result packaging failed: {e}"));
                        warn!("batch packaging failed: {job_id}: {e}");
                    }
                }
            }
            "manga_translation_progress" => {
                if job_id.is_empty() {
                    return;
                }
                self.registry.update_if_active(job_id, |job| {
                    job.status = "TRANSLATING".into();
                    job.current_stage = Some(
                        msg.get("stage")
                            .and_then(|v| v.as_str())
                            .unwrap_or("unknown")
                            .to_string(),
                    );
                    job.current_step = msg.get("current").and_then(|v| v.as_i64()).unwrap_or(0);
                    job.current_total_steps = msg.get("total").and_then(|v| v.as_i64()).unwrap_or(0);
                    job.progress_detail = msg
                        .get("detail")
                        .and_then(|v| v.as_str())
                        .map(String::from);
                });
            }
            "manga_translation_result" => {
                if job_id.is_empty() {
                    return;
                }
                let b64 = msg
                    .get("translated_image_base64")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if b64.is_empty() {
                    self.registry.fail(
                        job_id,
                        "Suiren returned a translation result without image data",
                    );
                    return;
                }
                let bytes =
                    match base64::engine::general_purpose::STANDARD.decode(b64) {
                        Ok(b) => b,
                        Err(e) => {
                            self.registry
                                .fail(job_id, &format!("result image decode failed: {e}"));
                            return;
                        }
                    };
                let out = self.storage.results(job_id).join("translated.png");
                if let Some(parent) = out.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                if let Err(e) = std::fs::write(&out, bytes) {
                    self.registry
                        .fail(job_id, &format!("result image persist failed: {e}"));
                    return;
                }
                let done = self.registry.update_if_active(job_id, |job| {
                    job.status = "COMPLETED".into();
                    job.completed_images = 1;
                    job.total_images = 1;
                    job.output_path = Some(out.to_string_lossy().into_owned());
                    job.width = msg.get("width").and_then(|v| v.as_i64()).unwrap_or(0);
                    job.height = msg.get("height").and_then(|v| v.as_i64()).unwrap_or(0);
                });
                if done {
                    info!("single translation completed: {job_id}");
                }
            }
            "manga_translation_error" => {
                if job_id.is_empty() {
                    return;
                }
                let stage = msg.get("stage").and_then(|v| v.as_str());
                let error = msg.get("error").and_then(|v| v.as_str()).unwrap_or("Unknown Suiren error");
                let detail = match stage {
                    Some(s) if !s.is_empty() => format!("{s}: {error}"),
                    _ => error.to_string(),
                };
                let failed = self.registry.fail(job_id, &format!("Suiren translation error: {detail}"));
                warn!("engine reported error: job={job_id} failed={failed} {detail}");
            }
            "model_download_progress" => {
                // engine is lazily fetching weights (first use of a diffusion
                // model = several GB). Mirror onto the job view so the editor
                // fill toast and jobs page can show real progress instead of
                // a frozen spinner. current_step/total carry BYTES for this
                // stage only; cleared when the op finishes.
                if job_id.is_empty() {
                    return;
                }
                let file = msg
                    .get("file")
                    .and_then(Value::as_str)
                    .unwrap_or("model weights")
                    .to_string();
                let current = msg.get("current").and_then(Value::as_u64).unwrap_or(0) as i64;
                let total = msg.get("total").and_then(Value::as_u64).unwrap_or(0) as i64;
                self.registry.update(job_id, |job| {
                    job.current_stage = Some("model_download".into());
                    job.current_step = current;
                    job.current_total_steps = total;
                    job.progress_detail = Some(file);
                });
            }
            "manga_render_result" | "inpaint_region_done" | "colorize_page_done" | "bubbles_done"
            | "ocr_region_done" | "manga_stage_result" => {
                let page = msg.get("page").and_then(|v| v.as_str()).unwrap_or("");
                self.clear_model_download_stage(job_id);
                if let Some(tx) = self
                    .render_waiters
                    .lock()
                    .unwrap()
                    .remove(&format!("{job_id}@{page}"))
                {
                    let _ = tx.send(msg.clone());
                }
            }
            "manga_render_error" | "inpaint_region_error" | "colorize_page_error" | "bubbles_error"
            | "ocr_region_error" | "manga_stage_error" => {
                let page = msg.get("page").and_then(|v| v.as_str()).unwrap_or("");
                let err = msg.get("error").and_then(|v| v.as_str()).unwrap_or("engine render failed");
                self.clear_model_download_stage(job_id);
                if let Some(tx) = self
                    .render_waiters
                    .lock()
                    .unwrap()
                    .remove(&format!("{job_id}@{page}"))
                {
                    let _ = tx.send(json!({ "error": err }));
                }
            }
            "manga_page_retry_result" => {
                self.clear_model_download_stage(job_id);
                if let Some(tx) = self.retry_waiters.lock().unwrap().remove(job_id) {
                    let _ = tx.send(msg.clone());
                }
            }
            "ref_tool_result" => {
                let req_id = msg.get("req_id").and_then(Value::as_str).unwrap_or("");
                if let Some(tx) = self.op_waiters.lock().unwrap().remove(req_id) {
                    let _ = tx.send(msg.clone());
                }
            }
            "manga_page_retry_error" => {
                let err = msg
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("engine page retry failed");
                self.clear_model_download_stage(job_id);
                if let Some(tx) = self.retry_waiters.lock().unwrap().remove(job_id) {
                    let _ = tx.send(json!({ "error": err }));
                }
            }
            "translator_status" | "manga_module_progress" => {}
            "manga_module_status" => {
                *self.last_module_status.lock().unwrap() = Some(msg.clone());
                self.reconcile(&msg)
            }
            other => {
                info!("unhandled engine event: {other}");
            }
        }
    }

    /// Drop a "model_download" stage that the editor ops left behind once the
    /// op finished (a COMPLETED job must not keep advertising a download that
    /// already ended).
    fn clear_model_download_stage(&self, job_id: &str) {
        if job_id.is_empty() {
            return;
        }
        self.registry.update(job_id, |j| {
            if j.current_stage.as_deref() == Some("model_download") {
                j.current_stage = None;
                j.progress_detail = None;
                j.current_step = 0;
                j.current_total_steps = 0;
            }
        });
    }

    /// Re-sync every non-terminal job against the engine's live
    /// `active_jobs` list. Covers the engine's single event-slot being
    /// hijacked (e.g. by a dev reconnect): jobs still running on the
    /// engine resume as TRANSLATING, jobs whose results are all on disk
    /// are completed from disk, and truly orphaned jobs fail.
    fn reconcile(&self, msg: &Value) {
        let active: HashMap<String, String> = msg
            .get("active_jobs")
            .and_then(Value::as_array)
            .map(|jobs| {
                jobs.iter()
                    .filter_map(|job| {
                        let id = job.get("job_id").and_then(Value::as_str)?;
                        let stage = job
                            .get("stage")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        Some((id.to_string(), stage))
                    })
                    .collect()
            })
            .unwrap_or_default();

        let now = chrono::Utc::now();
        for job in self.registry.all() {
            if job.is_terminal() || job.status == "DRAFT" {
                // DRAFT projects wait for the user to run stages in the
                // editor; never fail them for not being engine-active.
                continue;
            }
            if let Some(stage) = active.get(&job.job_id) {
                let stage = stage.clone();
                self.registry.update(&job.job_id, |j| {
                    j.status = "TRANSLATING".into();
                    j.error_message = None;
                    if !stage.is_empty() {
                        j.current_stage = Some(stage);
                    }
                    if j.total_images == 0 {
                        j.total_images = self.storage.count_images(&self.storage.extracted(&j.job_id)) as i64;
                        j.completed_images = self.storage.count_images(&self.storage.translated(&j.job_id)) as i64;
                    }
                });
                continue;
            }

            // Not running on the engine. Freshly submitted jobs may simply
            // not have reached the engine yet — leave them alone until they
            // age out (the engine emits busy/idle status at boundaries).
            let aged = chrono::DateTime::parse_from_rfc3339(&job.updated_at)
                .map(|t| now.signed_duration_since(t.with_timezone(&chrono::Utc)).num_seconds() > 90)
                .unwrap_or(true);
            if !aged {
                continue;
            }

            if job.kind == "batch" {
                let total = self.storage.count_images(&self.storage.extracted(&job.job_id)) as i64;
                let done = self.storage.count_images(&self.storage.translated(&job.job_id)) as i64;
                if total > 0 && done >= total {
                    if let Ok(archive) = self.storage.package_batch(&job.job_id) {
                        info!(
                            "job {} recovered from disk ({} pages, archive {})",
                            job.job_id,
                            done,
                            archive.display()
                        );
                    }
                    self.registry.update(&job.job_id, |j| {
                        j.status = "COMPLETED".into();
                        j.total_images = total;
                        j.completed_images = done;
                        j.failed_images = 0;
                        j.error_message = None;
                    });
                } else {
                    self.registry.fail(&job.job_id, "Engine is no longer running this job");
                }
            } else {
                let recovered = job
                    .output_path
                    .as_ref()
                    .map(PathBuf::from)
                    .map(|p| p.is_file())
                    .unwrap_or(false);
                if recovered {
                    self.registry.update(&job.job_id, |j| {
                        j.status = "COMPLETED".into();
                        j.completed_images = 1;
                        j.error_message = None;
                    });
                } else {
                    self.registry.fail(&job.job_id, "Engine is no longer running this job");
                }
            }
        }
    }
}
