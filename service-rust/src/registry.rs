//! In-memory job registry with write-through JSON persistence
//! (<storage>/jobs.json), replacing the Java service's JPA+Postgres pair.
//! Field names match the old BatchTranslationJobResponse so the Next.js
//! web app needs no changes.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

use chrono::{SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use tracing::warn;

pub fn now_iso() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true)
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JobView {
    pub job_id: String,
    /// "batch" or "single"
    pub kind: String,
    #[serde(default)]
    pub original_filename: Option<String>,
    pub source_lang: String,
    pub target_lang: String,
    pub translator: String,
    #[serde(default)]
    pub font_family: Option<String>,
    /// BYOK: custom OpenAI-compatible endpoint overrides ({api_base,
    /// api_key, model}); persisted so page retries reuse them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_openai: Option<serde_json::Value>,
    /// Post-translation proofreading pass (LLM fixes OCR/mistranslations).
    #[serde(default)]
    pub proofread: bool,
    /// OCR backend override ("tesseract"|"mangaocr"|"ocr48px"|"ctc48px"|
    /// "native"); None = engine picks by source language. Persisted so page
    /// retries reuse the same backend.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ocr: Option<String>,
    /// Detector backend override ("rfdetr"|"paddle"|"ctd"); None = engine
    /// default (DBNet textline detection). Persisted for page retries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detector: Option<String>,
    /// Extra user instructions for the translator system prompt (persisted
    /// for page retries).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inject_prompt: Option<String>,
    /// "diffusion" => QwenEdit sidecar; None => engine default LaMa.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inpainter: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inpaint_prompt: Option<String>,
    /// Koharu-style review gate: detector-confidence bar below which areas
    /// are kept un-inpainted as manual-edit stubs. Persisted for retries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review_below: Option<f64>,
    /// Onomatopoeia/SFX detection toggle (None = engine default on). Persisted for retries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub onomatopoeia: Option<bool>,
    /// Onomatopoeia acceptance bar; None = detector built-in default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub onomatopoeia_threshold: Option<f64>,
    /// SFX style-match toggle (None = engine default on): false = onomatope
    /// ikut font global. Persisted for retries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sfx_style: Option<bool>,
    /// Censor-bar decensor pre-stage (None = engine default off). Persisted
    /// for retries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decensor: Option<bool>,
    /// Page colorization pass (Manga Light Colorizer) applied after the
    /// inpainter, before lettering (None = off). Persisted for retries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub colorize: Option<bool>,
    /// Use the uncensored Qwen-Image fine-tune for the decensor pass
    /// (None = engine default on).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decensor_uncensored: Option<bool>,
    /// Custom decensor edit prompt; None = engine default wording.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decensor_prompt: Option<String>,
    /// Er0mangaSeg segmentor for decensor bar detection (None = engine
    /// default: heuristic). Persisted for retries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decensor_seg: Option<bool>,
    /// Segmentor probability cutoff (None = engine default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decensor_seg_threshold: Option<f64>,
    /// Also repaint mosaic/pixelation censoring (None = engine default: off).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decensor_seg_mosaic: Option<bool>,
    /// Edit instruction for paper-white censor strokes (None = engine default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decensor_white_prompt: Option<String>,
    /// Gap (page px) under which separate bars are repainted as one crop
    /// (None = engine default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decensor_bar_group: Option<u32>,
    /// Selected pipeline stages for "edit only" jobs: subset of
    /// ["translate", "finish"] ("finish" = inpaint + render pass).
    /// None = full pipeline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stages: Option<Vec<String>>,
    /// Decensor edit model: "flux2_klein", "flux3_klein" or "qwen_edit"
    /// (None = engine default backend). Persisted for retries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decensor_backend: Option<String>,
    /// Optional content tags detected for the upload (WD auto-tagger or
    /// tags parsed from the archive's own ComicInfo.xml/meta.json).
    /// Shape: {source, model?, generatedAt, pagesSampled?, tags:[
    ///   {tag, score?, pages?, libraryTag?}]}. Never set automatically —
    /// only when the user asks for it (Suiren also translates non-adult
    /// manga).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tags: Option<serde_json::Value>,
    /// QUEUED | SUBMITTED | TRANSLATING | PACKAGING | COMPLETED | FAILED
    pub status: String,
    pub created_at: String,
    pub updated_at: String,
    pub total_images: i64,
    pub completed_images: i64,
    pub failed_images: i64,
    pub current_image_index: i64,
    #[serde(default)]
    pub current_image_path: Option<String>,
    #[serde(default)]
    pub current_stage: Option<String>,
    pub current_step: i64,
    pub current_total_steps: i64,
    #[serde(default)]
    pub progress_detail: Option<String>,
    #[serde(default)]
    pub error_message: Option<String>,
    pub status_url: String,
    pub result_url: String,
    /// batch: translated.zip path; single: translated.png path
    #[serde(default)]
    pub output_path: Option<String>,
    #[serde(default)]
    pub width: i64,
    #[serde(default)]
    pub height: i64,
}

impl JobView {
    pub fn is_terminal(&self) -> bool {
        self.status == "COMPLETED" || self.status == "FAILED"
    }
}

pub struct Registry {
    jobs: Mutex<HashMap<String, JobView>>,
    path: PathBuf,
}

impl Registry {
    pub fn new(path: PathBuf) -> Self {
        let jobs: HashMap<String, JobView> = match std::fs::File::open(&path) {
            Ok(file) => match serde_json::from_reader(file) {
                Ok(map) => map,
                Err(e) => {
                    // Never clobber an index we could not parse: keep the
                    // unreadable copy next to it for forensics, start empty,
                    // and let the first real mutation persist on top.
                    let bad = path.with_extension("json.bad");
                    let _ = std::fs::rename(&path, &bad);
                    warn!("jobs index unreadable ({}), kept as {:?}, starting empty", e, bad);
                    HashMap::new()
                }
            },
            Err(_) => HashMap::new(),
        };
        // Non-terminal jobs are kept as-is: on WS (re)connect the Suiren
        // client reconciles them against the engine's live active_jobs
        // (resume / complete-from-disk / fail) instead of blindly failing.
        // NOTE: no persist() here — boot must never rewrite the index.
        Self {
            jobs: Mutex::new(jobs),
            path,
        }
    }

    fn persist(&self) {
        let jobs = self.jobs.lock().unwrap();
        let tmp = self.path.with_extension("json.tmp");
        if let Ok(file) = std::fs::File::create(&tmp) {
            if serde_json::to_writer_pretty(file, &*jobs).is_ok() {
                let _ = std::fs::rename(&tmp, &self.path);
            } else {
                let _ = std::fs::remove_file(&tmp);
            }
        }
    }

    pub fn insert(&self, job: JobView) {
        self.jobs.lock().unwrap().insert(job.job_id.clone(), job);
        self.persist();
    }

    /// Remove a job from the registry (used by the delete endpoint).
    pub fn remove(&self, job_id: &str) -> bool {
        let removed = self.jobs.lock().unwrap().remove(job_id).is_some();
        if removed {
            self.persist();
        }
        removed
    }

    pub fn get(&self, job_id: &str) -> Option<JobView> {
        self.jobs.lock().unwrap().get(job_id).cloned()
    }

    pub fn all(&self) -> Vec<JobView> {
        self.jobs.lock().unwrap().values().cloned().collect()
    }

    pub fn update<F: FnOnce(&mut JobView)>(
        &self,
        job_id: &str,
        f: F,
    ) -> bool {
        let mut jobs = self.jobs.lock().unwrap();
        match jobs.get_mut(job_id) {
            Some(job) => {
                f(job);
                job.updated_at = now_iso();
                self.persist_locked(&jobs);
                true
            }
            None => false,
        }
    }

    /// Update only when the job is not already terminal.
    pub fn update_if_active<F: FnOnce(&mut JobView)>(
        &self,
        job_id: &str,
        f: F,
    ) -> bool {
        let mut jobs = self.jobs.lock().unwrap();
        match jobs.get_mut(job_id) {
            Some(job) if !job.is_terminal() => {
                f(job);
                job.updated_at = now_iso();
                self.persist_locked(&jobs);
                true
            }
            _ => false,
        }
    }

    pub fn fail(&self, job_id: &str, message: &str) -> bool {
        self.update_if_active(job_id, |job| {
            job.status = "FAILED".into();
            job.error_message = Some(message.into());
        })
    }

    fn persist_locked(&self, jobs: &HashMap<String, JobView>) {
        let tmp = self.path.with_extension("json.tmp");
        if let Ok(file) = std::fs::File::create(&tmp) {
            if serde_json::to_writer_pretty(file, jobs).is_ok() {
                let _ = std::fs::rename(&tmp, &self.path);
            } else {
                let _ = std::fs::remove_file(&tmp);
            }
        }
    }

}