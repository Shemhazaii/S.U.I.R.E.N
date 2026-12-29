//! HTTP handlers for the project Visual Reference Library + coloring
//! workspace (docs/color-reference-system.md). All routes are under
//! /api/v1/visual/{jobId}/… and follow the existing job conventions
//! (safe-name validation, serve_file for binaries, engine round-trips
//! through the Suiren WS bridge with explicit timeouts).

use std::time::Duration;

use axum::body::Bytes;
use laravel::http::UploadedFile;
use laravel::prelude::*;
use serde_json::{Value, json};
use tokio::time::timeout;
use tracing::warn;

use crate::handlers::{error, is_safe_name, ok_json, serve_file};
use crate::registry::Registry;
use crate::services::suiren::Suiren;
use crate::storage::Storage;
use crate::visual::{
    crop_color, normalize_hex, same_color, build_prompt, latest_canonical, parse_body, Conflict,
    Garment, GarmentAttr, PaletteEntry, Reference, RefRect, ColorAttribute, ColorJob, ColorOutput,
    Outfit, VisualStore, ATTR_STATUSES, GARMENT_ATTR_KEYS, GARMENT_CATEGORIES, OUTFIT_STATUSES,
    REF_CATEGORIES,
};

const MAX_REF_BYTES: u64 = 25 * 1024 * 1024;
/// One scan page can propose a lot of boxes; past this the extra ones are
/// noise the user would have to click through anyway.
const MAX_SCAN_APPLY: usize = 40;

// ---------------------------------------------------------------- helpers

/// Engine reference-library tool round-trip (crop / palette / compose).
/// The engine is single-threaded for jobs, but ref_tool ops are quick
/// pixel work; the timeout only covers queueing behind a running job.
async fn engine_op(suiren: &Suiren, mut cmd: Value, secs: u64) -> Result<Value, String> {
    let req_id = uuid::Uuid::new_v4().to_string();
    cmd["req_id"] = json!(req_id);
    let rx = suiren.begin_op(&req_id);
    if let Err(e) = suiren.send(cmd) {
        suiren.abandon_op(&req_id);
        return Err(format!("dispatch failed: {e}"));
    }
    match timeout(Duration::from_secs(secs), rx).await {
        Ok(Ok(msg)) => {
            if msg.get("ok").and_then(Value::as_bool) == Some(true) {
                Ok(msg)
            } else {
                Err(msg
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("engine ref_tool failed")
                    .to_string())
            }
        }
        Ok(Err(_)) => Err("interrupted".into()),
        Err(_) => {
            suiren.abandon_op(&req_id);
            Err("engine ref_tool timed out".into())
        }
    }
}

fn project_exists(registry: &Registry, job_id: &str) -> bool {
    matches!(registry.get(job_id), Some(job) if job.kind == "batch"
        && matches!(job.status.as_str(), "COMPLETED" | "FAILED" | "DRAFT"))
}

fn bad_request(msg: impl Into<String>) -> Response {
    error(StatusCode::BAD_REQUEST, msg)
}

fn serde_err(e: std::io::Error) -> Response {
    error(StatusCode::INTERNAL_SERVER_ERROR, format!("storage: {e}"))
}

/// Run the palette tool for a stored image file and attach the result to
/// the reference (best effort: the library works without palettes).
async fn attach_palette(suiren: &Suiren, storage: &Storage, visual: &VisualStore, job_id: &str, r: &mut Reference) {
    let path = visual.images_dir(job_id).join(&r.file);
    let Some(rel) = storage.engine_rel(&path) else {
        return;
    };
    match engine_op(suiren, json!({"type": "ref_tool", "op": "palette", "path": rel}), 60).await {
        Ok(msg) => {
            r.palette = msg
                .get("palette")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|p| {
                            Some(PaletteEntry {
                                hex: p.get("hex")?.as_str()?.to_string(),
                                share: p.get("share")?.as_f64()?,
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
        }
        Err(e) => warn!("palette for {} failed: {e}", r.id),
    }
}

// ---------------------------------------------------------------- library

pub async fn get_library(
    visual: Inject<VisualStore>,
    Params(job_id): Params<String>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) {
        return Ok(bad_request("Invalid job id"));
    }
    let doc = visual.library(&job_id);
    Ok(ok_json(json!({ "refs": doc.refs })))
}

#[allow(non_snake_case)]
#[laravel::input]
#[validate(anyone)]
pub struct RefUploadForm {
    #[validate(required, extensions("jpg", "jpeg", "png", "webp", "bmp"))]
    pub file: UploadedFile,
    pub category: Option<String>,
    pub characterId: Option<String>,
    pub outfitId: Option<String>,
    pub garmentId: Option<String>,
    pub notes: Option<String>,
}

pub async fn upload_ref(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    visual: Inject<VisualStore>,
    registry: Inject<Registry>,
    Params(job_id): Params<String>,
    Valid(form): Valid<RefUploadForm>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !project_exists(&registry, &job_id) {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let category = form
        .category
        .clone()
        .unwrap_or_else(|| "page".into())
        .trim()
        .to_ascii_lowercase();
    if !REF_CATEGORIES.contains(&category.as_str()) {
        return Ok(bad_request(format!(
            "category must be one of {}",
            REF_CATEGORIES.join(", ")
        )));
    }
    if form.file.size() > MAX_REF_BYTES {
        return Ok(bad_request("reference image exceeds 25 MB"));
    }
    let dir = visual.images_dir(&job_id);
    if let Err(e) = std::fs::create_dir_all(&dir) {
        return Ok(serde_err(e));
    }
    let mut doc = visual.library(&job_id);
    let id = visual.new_ref_id(&job_id);
    let file = format!("{id}.{}", form.file.client_extension().unwrap_or("png"));
    if let Err(e) = std::fs::copy(form.file.path(), dir.join(&file)) {
        return Ok(serde_err(e));
    }
    let mut r = Reference {
        id: id.clone(),
        category,
        file,
        character_id: form.characterId.filter(|s| !s.is_empty()),
        outfit_id: form.outfitId.filter(|s| !s.is_empty()),
        garment_id: form.garmentId.filter(|s| !s.is_empty()),
        source_ref_id: None,
        source_rect: None,
        notes: form.notes.unwrap_or_default(),
        palette: Vec::new(),
        created_at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0),
    };
    attach_palette(&suiren, &storage, &visual, &job_id, &mut r).await;
    doc.refs.push(r.clone());
    if let Err(e) = visual.save_library(&job_id, &doc) {
        return Ok(serde_err(e));
    }
    Ok(ok_json(json!({ "ref": r })))
}

pub async fn get_ref_image(
    visual: Inject<VisualStore>,
    Params((job_id, ref_id)): Params<(String, String)>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&ref_id) {
        return Ok(bad_request("Invalid id"));
    }
    let Some(r) = visual.get_ref(&job_id, &ref_id) else {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    };
    if !is_safe_name(&r.file) {
        return Ok(bad_request("Invalid file"));
    }
    Ok(serve_file(&visual.images_dir(&job_id).join(&r.file), Some("no-store")))
}

pub async fn update_ref(
    visual: Inject<VisualStore>,
    Params((job_id, ref_id)): Params<(String, String)>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&ref_id) {
        return Ok(bad_request("Invalid id"));
    }
    let form = parse_body(&body);
    let mut doc = visual.library(&job_id);
    let Some(r) = doc.refs.iter_mut().find(|r| r.id == ref_id) else {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    };
    if let Some(c) = form.get("category").and_then(Value::as_str) {
        let c = c.trim().to_ascii_lowercase();
        if !REF_CATEGORIES.contains(&c.as_str()) {
            return Ok(bad_request("unknown category"));
        }
        r.category = c;
    }
    if let Some(ch) = form.get("characterId").and_then(Value::as_str) {
        r.character_id = (!ch.is_empty()).then(|| ch.to_string());
    }
    if let Some(of) = form.get("outfitId").and_then(Value::as_str) {
        r.outfit_id = (!of.is_empty()).then(|| of.to_string());
    }
    if let Some(gm) = form.get("garmentId").and_then(Value::as_str) {
        r.garment_id = (!gm.is_empty()).then(|| gm.to_string());
    }
    if let Some(n) = form.get("notes").and_then(Value::as_str) {
        r.notes = n.to_string();
    }
    let r = r.clone();
    if let Err(e) = visual.save_library(&job_id, &doc) {
        return Ok(serde_err(e));
    }
    Ok(ok_json(json!({ "ref": r })))
}

pub async fn delete_ref(
    visual: Inject<VisualStore>,
    Params((job_id, ref_id)): Params<(String, String)>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&ref_id) {
        return Ok(bad_request("Invalid id"));
    }
    let mut doc = visual.library(&job_id);
    let Some(pos) = doc.refs.iter().position(|r| r.id == ref_id) else {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    };
    let r = doc.refs.remove(pos);
    if is_safe_name(&r.file) {
        let _ = std::fs::remove_file(visual.images_dir(&job_id).join(&r.file));
    }
    // crops keep their lineage id; the UI shows the source as removed.
    if let Err(e) = visual.save_library(&job_id, &doc) {
        return Ok(serde_err(e));
    }
    Ok(ok_json(json!({ "deleted": ref_id })))
}

pub async fn crop_ref(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    visual: Inject<VisualStore>,
    Params((job_id, ref_id)): Params<(String, String)>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&ref_id) {
        return Ok(bad_request("Invalid id"));
    }
    let form = parse_body(&body);
    let (x, y, w, h) = (
        form.get("x").and_then(Value::as_u64).unwrap_or(0) as u32,
        form.get("y").and_then(Value::as_u64).unwrap_or(0) as u32,
        form.get("w").and_then(Value::as_u64).unwrap_or(0) as u32,
        form.get("h").and_then(Value::as_u64).unwrap_or(0) as u32,
    );
    if w < 8 || h < 8 || w > 8192 || h > 8192 {
        return Ok(bad_request("crop too small or too large"));
    }
    let category = form
        .get("category")
        .and_then(Value::as_str)
        .unwrap_or("character")
        .trim()
        .to_ascii_lowercase();
    if !REF_CATEGORIES.contains(&category.as_str()) {
        return Ok(bad_request("unknown category"));
    }
    let mut doc = visual.library(&job_id);
    let Some(source) = doc.refs.iter().find(|r| r.id == ref_id) else {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    };
    if !is_safe_name(&source.file) {
        return Ok(bad_request("Invalid file"));
    }
    let src_rel = match storage.engine_rel(&visual.images_dir(&job_id).join(&source.file)) {
        Some(p) => p,
        None => return Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "path outside storage")),
    };
    let id = visual.new_ref_id(&job_id);
    let out_rel = match storage.engine_rel(&visual.images_dir(&job_id).join(format!("{id}.png"))) {
        Some(p) => p,
        None => return Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "path outside storage")),
    };
    if let Err(e) = engine_op(
        &suiren,
        json!({"type": "ref_tool", "op": "crop", "path": src_rel, "out": out_rel,
               "x": x, "y": y, "w": w, "h": h}),
        60,
    )
    .await
    {
        return Ok(error(StatusCode::BAD_GATEWAY, e));
    }
    let mut r = Reference {
        id: id.clone(),
        category,
        file: format!("{id}.png"),
        character_id: form
            .get("characterId")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string()),
        outfit_id: form
            .get("outfitId")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string()),
        garment_id: form
            .get("garmentId")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string()),
        // source preservation: the crop remembers its parent + rect, the
        // parent file is never modified.
        source_ref_id: Some(source.id.clone()),
        source_rect: Some(RefRect { x, y, w, h }),
        notes: form
            .get("notes")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        palette: Vec::new(),
        created_at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0),
    };
    attach_palette(&suiren, &storage, &visual, &job_id, &mut r).await;
    doc.refs.push(r.clone());
    if let Err(e) = visual.save_library(&job_id, &doc) {
        return Ok(serde_err(e));
    }
    Ok(ok_json(json!({ "ref": r })))
}

pub async fn palette_ref(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    visual: Inject<VisualStore>,
    Params((job_id, ref_id)): Params<(String, String)>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&ref_id) {
        return Ok(bad_request("Invalid id"));
    }
    let mut doc = visual.library(&job_id);
    let Some(r) = doc.refs.iter_mut().find(|r| r.id == ref_id) else {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    };
    if !is_safe_name(&r.file) {
        return Ok(bad_request("Invalid file"));
    }
    let mut r = r.clone();
    attach_palette(&suiren, &storage, &visual, &job_id, &mut r).await;
    if let Some(rm) = doc.refs.iter_mut().find(|x| x.id == ref_id) {
        rm.palette = r.palette.clone();
    }
    if let Err(e) = visual.save_library(&job_id, &doc) {
        return Ok(serde_err(e));
    }
    Ok(ok_json(json!({ "palette": r.palette })))
}

// ---------------------------------------------------------------- characters

pub async fn get_characters(
    visual: Inject<VisualStore>,
    Params(job_id): Params<String>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) {
        return Ok(bad_request("Invalid job id"));
    }
    let doc = visual.characters(&job_id);
    let outfits = visual.outfits(&job_id);
    let chars: Vec<Value> = doc
        .characters
        .iter()
        .map(|c| {
            json!({
                "id": c.id, "name": c.name, "notes": c.notes,
                "attributes": c.attributes,
                "outfits": outfits.outfits.iter().filter(|o| o.character_id == c.id)
                    .cloned().collect::<Vec<_>>(),
            })
        })
        .collect();
    Ok(ok_json(json!({ "characters": chars, "conflicts": doc.conflicts })))
}

pub async fn create_character(
    visual: Inject<VisualStore>,
    Params(job_id): Params<String>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) {
        return Ok(bad_request("Invalid job id"));
    }
    let form = parse_body(&body);
    let name = form
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.chars().count() <= 80)
        .unwrap_or("Character");
    let mut doc = visual.characters(&job_id);
    let id = visual.new_character_id(&job_id);
    let c = crate::visual::Character {
        id: id.clone(),
        name: name.to_string(),
        notes: form
            .get("notes")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        attributes: Default::default(),
        created_at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0),
    };
    doc.characters.push(c.clone());
    if let Err(e) = visual.save_characters(&job_id, &doc) {
        return Ok(serde_err(e));
    }
    Ok(ok_json(json!({ "character": c })))
}

pub async fn update_character(
    visual: Inject<VisualStore>,
    Params((job_id, ch_id)): Params<(String, String)>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&ch_id) {
        return Ok(bad_request("Invalid id"));
    }
    let form = parse_body(&body);
    let mut doc = visual.characters(&job_id);
    let Some(c) = doc.characters.iter_mut().find(|c| c.id == ch_id) else {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    };
    if let Some(n) = form.get("name").and_then(Value::as_str).map(str::trim) {
        if !n.is_empty() {
            c.name = n.chars().take(80).collect();
        }
    }
    if let Some(n) = form.get("notes").and_then(Value::as_str) {
        c.notes = n.to_string();
    }
    // attribute updates are EXPLICIT transitions; the server never
    // promotes inferred to verified on its own (spec 4.2).
    if let Some(ups) = form.get("attributes").and_then(Value::as_array) {
        for up in ups {
            let Some(key) = up.get("key").and_then(Value::as_str).map(|s| {
                s.trim()
                    .chars()
                    .filter(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-'))
                    .take(40)
                    .collect::<String>()
            }) else {
                continue;
            };
            if key.is_empty() {
                continue;
            }
            let status = up
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .trim()
                .to_ascii_lowercase();
            if !ATTR_STATUSES.contains(&status.as_str()) {
                return Ok(bad_request(format!("attribute status must be one of {}", ATTR_STATUSES.join(", "))));
            }
            let hex = up
                .get("hex")
                .and_then(Value::as_str)
                .and_then(normalize_hex);
            if hex.is_none() && status != "unknown" {
                return Ok(bad_request("verified/inferred attributes need a hex color"));
            }
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            let src_ref = up
                .get("sourceRefId")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string());
            let current = c.attributes.get(&key).cloned();
            match (current, &status) {
                // verified must never be silently overwritten: a
                // conflicting proposal becomes a reviewable conflict.
                (Some(cur), s) if cur.status == "verified" && s != "verified" => {
                    if let (Some(curhex), Some(newhex)) = (cur.hex.as_deref(), hex.as_deref()) {
                        if !same_color(curhex, newhex) {
                            doc.conflicts.push(Conflict {
                                id: format!("cf-{:x}", now),
                                entity: "character".into(),
                                entity_id: ch_id.clone(),
                                key: key.clone(),
                                verified_hex: curhex.to_string(),
                                candidate_hex: newhex.to_string(),
                                source_ref_id: src_ref,
                                created_at: now,
                                resolved: false,
                            });
                            continue;
                        }
                    }
                    // non-conflicting evidence: keep verified, refresh provenance
                    c.attributes.insert(
                        key.clone(),
                        ColorAttribute {
                            status: "verified".into(),
                            hex: cur.hex.clone(),
                            source_ref_id: src_ref.or(cur.source_ref_id),
                            confidence: up.get("confidence").and_then(Value::as_f64).or(cur.confidence),
                            updated_at: now,
                        },
                    );
                }
                _ => {
                    c.attributes.insert(
                        key.clone(),
                        ColorAttribute {
                            status,
                            hex,
                            source_ref_id: src_ref,
                            confidence: up.get("confidence").and_then(Value::as_f64),
                            updated_at: now,
                        },
                    );
                }
            }
        }
    }
    let cval = json!(&*c);
    let open_conflicts = doc.conflicts.iter().filter(|cf| !cf.resolved).count();
    if let Err(e) = visual.save_characters(&job_id, &doc) {
        return Ok(serde_err(e));
    }
    Ok(ok_json(json!({ "character": cval, "conflicts": open_conflicts })))
}

pub async fn delete_character(
    visual: Inject<VisualStore>,
    Params((job_id, ch_id)): Params<(String, String)>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&ch_id) {
        return Ok(bad_request("Invalid id"));
    }
    let mut doc = visual.characters(&job_id);
    let Some(pos) = doc.characters.iter().position(|c| c.id == ch_id) else {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    };
    doc.characters.remove(pos);
    // outfits of this character go with it; refs keep their (now dangling)
    // character id so image associations survive for re-linking.
    let mut outfits = visual.outfits(&job_id);
    outfits.outfits.retain(|o| o.character_id != ch_id);
    let _ = visual.save_outfits(&job_id, &outfits);
    if let Err(e) = visual.save_characters(&job_id, &doc) {
        return Ok(serde_err(e));
    }
    Ok(ok_json(json!({ "deleted": ch_id })))
}

pub async fn resolve_conflict(
    visual: Inject<VisualStore>,
    Params((job_id, cf_id)): Params<(String, String)>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&cf_id) {
        return Ok(bad_request("Invalid id"));
    }
    let form = parse_body(&body);
    let choice = form
        .get("choice")
        .and_then(Value::as_str)
        .unwrap_or("keep")
        .trim()
        .to_ascii_lowercase();
    let mut doc = visual.characters(&job_id);
    let Some(cf) = doc.conflicts.iter_mut().find(|c| c.id == cf_id) else {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    };
    if cf.resolved {
        return Ok(ok_json(json!({ "conflict": cf, "note": "already resolved" })));
    }
    match choice.as_str() {
        "keep" => cf.resolved = true,
        "replace" => {
            // adopting the candidate is an EXPLICIT user decision; the new
            // value becomes the verified one and history stays visible.
            if let Some(c) = doc
                .characters
                .iter_mut()
                .find(|c| c.id == cf.entity_id && cf.entity == "character")
            {
                c.attributes.insert(
                    cf.key.clone(),
                    ColorAttribute {
                        status: "verified".into(),
                        hex: Some(cf.candidate_hex.clone()),
                        source_ref_id: cf.source_ref_id.clone(),
                        confidence: None,
                        updated_at: std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_secs() as i64)
                            .unwrap_or(0),
                    },
                );
            }
            cf.resolved = true;
        }
        _ => return Ok(bad_request("choice must be keep or replace")),
    }
    let cfv = json!(&*cf);
    if let Err(e) = visual.save_characters(&job_id, &doc) {
        return Ok(serde_err(e));
    }
    Ok(ok_json(json!({ "conflict": cfv })))
}

// ---------------------------------------------------------------- outfits

pub async fn get_outfits(
    visual: Inject<VisualStore>,
    Params(job_id): Params<String>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) {
        return Ok(bad_request("Invalid job id"));
    }
    let doc = visual.outfits(&job_id);
    Ok(ok_json(json!({ "outfits": doc.outfits })))
}

fn garment_from(v: &Value, visual: &VisualStore, job_id: &str) -> Option<Garment> {
    let name = v.get("name").and_then(Value::as_str).map(str::trim)?;
    if name.is_empty() {
        return None;
    }
    let hex = v
        .get("hex")
        .and_then(Value::as_str)
        .and_then(normalize_hex);
    let status = v
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or(if hex.is_some() { "inferred" } else { "unknown" })
        .trim()
        .to_ascii_lowercase();
    let status = if ATTR_STATUSES.contains(&status.as_str()) {
        status
    } else {
        "unknown".into()
    };
    let category = v
        .get("category")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|c| GARMENT_CATEGORIES.contains(&c.as_str()));
    let subtype = v
        .get("subtype")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.chars().take(40).collect::<String>());
    // structured attributes: free-form keys (same shape as character
    // attributes), each with its own status. A status without a value is
    // meaningless and degrades to unknown — unknown is never a guess.
    let attrs = v
        .get("attrs")
        .and_then(Value::as_object)
        .map(|m| {
            m.iter()
                .filter_map(|(k, av)| {
                    let key: String = k.trim().to_ascii_lowercase().chars().take(40).collect();
                    if key.is_empty()
                        || !key
                            .bytes()
                            .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
                    {
                        return None;
                    }
                    let value = av
                        .get("value")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|s| s.chars().take(80).collect::<String>());
                    let raw = av
                        .get("status")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown")
                        .trim()
                        .to_ascii_lowercase();
                    let status = if value.is_none() {
                        "unknown".to_string()
                    } else if ATTR_STATUSES.contains(&raw.as_str()) && raw != "unknown" {
                        raw
                    } else {
                        "unknown".into()
                    };
                    Some((
                        key,
                        GarmentAttr {
                            confidence: av.get("confidence").and_then(Value::as_f64).map(|c| c.clamp(0.0, 1.0)),
                            source_ref_id: av
                                .get("sourceRefId")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .map(|s| s.to_string()),
                            value,
                            status,
                        },
                    ))
                })
                .collect()
        })
        .unwrap_or_default();
    // clients echo gid back on full-replacement saves; new rows get one.
    let gid = v
        .get("gid")
        .and_then(Value::as_str)
        .filter(|s| is_safe_name(s))
        .map(|s| s.to_string())
        .unwrap_or_else(|| visual.new_garment_id(job_id));
    Some(Garment {
        name: name.chars().take(60).collect(),
        gid: Some(gid),
        category,
        subtype,
        hex,
        status,
        source_ref_id: v
            .get("sourceRefId")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string()),
        attrs,
        notes: v.get("notes").and_then(Value::as_str).unwrap_or("").to_string(),
    })
}

/// outfit.status is a user-review flag; machine suggestions arrive as
/// `candidate` and only the user flips them to `confirmed` (spec 6/7).
fn outfit_status_from(v: &Value, current: &str) -> String {
    match v.get("status").and_then(Value::as_str) {
        Some(s) if OUTFIT_STATUSES.contains(&s.trim().to_ascii_lowercase().as_str()) => {
            s.trim().to_ascii_lowercase()
        }
        _ => current.to_string(),
    }
}

pub async fn create_outfit(
    visual: Inject<VisualStore>,
    Params(job_id): Params<String>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) {
        return Ok(bad_request("Invalid job id"));
    }
    let form = parse_body(&body);
    let character_id = form.get("characterId").and_then(Value::as_str).unwrap_or("");
    if !is_safe_name(character_id) {
        return Ok(bad_request("unknown characterId"));
    }
    if !visual
        .characters(&job_id)
        .characters
        .iter()
        .any(|c| c.id == character_id)
    {
        return Ok(bad_request("unknown characterId"));
    }
    let mut doc = visual.outfits(&job_id);
    let id = visual.new_outfit_id(&job_id);
    let o = Outfit {
        id: id.clone(),
        character_id: character_id.to_string(),
        name: form
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Outfit")
            .chars()
            .take(80)
            .collect(),
        garments: form
            .get("garments")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|g| garment_from(g, &visual, &job_id)).collect())
            .unwrap_or_default(),
        status: outfit_status_from(&form, "confirmed"),
        source_page: form
            .get("sourcePage")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string()),
        scene_notes: form
            .get("sceneNotes")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        created_at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0),
    };
    doc.outfits.push(o.clone());
    if let Err(e) = visual.save_outfits(&job_id, &doc) {
        return Ok(serde_err(e));
    }
    Ok(ok_json(json!({ "outfit": o })))
}

pub async fn update_outfit(
    visual: Inject<VisualStore>,
    Params((job_id, of_id)): Params<(String, String)>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&of_id) {
        return Ok(bad_request("Invalid id"));
    }
    let form = parse_body(&body);
    let mut doc = visual.outfits(&job_id);
    let Some(o) = doc.outfits.iter_mut().find(|o| o.id == of_id) else {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    };
    if let Some(n) = form.get("name").and_then(Value::as_str).map(str::trim) {
        if !n.is_empty() {
            o.name = n.chars().take(80).collect();
        }
    }
    if let Some(s) = form.get("sceneNotes").and_then(Value::as_str) {
        o.scene_notes = s.to_string();
    }
    if let Some(g) = form.get("garments").and_then(Value::as_array) {
        o.garments = g.iter().filter_map(|g| garment_from(g, &visual, &job_id)).collect();
    }
    o.status = outfit_status_from(&form, &o.status);
    if let Some(sp) = form.get("sourcePage").and_then(Value::as_str) {
        if !sp.is_empty() {
            o.source_page = Some(sp.to_string());
        }
    }
    let oval = json!(&*o);
    if let Err(e) = visual.save_outfits(&job_id, &doc) {
        return Ok(serde_err(e));
    }
    Ok(ok_json(json!({ "outfit": oval })))
}

pub async fn delete_outfit(
    visual: Inject<VisualStore>,
    Params((job_id, of_id)): Params<(String, String)>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&of_id) {
        return Ok(bad_request("Invalid id"));
    }
    let mut doc = visual.outfits(&job_id);
    let Some(pos) = doc.outfits.iter().position(|o| o.id == of_id) else {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    };
    doc.outfits.remove(pos);
    if let Err(e) = visual.save_outfits(&job_id, &doc) {
        return Ok(serde_err(e));
    }
    Ok(ok_json(json!({ "deleted": of_id })))
}

// ---------------------------------------------------------------- canonical

pub async fn get_canonical(
    visual: Inject<VisualStore>,
    Params(job_id): Params<String>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) {
        return Ok(bad_request("Invalid job id"));
    }
    let doc = visual.canonical(&job_id);
    Ok(ok_json(json!({ "versions": doc.versions })))
}

/// Build a canonical reference board for one character: compose the
/// selected references (+ verified swatch strip) into ONE image, store it
/// as a new library reference and a new version. Generated manga pages are
/// never canonical inputs unless the user registered them as references
/// first (Part 6.2 — no silent drift).
pub async fn build_canonical(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    visual: Inject<VisualStore>,
    Params(job_id): Params<String>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) {
        return Ok(bad_request("Invalid job id"));
    }
    let form = parse_body(&body);
    let ch_id = form.get("characterId").and_then(Value::as_str).unwrap_or("");
    if !is_safe_name(ch_id) {
        return Ok(bad_request("unknown characterId"));
    }
    let chars = visual.characters(&job_id);
    let Some(ch) = chars.characters.iter().find(|c| c.id == ch_id) else {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    };
    let ref_ids: Vec<String> = form
        .get("refIds")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    if ref_ids.is_empty() || ref_ids.len() > 6 {
        return Ok(bad_request("refIds needs 1..=6 references"));
    }
    let lib = visual.library(&job_id);
    let mut items: Vec<Value> = Vec::new();
    for rid in &ref_ids {
        let Some(r) = lib.refs.iter().find(|r| &r.id == rid) else {
            return Ok(bad_request(format!("unknown refId {rid}")));
        };
        if !is_safe_name(&r.file) {
            return Ok(bad_request("Invalid file"));
        }
        let path = match storage.engine_rel(&visual.images_dir(&job_id).join(&r.file)) {
            Some(p) => p,
            None => return Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "path outside storage")),
        };
        items.push(json!({"path": path}));
    }
    // verified colors ride the board as exact swatches (color lock).
    let mut swatches: Vec<String> = Vec::new();
    if let Some(oid) = form.get("outfitId").and_then(Value::as_str) {
        if let Some(of) = visual
            .outfits(&job_id)
            .outfits
            .iter()
            .find(|o| o.id == oid && o.character_id == ch_id)
        {
            swatches.extend(
                of.garments
                    .iter()
                    .filter(|g| g.status == "verified")
                    .filter_map(|g| g.hex.clone()),
            );
        }
    }
    swatches.extend(
        ch.attributes
            .values()
            .filter(|a| a.status == "verified")
            .filter_map(|a| a.hex.clone()),
    );
    let mut versions = visual.canonical(&job_id);
    let version = latest_canonical(&versions, ch_id)
        .map(|v| v.version + 1)
        .unwrap_or(1);
    let file = format!("canonical-{}-v{version}.png", ch_id);
    if !is_safe_name(&file) {
        return Ok(bad_request("Invalid ids"));
    }
    let out_rel = match storage.engine_rel(&visual.images_dir(&job_id).join(&file)) {
        Some(p) => p,
        None => return Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "path outside storage")),
    };
    if let Err(e) = engine_op(
        &suiren,
        json!({"type": "ref_tool", "op": "compose", "items": items, "swatches": swatches, "out": out_rel}),
        120,
    )
    .await
    {
        return Ok(error(StatusCode::BAD_GATEWAY, e));
    }
    let ref_id = visual.new_ref_id(&job_id);
    let mut r = Reference {
        id: ref_id.clone(),
        category: "character".into(),
        file,
        character_id: Some(ch_id.to_string()),
        outfit_id: form.get("outfitId").and_then(Value::as_str).map(|s| s.to_string()),
        garment_id: None,
        source_ref_id: None,
        source_rect: None,
        notes: format!("canonical v{version} for {} (built from {} refs)", ch.name, ref_ids.len()),
        palette: Vec::new(),
        created_at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0),
    };
    attach_palette(&suiren, &storage, &visual, &job_id, &mut r).await;
    let mut lib = visual.library(&job_id);
    lib.refs.push(r.clone());
    versions.versions.push(crate::visual::CanonicalVersion {
        version,
        character_id: ch_id.to_string(),
        ref_id: ref_id.clone(),
        built_from: ref_ids.clone(),
        created_at: r.created_at,
    });
    if let Err(e) = visual.save_library(&job_id, &lib) {
        return Ok(serde_err(e));
    }
    if let Err(e) = visual.save_canonical(&job_id, &versions) {
        return Ok(serde_err(e));
    }
    Ok(ok_json(json!({
        "ref": r,
        "version": crate::visual::CanonicalVersion {
            version, character_id: ch_id.to_string(), ref_id, built_from: ref_ids, created_at: r.created_at
        },
    })))
}

// ---------------------------------------------------------------- coloring

pub async fn get_color_jobs(
    visual: Inject<VisualStore>,
    Params(job_id): Params<String>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) {
        return Ok(bad_request("Invalid job id"));
    }
    let doc = visual.color_jobs(&job_id);
    Ok(ok_json(json!({ "jobs": doc.jobs })))
}

pub async fn get_colorout_image(
    visual: Inject<VisualStore>,
    Params((job_id, file)): Params<(String, String)>,
) -> laravel::Result<Response> {
    // colorout files live under results/<job>/colorout — served through
    // the storage root, same rule as other job images. no-store because
    // regeneration reuses nothing but the UI compares fresh copies.
    if !is_safe_name(&job_id) || !is_safe_name(&file) {
        return Ok(bad_request("Invalid id"));
    }
    Ok(serve_file(
        &visual.root.join("results").join(&job_id).join("colorout").join(&file),
        Some("no-store"),
    ))
}

/// Resolve + compose the color reference for one coloring task and run
/// the fixed FLUX.2-klein-base-9B + mngclranm pass. The engine writes an
/// independent generation under colorout/; nothing existing is touched.
async fn run_coloring(
    suiren: &Suiren,
    storage: &Storage,
    visual: &VisualStore,
    job_id: &str,
    cj: &mut ColorJob,
) -> Result<Value, Response> {
    // The target must have a lettering-free background (inpaint done).
    let results = storage.results(job_id);
    let bg = ["translated/backgrounds", "backgrounds"]
        .iter()
        .map(|d| results.join(d).join(format!("{}.png", cj.page)))
        .find(|p| p.is_file())
        .ok_or_else(|| error(StatusCode::CONFLICT, "page has no background yet — run inpaint first"))?;
    cj.target_rel = storage
        .engine_rel(&bg)
        .ok_or_else(|| error(StatusCode::INTERNAL_SERVER_ERROR, "path outside storage"))?;

    let lib = visual.library(job_id);
    let mut items: Vec<Value> = Vec::new();
    let board_rel: Option<String>;
    if cj.reference_ids.len() > 1 {
        for rid in &cj.reference_ids {
            let Some(r) = lib.refs.iter().find(|r| &r.id == rid) else {
                return Err(bad_request(format!("unknown refId {rid}")));
            };
            if !is_safe_name(&r.file) {
                return Err(bad_request("Invalid file"));
            }
            let path = storage
                .engine_rel(&visual.images_dir(job_id).join(&r.file))
                .ok_or_else(|| error(StatusCode::INTERNAL_SERVER_ERROR, "path outside storage"))?;
            items.push(json!({"path": path}));
        }
        let board = visual.boards_dir(job_id).join(format!("{}-board.png", cj.id));
        board_rel = Some(
            storage
                .engine_rel(&board)
                .ok_or_else(|| error(StatusCode::INTERNAL_SERVER_ERROR, "path outside storage"))?,
        );
        if let Err(e) = engine_op(
            suiren,
            json!({"type": "ref_tool", "op": "compose", "items": items, "out": board_rel}),
            120,
        )
        .await
        {
            return Err(error(StatusCode::BAD_GATEWAY, format!("board compose: {e}")));
        }
        cj.composed_ref = board_rel.clone();
    } else if let Some(rid) = cj.reference_ids.first() {
        let Some(r) = lib.refs.iter().find(|r| &r.id == rid) else {
            return Err(bad_request(format!("unknown refId {rid}")));
        };
        if !is_safe_name(&r.file) {
            return Err(bad_request("Invalid file"));
        }
        board_rel = Some(
            storage
                .engine_rel(&visual.images_dir(job_id).join(&r.file))
                .ok_or_else(|| error(StatusCode::INTERNAL_SERVER_ERROR, "path outside storage"))?,
        );
        cj.composed_ref = None;
    } else {
        return Err(bad_request("reference_ids needs at least one reference"));
    }

    let out_file = format!("{}-{}.png", cj.id, cj.outputs.len() + 1);
    let out_rel = storage
        .engine_rel(&results.join("colorout").join(&out_file))
        .ok_or_else(|| error(StatusCode::INTERNAL_SERVER_ERROR, "path outside storage"))?;

    let mut cmd = json!({
        "type": "colorize_page",
        "job_id": job_id,
        "page": cj.page,
        "colorizer": "flux2_klein",
        "out": out_rel,
        "reference_paths": [board_rel],
        "prompt": cj.prompt,
        "lora_weight": cj.lora_weight,
        "steps": cj.steps,
        "cfg": cj.cfg,
        "seed": cj.seed,
        "panels": cj.panels,
        "chain_ref": cj.chain_ref,
    });
    // Color-lock adds the verified swatches INSIDE the board (engine
    // swatch strip) and the strict prompt clause (engine already has the
    // clause baked into the composed prompt; nothing to do here beyond
    // documenting the invariant).
    if cj.color_lock {
        cmd["color_lock"] = json!(true);
    }
    let rx = suiren.begin_render(job_id, &cj.page);
    if let Err(e) = suiren.send(cmd) {
        suiren.abandon_render(job_id, &cj.page);
        return Err(error(
            StatusCode::BAD_GATEWAY,
            format!("Failed to dispatch coloring: {e}"),
        ));
    }
    // Per-panel generations on an 8 GB card: minutes per page. The route
    // timeout mirrors this budget (plus engine queue time).
    const COLOR_BUDGET: u64 = 1500;
    match timeout(Duration::from_secs(COLOR_BUDGET), rx).await {
        Ok(Ok(result)) => {
            if let Some(err) = result.get("error").and_then(Value::as_str) {
                return Err(error(StatusCode::INTERNAL_SERVER_ERROR, err));
            }
            let out = ColorOutput {
                file: out_file,
                seed: result.get("seed").and_then(Value::as_i64).unwrap_or(cj.seed),
                elapsed_ms: result.get("elapsed_ms").and_then(Value::as_u64).unwrap_or(0),
                status: "pending".into(),
                created_at: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs() as i64)
                    .unwrap_or(0),
            };
            cj.outputs.push(out.clone());
            Ok(json!({ "output": out, "status": result.get("status").cloned().unwrap_or(json!("colored")) }))
        }
        Ok(Err(_)) => {
            suiren.abandon_render(job_id, &cj.page);
            Err(error(StatusCode::INTERNAL_SERVER_ERROR, "interrupted"))
        }
        Err(_) => {
            suiren.abandon_render(job_id, &cj.page);
            Err(error(StatusCode::INTERNAL_SERVER_ERROR, "Engine coloring timed out"))
        }
    }
}

pub async fn create_color_job(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    visual: Inject<VisualStore>,
    registry: Inject<Registry>,
    Params(job_id): Params<String>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !project_exists(&registry, &job_id) {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let form = parse_body(&body);
    let page = form.get("page").and_then(Value::as_str).unwrap_or("").to_string();
    if !is_safe_name(&page) {
        return Ok(bad_request("Invalid page"));
    }
    let character_ids: Vec<String> = form
        .get("characterIds")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect())
        .unwrap_or_default();
    let outfit_ids: Vec<String> = form
        .get("outfitIds")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect())
        .unwrap_or_default();
    let reference_ids: Vec<String> = form
        .get("referenceIds")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect())
        .unwrap_or_default();
    if reference_ids.is_empty() || reference_ids.len() > 6 {
        return Ok(bad_request("referenceIds needs 1..=6 references"));
    }

    // Resolve profiles for the prompt (verified + inferred only).
    let chars_doc = visual.characters(&job_id);
    let outfits_doc = visual.outfits(&job_id);
    let canon_doc = visual.canonical(&job_id);
    let mut canon_versions: std::collections::BTreeMap<String, u32> = Default::default();
    let mut entries: Vec<(&crate::visual::Character, Option<&Outfit>)> = Vec::new();
    for cid in &character_ids {
        if let Some(c) = chars_doc.characters.iter().find(|c| &c.id == cid) {
            let outfit = outfit_ids
                .iter()
                .find_map(|oid| outfits_doc.outfits.iter().find(|o| &o.id == oid && &o.character_id == cid));
            entries.push((c, outfit));
            if let Some(cv) = latest_canonical(&canon_doc, cid) {
                canon_versions.insert(cid.clone(), cv.version);
            }
        }
    }
    let color_lock = form.get("colorLock").and_then(Value::as_bool).unwrap_or(true);
    let prompt = form
        .get("prompt")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            build_prompt(
                &entries,
                color_lock,
                form.get("sceneNote").and_then(Value::as_str),
            )
        });
    if !prompt.to_ascii_lowercase().contains("mngclranm") {
        return Ok(bad_request("the coloring prompt must contain the mngclranm trigger"));
    }

    let mut cj = ColorJob {
        id: visual.new_color_job_id(&job_id),
        page,
        target_rel: String::new(),
        character_ids,
        outfit_ids,
        reference_ids,
        canonical_versions: (!canon_versions.is_empty()).then_some(canon_versions),
        composed_ref: None,
        prompt,
        lora_weight: form
            .get("loraWeight")
            .and_then(Value::as_f64)
            .unwrap_or(1.0)
            .clamp(0.8, 1.0),
        steps: form.get("steps").and_then(Value::as_u64).map(|v| v as u32).filter(|v| (4..=60).contains(v)).unwrap_or(20),
        // cfg defaults to 1, not 5: at cfg<=1 sd.cpp skips the uncond branch
        // and sampling halves (measured 71 s vs 134 s for the same 640x896
        // page on an RTX 5060), while the colour itself is carried by the
        // LoRA trigger + the reference board, not by CFG — the cfg-1 render
        // came out 2.3% RMSE from the cfg-5 render with no hue drift and no
        // artifacts. Callers who want guidance can still pass 1.0..=15.0.
        cfg: form.get("cfg").and_then(Value::as_f64).filter(|v| (1.0..=15.0).contains(v)).unwrap_or(1.0),
        seed: form.get("seed").and_then(Value::as_i64).unwrap_or(0),
        color_lock,
        panels: form.get("panels").and_then(Value::as_bool).unwrap_or(true),
        chain_ref: form.get("chainRef").and_then(Value::as_bool).unwrap_or(true),
        outputs: Vec::new(),
        created_at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0),
    };
    let resp = run_coloring(&suiren, &storage, &visual, &job_id, &mut cj).await;
    let mut doc = visual.color_jobs(&job_id);
    doc.jobs.push(cj.clone());
    if let Err(e) = visual.save_color_jobs(&job_id, &doc) {
        return Ok(serde_err(e));
    }
    match resp {
        Ok(v) => Ok(ok_json(json!({ "colorJob": cj, "result": v }))),
        Err(r) => Ok(r),
    }
}

pub async fn regenerate_color_job(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    visual: Inject<VisualStore>,
    Params((job_id, cj_id)): Params<(String, String)>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&cj_id) {
        return Ok(bad_request("Invalid id"));
    }
    let form = parse_body(&body);
    let mut doc = visual.color_jobs(&job_id);
    let Some(cj) = doc.jobs.iter_mut().find(|j| j.id == cj_id) else {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    };
    // same recorded settings (reproducibility), fresh seed unless pinned;
    // optional overrides are explicit user knobs from the workspace.
    if let Some(s) = form.get("seed").and_then(Value::as_i64) {
        cj.seed = s;
    } else {
        cj.seed = 0;
    }
    if let Some(w) = form.get("loraWeight").and_then(Value::as_f64) {
        cj.lora_weight = w.clamp(0.8, 1.0);
    }
    if let Some(p) = form.get("prompt").and_then(Value::as_str).map(str::trim) {
        if !p.is_empty() {
            if !p.to_ascii_lowercase().contains("mngclranm") {
                return Ok(bad_request("the coloring prompt must contain the mngclranm trigger"));
            }
            cj.prompt = p.to_string();
        }
    }
    if let Some(v) = form.get("panels").and_then(Value::as_bool) {
        cj.panels = v;
    }
    if let Some(v) = form.get("chainRef").and_then(Value::as_bool) {
        cj.chain_ref = v;
    }
    let resp = run_coloring(&suiren, &storage, &visual, &job_id, cj).await;
    let cjv = json!(&*cj);
    if let Err(e) = visual.save_color_jobs(&job_id, &doc) {
        return Ok(serde_err(e));
    }
    match resp {
        Ok(v) => Ok(ok_json(json!({ "colorJob": cjv, "result": v }))),
        Err(r) => Ok(r),
    }
}

/// Accept a generation: back up the current background, then promote the
/// colored file to the editor-priority background. The original scan in
/// originals/ is untouched by definition.
pub async fn accept_color_output(
    storage: Inject<Storage>,
    visual: Inject<VisualStore>,
    Params((job_id, cj_id)): Params<(String, String)>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&cj_id) {
        return Ok(bad_request("Invalid id"));
    }
    let form = parse_body(&body);
    let idx = form.get("outputIndex").and_then(Value::as_u64).unwrap_or(0) as usize;
    let mut doc = visual.color_jobs(&job_id);
    let Some(cj) = doc.jobs.iter_mut().find(|j| j.id == cj_id) else {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    };
    let (out_file, out_created) = match cj.outputs.get(idx) {
        Some(o) => (o.file.clone(), o.created_at),
        None => return Ok(bad_request("no such output")),
    };
    if !is_safe_name(&out_file) {
        return Ok(bad_request("Invalid file"));
    }
    let src = storage
        .results(&job_id)
        .join("colorout")
        .join(&out_file);
    if !src.is_file() {
        return Ok(error(StatusCode::NOT_FOUND, "generation file is gone"));
    }
    let results = storage.results(&job_id);
    let dst = results.join("translated").join("backgrounds").join(format!("{}.png", cj.page));
    if let Some(parent) = dst.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    // back up whatever background is currently live (either location)
    for live in [
        results.join("translated").join("backgrounds").join(format!("{}.png", cj.page)),
        results.join("backgrounds").join(format!("{}.png", cj.page)),
    ] {
        if live.is_file() {
            let bak = results
                .join("colorout")
                .join(format!("pre-{}-{}.png", cj.page, out_created));
            let _ = std::fs::copy(&live, &bak);
            break;
        }
    }
    if let Err(e) = std::fs::copy(&src, &dst) {
        return Ok(serde_err(e));
    }
    // one accepted output per job run; earlier accepts of the same run are
    // superseded but their files stay for compare/rollback.
    for o in cj.outputs.iter_mut() {
        if o.status == "accepted" {
            o.status = "superseded".into();
        }
    }
    cj.outputs[idx].status = "accepted".into();
    let cjv = json!(&*cj);
    if let Err(e) = visual.save_color_jobs(&job_id, &doc) {
        return Ok(serde_err(e));
    }
    Ok(ok_json(json!({ "colorJob": cjv, "applied": dst.file_name().map(|s| s.to_string_lossy().into_owned()) })))
}

pub async fn reject_color_output(
    visual: Inject<VisualStore>,
    Params((job_id, cj_id)): Params<(String, String)>,
    body: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&cj_id) {
        return Ok(bad_request("Invalid id"));
    }
    let form = parse_body(&body);
    let idx = form.get("outputIndex").and_then(Value::as_u64).unwrap_or(0) as usize;
    let mut doc = visual.color_jobs(&job_id);
    let Some(cj) = doc.jobs.iter_mut().find(|j| j.id == cj_id) else {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    };
    match cj.outputs.get_mut(idx) {
        Some(out) => out.status = "rejected".into(),
        None => return Ok(bad_request("no such output")),
    }
    let cjv = json!(&*cj);
    if let Err(e) = visual.save_color_jobs(&job_id, &doc) {
        return Ok(serde_err(e));
    }
    Ok(ok_json(json!({ "colorJob": cjv })))
}

pub async fn delete_color_job(
    visual: Inject<VisualStore>,
    Params((job_id, cj_id)): Params<(String, String)>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !is_safe_name(&cj_id) {
        return Ok(bad_request("Invalid id"));
    }
    let mut doc = visual.color_jobs(&job_id);
    let Some(pos) = doc.jobs.iter().position(|j| j.id == cj_id) else {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    };
    doc.jobs.remove(pos);
    if let Err(e) = visual.save_color_jobs(&job_id, &doc) {
        return Ok(serde_err(e));
    }
    Ok(ok_json(json!({ "deleted": cj_id })))
}

/// What the coloring workspace needs in one shot: library, characters
/// (with outfits), latest canonical versions, and per-page coloring
/// history — one round-trip instead of five.
pub async fn get_workspace(
    visual: Inject<VisualStore>,
    Params(job_id): Params<String>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) {
        return Ok(bad_request("Invalid job id"));
    }
    let lib = visual.library(&job_id);
    let chars = visual.characters(&job_id);
    let outfits = visual.outfits(&job_id);
    let canon = visual.canonical(&job_id);
    let color = visual.color_jobs(&job_id);
    let mut latest: std::collections::BTreeMap<String, u32> = Default::default();
    for c in &chars.characters {
        if let Some(v) = latest_canonical(&canon, &c.id) {
            latest.insert(c.id.clone(), v.version);
        }
    }
    Ok(ok_json(json!({
        "refs": lib.refs,
        "characters": chars.characters,
        "outfits": outfits.outfits,
        "conflicts": chars.conflicts.iter().filter(|c| !c.resolved).collect::<Vec<_>>(),
        "canonicalLatest": latest,
        "colorJobs": color.jobs,
        // taxonomy single source of truth — the UI seeds from these.
        "garmentCategories": GARMENT_CATEGORIES,
        "garmentAttrKeys": GARMENT_ATTR_KEYS,
    })))
}

// ------------------------------------------------------- import from pages
//
// The library must not force re-uploads: pages that already live in the
// project tree (accepted colorings, translated previews, live backgrounds,
// raw originals, pending generations) can be pulled straight into the
// library. These endpoints LIST those images, PREVIEW them, and IMPORT a
// copy as a normal reference — the project tree itself is never moved or
// mutated, and imported refs get the same crop/palette treatment as
// uploaded ones.

/// Query carrier for the single-file preview route.
#[laravel::query]
pub struct PageImageQuery {
    pub path: String,
}

/// Resolve a picker-relative path ("uploads/…"/"results/…") to an actual
/// image inside this job's subtree. Rejects traversal, foreign jobs and
/// unsupported files — the same trust level as the engine-side resolver.
fn page_image_path(storage: &Storage, job_id: &str, rel: &str) -> Option<std::path::PathBuf> {
    if rel.contains("..") || rel.contains('\\') || rel.starts_with('/') {
        return None;
    }
    if !rel.starts_with(&format!("uploads/{job_id}/")) && !rel.starts_with(&format!("results/{job_id}/"))
    {
        return None;
    }
    let path = storage.root.join(rel);
    if !path.is_file() || !Storage::is_supported_image(&path) {
        return None;
    }
    Some(path)
}

fn push_tree(
    dir: &std::path::Path,
    root: &std::path::Path,
    source: &'static str,
    out: &mut Vec<Value>,
    skip_prefixes: &[&str],
) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            // sidecar folders of the render pipeline are never page candidates
            if !["backgrounds", "blocks", "meta"].contains(&name.as_str()) {
                push_tree(&path, root, source, out, skip_prefixes);
            }
            continue;
        }
        if !Storage::is_supported_image(&path) {
            continue;
        }
        let file_name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if skip_prefixes.iter().any(|p| file_name.starts_with(p)) {
            continue;
        }
        let Some(rel) = path.strip_prefix(root).ok().map(|r| r.to_string_lossy().replace('\\', "/"))
        else {
            continue;
        };
        let mtime = path
            .metadata()
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        out.push(json!({ "rel": rel, "label": file_name, "source": source, "mtime": mtime }));
    }
}

pub async fn page_images(
    storage: Inject<Storage>,
    registry: Inject<Registry>,
    Params(job_id): Params<String>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !project_exists(&registry, &job_id) {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let root = storage.root.clone();
    let mut images = Vec::new();
    // AI generations awaiting review (the pre-acceptance backups are noise here)
    push_tree(
        &storage.results(&job_id).join("colorout"),
        &root,
        "colorout",
        &mut images,
        &["pre-"],
    );
    // colored + lettered page previews (skip the backgrounds sidecar folder)
    push_tree(&storage.translated(&job_id), &root, "translated", &mut images, &[]);
    // live page backgrounds — what the editor actually composites from
    push_tree(
        &storage.translated(&job_id).join("backgrounds"),
        &root,
        "background",
        &mut images,
        &[],
    );
    push_tree(&storage.results(&job_id).join("backgrounds"), &root, "background", &mut images, &[]);
    // raw uploaded originals
    push_tree(&storage.extracted(&job_id), &root, "original", &mut images, &[]);
    push_tree(&storage.uploads(&job_id), &root, "original", &mut images, &[]);
    // stable, UI-friendly order: newest sources first, name inside each group
    let rank = |s: &str| match s {
        "colorout" => 0,
        "translated" => 1,
        "background" => 2,
        _ => 3,
    };
    images.sort_by(|a, b| {
        rank(a["source"].as_str().unwrap_or("")).cmp(&rank(b["source"].as_str().unwrap_or("")))
            .then_with(|| a["rel"].as_str().unwrap_or("").cmp(b["rel"].as_str().unwrap_or("")))
    });
    Ok(ok_json(json!({ "images": images })))
}

pub async fn page_image(
    storage: Inject<Storage>,
    Params(job_id): Params<String>,
    Query(q): Query<PageImageQuery>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) {
        return Ok(bad_request("Invalid id"));
    }
    let Some(path) = page_image_path(&storage, &job_id, &q.path) else {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    };
    Ok(serve_file(&path, Some("no-store")))
}

pub async fn ref_from_page(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    visual: Inject<VisualStore>,
    registry: Inject<Registry>,
    Params(job_id): Params<String>,
    input: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !project_exists(&registry, &job_id) {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let body = parse_body(&input);
    if body.is_null() {
        return Ok(bad_request("Invalid JSON body"));
    }
    let category = body
        .get("category")
        .and_then(Value::as_str)
        .unwrap_or("page")
        .trim()
        .to_ascii_lowercase();
    if !REF_CATEGORIES.contains(&category.as_str()) {
        return Ok(bad_request(format!(
            "category must be one of {}",
            REF_CATEGORIES.join(", ")
        )));
    }
    let Some(rel) = body.get("path").and_then(Value::as_str) else {
        return Ok(bad_request("path is required"));
    };
    let Some(src) = page_image_path(&storage, &job_id, rel) else {
        return Ok(bad_request("path is not an image of this project"));
    };
    let size = src.metadata().map(|m| m.len()).unwrap_or(u64::MAX);
    if size > MAX_REF_BYTES {
        return Ok(bad_request("reference image exceeds 25 MB"));
    }
    let dir = visual.images_dir(&job_id);
    if let Err(e) = std::fs::create_dir_all(&dir) {
        return Ok(serde_err(e));
    }
    let mut doc = visual.library(&job_id);
    let id = visual.new_ref_id(&job_id);
    // Optional rect (face-scan / precise page crops): the engine crops the
    // page region into the library file instead of a whole-file copy.
    let rect = ["x", "y", "w", "h"]
        .map(|k| body.get(k).and_then(Value::as_u64))
        .map(|v| v.unwrap_or(0));
    let rect = (rect[2] > 0 && rect[3] > 0).then(|| RefRect {
        x: rect[0] as u32,
        y: rect[1] as u32,
        w: rect[2] as u32,
        h: rect[3] as u32,
    });
    let ext = if rect.is_some() {
        "png".to_string()
    } else {
        src.extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_else(|| "png".into())
    };
    let file = format!("{id}.{ext}");
    if let Some(rr) = &rect {
        let Some(src_rel) = storage.engine_rel(&src) else {
            return Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "path outside storage"));
        };
        let Some(out_rel) = storage.engine_rel(&dir.join(&file)) else {
            return Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "path outside storage"));
        };
        if let Err(e) = engine_op(
            &suiren,
            json!({"type": "ref_tool", "op": "crop", "path": src_rel, "out": out_rel,
                   "x": rr.x, "y": rr.y, "w": rr.w, "h": rr.h}),
            120,
        )
        .await
        {
            return Ok(error(StatusCode::BAD_GATEWAY, e));
        }
    } else if let Err(e) = std::fs::copy(&src, dir.join(&file)) {
        return Ok(serde_err(e));
    }
    // Keep the provenance in notes: which tree file this came from. The
    // governance rules (no auto-verify etc.) are identical to uploads.
    let user_notes = body.get("notes").and_then(Value::as_str).unwrap_or("").trim().to_string();
    let provenance = format!("imported from {rel}");
    let notes = if user_notes.is_empty() {
        provenance
    } else {
        format!("{user_notes} ({provenance})")
    };
    let mut r = Reference {
        id: id.clone(),
        category,
        file,
        character_id: body
            .get("characterId")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(String::from),
        outfit_id: body
            .get("outfitId")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(String::from),
        garment_id: body
            .get("garmentId")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(String::from),
        source_ref_id: None,
        source_rect: None,
        notes,
        palette: Vec::new(),
        created_at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0),
    };
    attach_palette(&suiren, &storage, &visual, &job_id, &mut r).await;
    doc.refs.push(r.clone());
    if let Err(e) = visual.save_library(&job_id, &doc) {
        return Ok(serde_err(e));
    }
    Ok(ok_json(json!({ "ref": r })))
}

// ------------------------------------------------- text-mined character hints
//
// Pages that went through OCR already carry their lettering in
// results/<job>/blocks/<page>.json (engine TextBlock export). Japanese manga
// names surface constantly in dialogue attached to honorific suffixes, so a
// deterministic (NO model) scan over every page yields strong name
// candidates. Suggestions are HINTS only: creating the profile and attaching
// references stay explicit user actions — same governance as everywhere else.

const HONORIFICS: &[&str] = &["さん", "ちゃん", "くん", "様", "先生", "先輩", "殿", "氏"];

// common relationship words that ride honorifics but are not names
const NAME_STOPS: &[&str] = &[
    "お兄", "お姉", "兄", "姉", "弟", "妹", "母", "父", "ママ", "パパ",
    "みんな", "皆さん", "みな", "あなた", "あいつ", "こいつ", "奴", "ヤツ",
    "君", "相手", "先輩", "後輩", "生徒", "先生",
];

fn is_name_char(c: char) -> bool {
    matches!(u32::from(c),
        0x3041..=0x309F      // hiragana
        | 0x30A1..=0x30FF    // katakana (includes the prolonged sound mark ー)
        | 0x4E00..=0x9FFF    // kanji
        | 0xFF66..=0xFF9F)   // halfwidth katakana
}

/// P2 character layer: auto-detect anime faces on one job page via the
/// engine's face model. Suggestions only — nothing is persisted here; the
/// UI turns a box into a character/face-ref crop on explicit user click.
pub async fn scan_faces(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    registry: Inject<Registry>,
    Params(job_id): Params<String>,
    Json(body): Json<Value>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !project_exists(&registry, &job_id) {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let rel = body.get("path").and_then(Value::as_str).unwrap_or("");
    let Some(path) = page_image_path(&storage, &job_id, rel) else {
        return Ok(bad_request("path is not an image of this project"));
    };
    let Some(rel) = storage.engine_rel(&path) else {
        return Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "engine path resolution failed"));
    };
    let min = body.get("minScore").and_then(Value::as_f64);
    match engine_op(&suiren, json!({"type": "ref_tool", "op": "faces", "path": rel, "min_score": min}), 120).await {
        Ok(msg) => Ok(ok_json(json!({
            "path": body.get("path").cloned().unwrap_or(Value::Null),
            "faces": msg.get("faces").cloned().unwrap_or(json!([])),
        }))),
        Err(e) => Ok(error(StatusCode::BAD_GATEWAY, e)),
    }
}

pub async fn scan_garments(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    registry: Inject<Registry>,
    Params(job_id): Params<String>,
    Json(body): Json<Value>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !project_exists(&registry, &job_id) {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let rel = body.get("path").and_then(Value::as_str).unwrap_or("");
    let Some(path) = page_image_path(&storage, &job_id, rel) else {
        return Ok(bad_request("path is not an image of this project"));
    };
    let Some(rel) = storage.engine_rel(&path) else {
        return Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "engine path resolution failed"));
    };
    let min = body.get("minScore").and_then(Value::as_f64);
    // GD-tiny page scan is slow on CPU; give it room
    match engine_op(&suiren, json!({"type": "ref_tool", "op": "garments", "path": rel, "min_score": min}), 300).await {
        Ok(msg) => Ok(ok_json(json!({
            "path": body.get("path").cloned().unwrap_or(Value::Null),
            "garments": msg.get("garments").cloned().unwrap_or(json!([])),
        }))),
        Err(e) => Ok(error(StatusCode::BAD_GATEWAY, e)),
    }
}

// ------------------------------------------------------ applying a garment scan
//
// A garment scan on its own is only boxes. What the feature has to deliver is
// a clothing color that does NOT drift between the pages of one project, and
// that needs three things the box list cannot give:
//
//   1. evidence — every kept box is cropped into the library and paletted, so
//      a color claim always points at the pixels it came from;
//   2. no forking — if this character already registers a garment of that
//      category, the EXISTING slot is reused. Two `dress` slots on one
//      character is precisely how one outfit ends up with two colors;
//   3. inheritance — on a black-and-white page a crop has no hue, and the
//      honest answer is not the graphite k-means reports (that would make the
//      whole project consistently wrong in a way nobody notices) but the
//      project's already-known color for that category, carried forward with
//      its provenance.
//
// Governance is unchanged from everywhere else in the store: machine answers
// land as `inferred`, a VERIFIED color is never overwritten (a disagreement
// becomes a conflict row for review), and unknown stays unknown.

pub async fn apply_garment_scan(
    suiren: Inject<Suiren>,
    storage: Inject<Storage>,
    visual: Inject<VisualStore>,
    registry: Inject<Registry>,
    Params(job_id): Params<String>,
    input: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !project_exists(&registry, &job_id) {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let body = parse_body(&input);
    if body.is_null() {
        return Ok(bad_request("Invalid JSON body"));
    }
    let character_id = body.get("characterId").and_then(Value::as_str).unwrap_or("");
    if !is_safe_name(character_id)
        || !visual
            .characters(&job_id)
            .characters
            .iter()
            .any(|c| c.id == character_id)
    {
        return Ok(bad_request("unknown characterId"));
    }
    let rel = body.get("path").and_then(Value::as_str).unwrap_or("");
    let Some(src) = page_image_path(&storage, &job_id, rel) else {
        return Ok(bad_request("path is not an image of this project"));
    };
    let Some(src_rel) = storage.engine_rel(&src) else {
        return Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "path outside storage"));
    };
    // The engine crop op rejects a rect that leaves the image and the service
    // holds no image decoder, so the client that measured the page reports it.
    let pw = body.get("pageW").and_then(Value::as_u64).unwrap_or(0) as u32;
    let ph = body.get("pageH").and_then(Value::as_u64).unwrap_or(0) as u32;
    if pw == 0 || ph == 0 {
        return Ok(bad_request("pageW/pageH (scanned page size) are required"));
    }
    let boxes: Vec<Value> = body
        .get("garments")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .take(MAX_SCAN_APPLY)
        .collect();
    if boxes.is_empty() {
        return Ok(bad_request("garments[] is required"));
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);

    let mut odoc = visual.outfits(&job_id);
    let want = body
        .get("outfitId")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let of_id = match want {
        Some(id) => {
            if !odoc
                .outfits
                .iter()
                .any(|o| o.id == id && o.character_id == character_id)
            {
                return Ok(bad_request("unknown outfitId for this character"));
            }
            id.to_string()
        }
        None => {
            let id = visual.new_outfit_id(&job_id);
            odoc.outfits.push(Outfit {
                id: id.clone(),
                character_id: character_id.to_string(),
                name: body
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("Outfit scan")
                    .chars()
                    .take(80)
                    .collect(),
                garments: Vec::new(),
                status: outfit_status_from(&body, "confirmed"),
                source_page: Some(rel.to_string()),
                scene_notes: String::new(),
                created_at: now,
            });
            id
        }
    };

    // the crop op writes into the library images dir, which does not exist
    // for a project that has never held a reference
    if let Err(e) = std::fs::create_dir_all(visual.images_dir(&job_id)) {
        return Ok(serde_err(e));
    }

    let mut cdoc = visual.characters(&job_id);
    let had_conflicts = cdoc.conflicts.len();
    let mut ldoc = visual.library(&job_id);
    let mut applied: Vec<Value> = Vec::new();

    for b in &boxes {
        let cls = b
            .get("cls")
            .and_then(Value::as_str)
            .unwrap_or("other")
            .trim()
            .to_ascii_lowercase();
        let cls = if GARMENT_CATEGORIES.contains(&cls.as_str()) {
            cls
        } else {
            "other".to_string()
        };
        let bx = b.get("x").and_then(Value::as_u64).unwrap_or(0) as u32;
        let by = b.get("y").and_then(Value::as_u64).unwrap_or(0) as u32;
        let bw = b.get("w").and_then(Value::as_u64).unwrap_or(0) as u32;
        let bh = b.get("h").and_then(Value::as_u64).unwrap_or(0) as u32;
        if bw == 0 || bh == 0 || bx >= pw || by >= ph {
            continue;
        }
        // 8% pad: detector boxes get cut at the line-art edge, and the palette
        // wants fabric rather than the ink boundary.
        let pad_x = (bw / 12).max(2);
        let pad_y = (bh / 12).max(2);
        let x = bx.saturating_sub(pad_x);
        let y = by.saturating_sub(pad_y);
        let w = bw.saturating_add(pad_x * 2).min(pw - x);
        let h = bh.saturating_add(pad_y * 2).min(ph - y);

        let existing = odoc
            .outfits
            .iter()
            .find(|o| o.id == of_id)
            .and_then(|o| {
                o.garments
                    .iter()
                    .find(|g| g.category.as_deref() == Some(cls.as_str()))
                    .and_then(|g| g.gid.clone())
            });
        let gid = match existing.clone() {
            Some(g) => g,
            None => {
                let gid = visual.new_garment_id(&job_id);
                if let Some(o) = odoc.outfits.iter_mut().find(|o| o.id == of_id) {
                    o.garments.push(Garment {
                        name: cls.clone(),
                        gid: Some(gid.clone()),
                        category: Some(cls.clone()),
                        subtype: None,
                        hex: None,
                        status: "unknown".into(),
                        source_ref_id: None,
                        attrs: Default::default(),
                        notes: format!("auto from garment scan ({rel})"),
                    });
                }
                gid
            }
        };

        let rid = visual.new_ref_id(&job_id);
        let file = format!("{rid}.png");
        let out_rel = match storage.engine_rel(&visual.images_dir(&job_id).join(&file)) {
            Some(p) => p,
            None => return Ok(error(StatusCode::INTERNAL_SERVER_ERROR, "path outside storage")),
        };
        if let Err(e) = engine_op(
            &suiren,
            json!({"type": "ref_tool", "op": "crop", "path": src_rel, "out": out_rel,
                   "x": x, "y": y, "w": w, "h": h}),
            120,
        )
        .await
        {
            return Ok(error(StatusCode::BAD_GATEWAY, e));
        }
        let mut r = Reference {
            id: rid.clone(),
            category: "outfit".into(),
            file,
            character_id: Some(character_id.to_string()),
            outfit_id: Some(of_id.clone()),
            garment_id: Some(gid.clone()),
            source_ref_id: None,
            source_rect: Some(RefRect { x, y, w, h }),
            notes: format!("garment scan: {cls} (imported from {rel})"),
            palette: Vec::new(),
            created_at: now,
        };
        attach_palette(&suiren, &storage, &visual, &job_id, &mut r).await;
        ldoc.refs.push(r.clone());

        // Inheritance has to be READ before the slot is mutated.
        let crop = crop_color(&r.palette);
        let inherit = if crop.is_none() {
            odoc.outfits
                .iter()
                .filter(|o| o.character_id == character_id)
                .flat_map(|o| o.garments.iter())
                .filter(|g| {
                    g.gid.as_deref() != Some(gid.as_str())
                        && g.category.as_deref() == Some(cls.as_str())
                        && g.hex.is_some()
                        && g.status != "unknown"
                })
                .max_by_key(|g| match g.status.as_str() {
                    "verified" => 2,
                    "inferred" => 1,
                    _ => 0,
                })
                .and_then(|g| g.hex.clone().map(|h| (h, g.gid.clone().unwrap_or_default())))
        } else {
            None
        };

        let mut color_status = "unknown";
        let mut hex_out: Option<String> = None;
        if let Some(o) = odoc.outfits.iter_mut().find(|o| o.id == of_id) {
            if let Some(g) = o
                .garments
                .iter_mut()
                .find(|g| g.gid.as_deref() == Some(gid.as_str()))
            {
                if let Some(c) = &crop {
                    if g.status == "verified" {
                        if let Some(cur) = g.hex.clone() {
                            if same_color(&cur, &c.hex) {
                                color_status = "agrees-verified";
                            } else {
                                // verified is a user promise; a machine answer
                                // that disagrees goes to review, never applied.
                                cdoc.conflicts.push(Conflict {
                                    id: format!("cf-{now:x}-{:x}", cdoc.conflicts.len() - had_conflicts),
                                    entity: "garment".into(),
                                    entity_id: format!("{of_id}/{gid}"),
                                    key: "color".into(),
                                    verified_hex: cur.clone(),
                                    candidate_hex: c.hex.clone(),
                                    source_ref_id: Some(rid.clone()),
                                    created_at: now,
                                    resolved: false,
                                });
                                color_status = "conflict";
                            }
                            hex_out = Some(cur);
                        }
                    } else {
                        g.hex = Some(c.hex.clone());
                        g.status = "inferred".into();
                        g.source_ref_id = Some(rid.clone());
                        color_status = "colored";
                        hex_out = Some(c.hex.clone());
                    }
                } else if let Some(cur) = g.hex.clone() {
                    // the crop cannot read a color (B/W page), but this slot
                    // already knows one from an earlier page: keeping it IS
                    // the consistency the feature exists for.
                    color_status = "kept";
                    hex_out = Some(cur);
                } else if let Some((hex, from)) = &inherit {
                    if g.status != "verified" {
                        g.hex = Some(hex.clone());
                        g.status = "inferred".into();
                        g.notes = format!("{} · color inherited from {from}", g.notes).trim().to_string();
                    }
                    color_status = "inherited";
                    hex_out = Some(hex.clone());
                }
            }
        }

        applied.push(json!({
            "cls": cls,
            "gid": gid,
            "refId": rid,
            "reused": existing.is_some(),
            "color": hex_out,
            "colorStatus": color_status,
            "box": {"x": bx, "y": by, "w": bw, "h": bh},
        }));
    }

    if applied.is_empty() {
        return Ok(bad_request("no kept box fell inside the page"));
    }
    if let Err(e) = visual.save_outfits(&job_id, &odoc) {
        return Ok(serde_err(e));
    }
    if let Err(e) = visual.save_library(&job_id, &ldoc) {
        return Ok(serde_err(e));
    }
    if cdoc.conflicts.len() > had_conflicts {
        if let Err(e) = visual.save_characters(&job_id, &cdoc) {
            return Ok(serde_err(e));
        }
    }
    Ok(ok_json(json!({ "outfitId": of_id, "applied": applied })))
}

pub async fn suggest_characters(
    storage: Inject<Storage>,
    registry: Inject<Registry>,
    visual: Inject<VisualStore>,
    Params(job_id): Params<String>,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !project_exists(&registry, &job_id) {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    use std::collections::HashMap;
    // editable blocks JSON from both engine layouts (folder-job writes under
    // translated/, stage pages at the results root)
    let res = storage.results(&job_id);
    let dirs = [res.join("translated").join("blocks"), res.join("blocks")];
    let mut texts: Vec<(String, String)> = Vec::new();
    let mut pages_seen: Vec<String> = Vec::new();
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for e in entries.flatten() {
            let p = e.path();
            if p.extension().and_then(|x| x.to_str()) != Some("json") {
                continue;
            }
            let page = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            if !pages_seen.contains(&page) {
                pages_seen.push(page.clone());
            }
            let Ok(bytes) = std::fs::read(&p) else { continue };
            let Ok(Value::Array(blocks)) = serde_json::from_slice::<Value>(&bytes) else { continue };
            for b in blocks {
                let t = b
                    .get("source_text")
                    .and_then(Value::as_str)
                    .or_else(|| b.get("text").and_then(Value::as_str))
                    .unwrap_or("");
                if !t.is_empty() {
                    texts.push((page.clone(), t.to_string()));
                }
            }
        }
    }
    // name run immediately before an honorific suffix
    let mut cand: HashMap<String, (usize, Vec<String>, String)> = HashMap::new();
    for (page, text) in &texts {
        let chars: Vec<char> = text.chars().collect();
        for suf in HONORIFICS {
            let sc: Vec<char> = suf.chars().collect();
            let mut i = 0usize;
            while i + sc.len() <= chars.len() {
                if chars[i..i + sc.len()] == sc[..] {
                    let mut j = i;
                    while j > 0 && is_name_char(chars[j - 1]) && i - j < 8 {
                        j -= 1;
                    }
                    if i - j >= 2 {
                        let name: String = chars[j..i].iter().collect();
                        if !NAME_STOPS.contains(&name.as_str()) {
                            let e = cand
                                .entry(name.clone())
                                .or_insert_with(|| (0usize, Vec::new(), String::new()));
                            e.0 += 1;
                            if !e.1.contains(page) {
                                e.1.push(page.clone());
                            }
                            if e.2.is_empty() {
                                let a = j.saturating_sub(8);
                                let b = (i + sc.len() + 12).min(chars.len());
                                e.2 = chars[a..b].iter().collect();
                            }
                        }
                    }
                    i += sc.len();
                } else {
                    i += 1;
                }
            }
        }
    }
    // cross-check against profiles that already exist so the UI can offer
    // "attach to existing" instead of creating near-duplicates
    let norm = |s: &str| s.trim().to_lowercase();
    let chars_doc = visual.characters(&job_id);
    let mut items: Vec<_> = cand.into_iter().collect();
    items.sort_by(|a, b| b.1.0.cmp(&a.1.0).then_with(|| a.0.cmp(&b.0)));
    let suggestions: Vec<Value> = items
        .into_iter()
        .take(40)
        .map(|(name, (count, pages, evidence))| {
            let existing = chars_doc
                .characters
                .iter()
                .find(|c| {
                    norm(&c.name) == norm(&name)
                        || norm(&c.name).trim_start_matches('お')
                            == norm(&name).trim_start_matches('お')
                })
                .map(|c| c.id.clone());
            json!({
                "name": name,
                "count": count,
                "pages": pages.len(),
                "pageList": pages.iter().take(6).collect::<Vec<_>>(),
                "evidence": evidence,
                "existingCharacterId": existing,
            })
        })
        .collect();
    Ok(ok_json(json!({
        "suggestions": suggestions,
        "scannedPages": pages_seen.len(),
        "textBlocks": texts.len(),
    })))
}

pub async fn assign_refs(
    visual: Inject<VisualStore>,
    registry: Inject<Registry>,
    Params(job_id): Params<String>,
    input: Bytes,
) -> laravel::Result<Response> {
    if !is_safe_name(&job_id) || !project_exists(&registry, &job_id) {
        return Ok(error(StatusCode::NOT_FOUND, "Not Found"));
    }
    let body = parse_body(&input);
    if body.is_null() {
        return Ok(bad_request("Invalid JSON body"));
    }
    let Some(ids) = body.get("refIds").and_then(Value::as_array) else {
        return Ok(bad_request("refIds is required"));
    };
    let char_id = body
        .get("characterId")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(String::from);
    if let Some(cid) = &char_id {
        let chars_doc = visual.characters(&job_id);
        if !chars_doc.characters.iter().any(|c| c.id == *cid) {
            return Ok(bad_request("unknown characterId"));
        }
    }
    let mut doc = visual.library(&job_id);
    let mut updated = 0usize;
    for id in ids.iter().filter_map(Value::as_str) {
        if let Some(r) = doc.refs.iter_mut().find(|r| r.id == id) {
            r.character_id = char_id.clone();
            updated += 1;
        }
    }
    if let Err(e) = visual.save_library(&job_id, &doc) {
        return Ok(serde_err(e));
    }
    Ok(ok_json(json!({ "updated": updated })))
}
