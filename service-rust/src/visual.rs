//! Project-level Visual Reference Library (docs/color-reference-system.md).
//!
//! Per manga project (job id): reference images with categories and crop
//! lineage, Character Color Profiles with per-attribute verification,
//! Outfit Profiles with per-garment colors, canonical reference versions
//! and coloring jobs with full reproducibility metadata. Like the job
//! registry, state is JSON files under the storage root — no database —
//! one folder to back up, and the engine addresses the same tree as
//! `files/...`.
//!
//! Hard rules baked into this module (feature spec Parts 4/5/9/11):
//! * attribute status is verified | inferred | unknown and NEVER
//!   auto-escalates: inferred becomes verified only by an explicit user
//!   transition call;
//! * a new observation that conflicts with a VERIFIED attribute is
//!   recorded as a conflict for the user to resolve — never written over;
//! * generated colorings are metadata-tracked outputs; accepting one is
//!   an explicit step and the original scan stays in originals/ forever.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const REF_CATEGORIES: [&str; 6] = [
    "character",
    "outfit",
    "color",
    "style",
    "background",
    "page",
];
pub const ATTR_STATUSES: [&str; 3] = ["verified", "inferred", "unknown"];

// Clothing taxonomy (feature spec §1/§3): category ids are wire format for
// both garments and reference links; attribute keys are the structured
// per-garment slots (color is the garment's own hex, subtype a first-class
// field, so neither repeats here).
pub const GARMENT_CATEGORIES: [&str; 24] = [
    "shirt", "blouse", "tshirt", "sweater", "hoodie", "jacket", "blazer", "coat", "uniform",
    "trousers", "shorts", "skirt", "jeans", "dress", "jumpsuit",
    "shoes", "boots", "sandals",
    "hat", "gloves", "scarf", "tie", "belt",
    "other",
];
pub const GARMENT_ATTR_KEYS: [&str; 8] = [
    "sleeve", "collar", "neckline", "length", "fit", "details", "pattern", "distinctive",
];
pub const OUTFIT_STATUSES: [&str; 2] = ["candidate", "confirmed"];

fn default_outfit_status() -> String {
    "confirmed".into()
}

fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Collision-safe short id: time + counter, good enough for one folder
/// per project (registry job ids are uuid4; these are user-visible).
fn next_id(prefix: &str, taken: impl Fn(&str) -> bool) -> String {
    static SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    loop {
        let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let id = format!("{prefix}-{:x}{:04x}", now_unix(), n);
        if !taken(&id) {
            return id;
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct RefRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PaletteEntry {
    pub hex: String,
    pub share: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Reference {
    pub id: String,
    pub category: String,
    /// file name under visual/<job>/images/ — one binary per reference;
    /// crops are new files with lineage recorded, never re-stores.
    pub file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outfit_id: Option<String>,
    /// garment slot of the outfit this reference illustrates (link lives on
    /// the reference side so outfit edits never drop it; the UI filters).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub garment_id: Option<String>,
    /// crop lineage: which reference this was cropped from, at which rect.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_ref_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_rect: Option<RefRect>,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub palette: Vec<PaletteEntry>,
    pub created_at: i64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ColorAttribute {
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_ref_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    pub updated_at: i64,
}

impl Default for ColorAttribute {
    fn default() -> Self {
        Self {
            status: "unknown".into(),
            hex: None,
            source_ref_id: None,
            confidence: None,
            updated_at: now_unix(),
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Character {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub notes: String,
    /// attribute key -> value. Standard keys hair/eyes/skin; anything
    /// else (accessories, distinctive traits) is free-form. Provenance
    /// travels with EVERY attribute.
    #[serde(default)]
    pub attributes: BTreeMap<String, ColorAttribute>,
    pub created_at: i64,
}

/// One structured clothing attribute (feature spec §3). Same status
/// discipline as character color attributes: verified is only ever an
/// explicit user action, machine answers land as inferred with a
/// confidence, unresolved stays unknown — never a guessed value.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct GarmentAttr {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default)]
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_ref_id: Option<String>,
}

impl Default for GarmentAttr {
    fn default() -> Self {
        Self {
            value: None,
            status: "unknown".into(),
            confidence: None,
            source_ref_id: None,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Garment {
    pub name: String,
    /// stable slot id: references link to it (Reference.garment_id) and
    /// clients must echo it back on full-replacement garment saves.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gid: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtype: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hex: Option<String>,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub source_ref_id: Option<String>,
    /// structured attributes keyed by GARMENT_ATTR_KEYS (plus free-form
    /// keys), each carrying its own status/confidence/provenance.
    #[serde(default)]
    pub attrs: BTreeMap<String, GarmentAttr>,
    #[serde(default)]
    pub notes: String,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Outfit {
    pub id: String,
    pub character_id: String,
    pub name: String,
    /// per-garment colors: an outfit is NEVER one generic color (spec 5.1).
    #[serde(default)]
    pub garments: Vec<Garment>,
    /// candidate = AI/machine-suggested, awaiting review; confirmed = user
    /// accepted. Pre-existing outfits load as confirmed (they were created
    /// by hand). Auto-matching (P5) only ever writes candidates.
    #[serde(default = "default_outfit_status")]
    pub status: String,
    /// page this outfit was first observed on (set by future auto-detect).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_page: Option<String>,
    #[serde(default)]
    pub scene_notes: String,
    pub created_at: i64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CanonicalVersion {
    pub version: u32,
    pub character_id: String,
    pub ref_id: String,
    pub built_from: Vec<String>,
    pub created_at: i64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Conflict {
    pub id: String,
    pub entity: String,
    pub entity_id: String,
    pub key: String,
    pub verified_hex: String,
    pub candidate_hex: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_ref_id: Option<String>,
    pub created_at: i64,
    pub resolved: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ColorOutput {
    pub file: String,
    pub seed: i64,
    pub elapsed_ms: u64,
    pub status: String, // pending | accepted | rejected
    pub created_at: i64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ColorJob {
    pub id: String,
    pub page: String,
    /// reproducibility record (spec 11.2): everything needed to re-run.
    pub target_rel: String,
    pub character_ids: Vec<String>,
    pub outfit_ids: Vec<String>,
    pub reference_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_versions: Option<BTreeMap<String, u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub composed_ref: Option<String>,
    pub prompt: String,
    pub lora_weight: f64,
    pub steps: u32,
    pub cfg: f64,
    pub seed: i64,
    pub color_lock: bool,
    pub panels: bool,
    pub chain_ref: bool,
    #[serde(default)]
    pub outputs: Vec<ColorOutput>,
    #[serde(default)]
    pub created_at: i64,
}

#[derive(Serialize, Deserialize, Default, Clone, Debug)]
pub struct LibraryDoc {
    #[serde(default)]
    pub refs: Vec<Reference>,
}

#[derive(Serialize, Deserialize, Default, Clone, Debug)]
pub struct CharactersDoc {
    #[serde(default)]
    pub characters: Vec<Character>,
    #[serde(default)]
    pub conflicts: Vec<Conflict>,
}

#[derive(Serialize, Deserialize, Default, Clone, Debug)]
pub struct OutfitsDoc {
    #[serde(default)]
    pub outfits: Vec<Outfit>,
}

#[derive(Serialize, Deserialize, Default, Clone, Debug)]
pub struct CanonicalDoc {
    #[serde(default)]
    pub versions: Vec<CanonicalVersion>,
}

#[derive(Serialize, Deserialize, Default, Clone, Debug)]
pub struct ColorJobsDoc {
    #[serde(default)]
    pub jobs: Vec<ColorJob>,
}

pub struct VisualStore {
    pub root: PathBuf, // storage root; visual/ lives beside uploads/ & results/
}

impl VisualStore {
    pub fn new(root: impl AsRef<Path>) -> Self {
        Self {
            root: root.as_ref().to_path_buf(),
        }
    }

    pub fn dir(&self, job_id: &str) -> PathBuf {
        self.root.join("visual").join(job_id)
    }

    fn doc_path(&self, job_id: &str, name: &str) -> PathBuf {
        self.dir(job_id).join(name)
    }

    fn load<T: serde::de::DeserializeOwned + Default>(&self, job_id: &str, name: &str) -> T {
        fs::read(self.doc_path(job_id, name))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    fn save<T: Serialize>(&self, job_id: &str, name: &str, doc: &T) -> std::io::Result<()> {
        let path = self.doc_path(job_id, name);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        // write-then-rename: a crash mid-write cannot corrupt the library
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, serde_json::to_vec_pretty(doc).unwrap_or_default())?;
        fs::rename(&tmp, path)
    }

    pub fn library(&self, job_id: &str) -> LibraryDoc {
        self.load(job_id, "library.json")
    }
    pub fn save_library(&self, job_id: &str, doc: &LibraryDoc) -> std::io::Result<()> {
        self.save(job_id, "library.json", doc)
    }
    pub fn characters(&self, job_id: &str) -> CharactersDoc {
        self.load(job_id, "characters.json")
    }
    pub fn save_characters(&self, job_id: &str, doc: &CharactersDoc) -> std::io::Result<()> {
        self.save(job_id, "characters.json", doc)
    }
    pub fn outfits(&self, job_id: &str) -> OutfitsDoc {
        self.load(job_id, "outfits.json")
    }
    pub fn save_outfits(&self, job_id: &str, doc: &OutfitsDoc) -> std::io::Result<()> {
        self.save(job_id, "outfits.json", doc)
    }
    pub fn canonical(&self, job_id: &str) -> CanonicalDoc {
        self.load(job_id, "canonical.json")
    }
    pub fn save_canonical(&self, job_id: &str, doc: &CanonicalDoc) -> std::io::Result<()> {
        self.save(job_id, "canonical.json", doc)
    }
    pub fn color_jobs(&self, job_id: &str) -> ColorJobsDoc {
        self.load(job_id, "colorjobs.json")
    }
    pub fn save_color_jobs(&self, job_id: &str, doc: &ColorJobsDoc) -> std::io::Result<()> {
        self.save(job_id, "colorjobs.json", doc)
    }

    pub fn images_dir(&self, job_id: &str) -> PathBuf {
        self.dir(job_id).join("images")
    }
    pub fn boards_dir(&self, job_id: &str) -> PathBuf {
        self.dir(job_id).join("boards")
    }

    pub fn new_ref_id(&self, job_id: &str) -> String {
        let doc = self.library(job_id);
        next_id("ref", |id| doc.refs.iter().any(|r| r.id == id))
    }
    pub fn new_character_id(&self, job_id: &str) -> String {
        let doc = self.characters(job_id);
        next_id("ch", |id| doc.characters.iter().any(|c| c.id == id))
    }
    pub fn new_outfit_id(&self, job_id: &str) -> String {
        let doc = self.outfits(job_id);
        next_id("of", |id| doc.outfits.iter().any(|o| o.id == id))
    }
    pub fn new_garment_id(&self, job_id: &str) -> String {
        let doc = self.outfits(job_id);
        next_id("gm", |id| {
            doc.outfits
                .iter()
                .any(|o| o.garments.iter().any(|g| g.gid.as_deref() == Some(id)))
        })
    }
    pub fn new_color_job_id(&self, job_id: &str) -> String {
        let doc = self.color_jobs(job_id);
        next_id("cj", |id| doc.jobs.iter().any(|j| j.id == id))
    }

    pub fn get_ref(&self, job_id: &str, ref_id: &str) -> Option<Reference> {
        self.library(job_id).refs.into_iter().find(|r| r.id == ref_id)
    }
}

/// sRGB -> CIE Lab (D65), for conflict thresholds. Adequate for a
/// "same color or not" gate; the strict CIEDE2000 scoring lives in the
/// evaluation tool (tools/color_eval.py).
pub fn hex_to_lab(hex: &str) -> Option<[f64; 3]> {
    let h = hex.trim().trim_start_matches('#');
    if h.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&h[0..2], 16).ok()? as f64 / 255.0;
    let g = u8::from_str_radix(&h[2..4], 16).ok()? as f64 / 255.0;
    let b = u8::from_str_radix(&h[4..6], 16).ok()? as f64 / 255.0;
    let lin = |c: f64| if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
    let (r, g, b) = (lin(r), lin(g), lin(b));
    let x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047;
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let z = (0.0193 * r + 0.1192 * g + 1.0 * b) / 1.08883;
    let f = |t: f64| if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    Some([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)])
}

pub fn lab_d(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Two hexes are "the same color" within a generous perceptual margin:
/// lighting/highlights vary, identity hues do not (spec 5.3). ΔE76 < 18
/// keeps navy-vs-dark-navy together and splits navy-vs-purple apart.
pub fn same_color(a: &str, b: &str) -> bool {
    match (hex_to_lab(a), hex_to_lab(b)) {
        (Some(x), Some(y)) => lab_d(&x, &y) < 18.0,
        _ => false,
    }
}

/// Deterministic, data-driven prompt (spec Part 8): trigger first, only
/// verified/inferred colors as instructions, unknowns stay unmentioned,
/// style guidance separate from identity, length bounded.
pub fn build_prompt(
    entries: &[(&Character, Option<&Outfit>)],
    color_lock: bool,
    scene_note: Option<&str>,
) -> String {
    let mut lines: Vec<String> = vec![
        "mngclranm".into(),
        "Colorize the black-and-white manga page, following the character colors and outfit colors shown in the reference image.".into(),
    ];
    for (ch, outfit) in entries {
        lines.push(format!("{}:", ch.name));
        for key in ["hair", "eyes", "skin"] {
            if let Some(attr) = ch.attributes.get(key) {
                if let Some(hex) = attr.hex.as_deref().filter(|_| attr.status != "unknown") {
                    lines.push(format!("- {key}: {hex}"));
                }
            }
        }
        // free-form identity attributes (accessories, traits) — text only
        // when they carry a note, never as invented colors.
        if let Some(o) = outfit {
            lines.push(format!("- outfit \"{}\":", o.name));
            for g in &o.garments {
                if let Some(hex) = g.hex.as_deref().filter(|_| g.status != "unknown") {
                    lines.push(format!("- {}: {}", g.name, hex));
                }
            }
        }
    }
    lines.push(
        "Lighting, highlights and shadows may vary naturally, but the base colors above must not change."
            .into(),
    );
    if color_lock {
        lines.push(
            "Do not reinterpret or swap clothing, hair or accessory colors; keep the established palette."
                .into(),
        );
    }
    if let Some(note) = scene_note.map(str::trim).filter(|s| !s.is_empty()) {
        lines.push(note.to_string());
    }
    lines.push("Preserve the original line art, composition and screen tones.".into());
    lines.join("\n")
}

/// The latest canonical board per character (Part 6: never the newest
/// generation — only built & user-managed canonical references).
pub fn latest_canonical<'a>(doc: &'a CanonicalDoc, character_id: &str) -> Option<&'a CanonicalVersion> {
    doc.versions
        .iter()
        .filter(|v| v.character_id == character_id)
        .max_by_key(|v| v.version)
}

/// Validate a hex color string, normalizing to `#RRGGBB` uppercase.
pub fn normalize_hex(s: &str) -> Option<String> {
    let t = s.trim().trim_start_matches('#');
    if t.len() != 6 || !t.bytes().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    Some(format!("#{}", t.to_uppercase()))
}

/// Loose JSON body parse shared by the handlers.
pub fn parse_body(body: &[u8]) -> Value {
    serde_json::from_slice(body).unwrap_or_else(|_| Value::Null)
}

/// A crop only counts as SHOWING a garment color when its cluster clears all
/// of these. The numbers come from a live measurement, not from taste:
/// scanning a black-and-white page proposed `#E1FCCC` (share 0.68) as a shirt
/// color — a greenish paper cast at Lab chroma 24.6, which a chroma-only gate
/// happily accepts. Saturation, lightness and share are what separate that
/// from the navy `#23406E` (share 1.0, S 0.68) a colored page really shows.
pub const GARMENT_MIN_CHROMA: f64 = 20.0; // Lab a*b* distance
pub const GARMENT_MIN_SAT: f64 = 0.30; // HSV saturation: paper casts sit ~0.19
pub const GARMENT_MIN_SHARE: f64 = 0.15; // fabric must fill the box, not speckle it
pub const GARMENT_MIN_VALUE: f64 = 0.15; // near-black is line art, not fabric
pub const GARMENT_MAX_VALUE: f64 = 0.90; // near-white is paper, not fabric

/// The color a crop actually shows: the largest cluster that reads as fabric.
///
/// Manga pages are black-and-white until something colors them, and k-means
/// returns a confident answer either way — graphite on a grey shirt, or a
/// greenish paper cast on white paper. Writing either into a garment slot is
/// the failure mode this exists to prevent: it does not merely look wrong, it
/// makes every later page of the project consistently wrong in a way nobody
/// notices. No qualifying cluster -> no color, and the caller inherits or
/// leaves the slot unknown instead.
pub fn crop_color(palette: &[PaletteEntry]) -> Option<PaletteEntry> {
    palette
        .iter()
        .filter(|p| qualifies_as_garment(&p.hex, p.share))
        .max_by(|a, b| a.share.partial_cmp(&b.share).unwrap_or(std::cmp::Ordering::Equal))
        .cloned()
}

fn qualifies_as_garment(hex: &str, share: f64) -> bool {
    if share < GARMENT_MIN_SHARE {
        return false;
    }
    let Some(lab) = hex_to_lab(hex) else {
        return false;
    };
    if (lab[1] * lab[1] + lab[2] * lab[2]).sqrt() < GARMENT_MIN_CHROMA {
        return false;
    }
    let Some((r, g, b)) = hex_rgb(hex) else {
        return false;
    };
    let (mx, mn) = (r.max(g).max(b), r.min(g).min(b));
    if mx < GARMENT_MIN_VALUE || mx > GARMENT_MAX_VALUE {
        return false;
    }
    mx > 0.0 && (mx - mn) / mx >= GARMENT_MIN_SAT
}

fn hex_rgb(hex: &str) -> Option<(f64, f64, f64)> {
    let h = hex.trim().trim_start_matches('#');
    if h.len() != 6 {
        return None;
    }
    let c = |i: usize| {
        u8::from_str_radix(&h[i * 2..i * 2 + 2], 16)
            .map(|v| v as f64 / 255.0)
            .ok()
    };
    Some((c(0)?, c(1)?, c(2)?))
}

#[cfg(test)]
mod crop_color_tests {
    use super::*;

    fn pal(v: &[(&str, f64)]) -> Vec<PaletteEntry> {
        v.iter()
            .map(|(hex, share)| PaletteEntry { hex: hex.to_string(), share: *share })
            .collect()
    }

    #[test]
    fn grey_dominance_is_not_a_color() {
        // the shape of a B/W page: near-white paper, graphite lines, mid grey
        let p = pal(&[("#F2F1EE", 0.61), ("#2B2B2E", 0.18), ("#8A8A8E", 0.14)]);
        assert!(crop_color(&p).is_none(), "graphite must never become an outfit color");
    }

    /// The regression that matters: this is the palette a REAL black-and-white
    /// page produced for a shirt box. Paper cast at 68% share, and a few
    /// saturated speckles from hatching and background objects.
    #[test]
    fn measured_paper_cast_page_yields_no_color() {
        let p = pal(&[
            ("#E1FCCC", 0.677),
            ("#9F7967", 0.117),
            ("#525A3E", 0.071),
            ("#2C7918", 0.069),
            ("#453331", 0.059),
            ("#9A4E2A", 0.007),
        ]);
        assert!(
            crop_color(&p).is_none(),
            "a paper cast or a 7% speckle is not evidence of a garment color"
        );
    }

    #[test]
    fn fabric_that_fills_the_box_wins() {
        // a colored page: paper/line art around a shirt that fills the crop
        let p = pal(&[("#F4F3F0", 0.41), ("#2B2B2E", 0.14), ("#23406E", 0.38)]);
        let c = crop_color(&p).expect("navy should read as the garment color");
        assert_eq!(c.hex, "#23406E");
    }

    #[test]
    fn largest_qualifying_cluster_is_preferred() {
        let p = pal(&[("#23406E", 0.34), ("#7A2878", 0.22), ("#EFEFEF", 0.40)]);
        assert_eq!(crop_color(&p).unwrap().hex, "#23406E");
    }

    #[test]
    fn near_white_pastel_is_not_claimed() {
        // a pale dress on pale paper is genuinely unreadable: unknown is honest
        let p = pal(&[("#EFEFEF", 0.50), ("#F7D0BC", 0.30)]);
        assert!(crop_color(&p).is_none());
    }

    #[test]
    fn empty_or_unparsable_palette_has_no_answer() {
        assert!(crop_color(&[]).is_none());
        assert!(crop_color(&pal(&[("notahex", 0.9)])).is_none());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn char_fixture() -> Character {
        let mut attributes = BTreeMap::new();
        attributes.insert(
            "hair".to_string(),
            ColorAttribute {
                status: "verified".into(),
                hex: Some("#191919".into()),
                ..Default::default()
            },
        );
        attributes.insert(
            "eyes".to_string(),
            ColorAttribute {
                status: "inferred".into(),
                hex: Some("#3E6EC8".into()),
                ..Default::default()
            },
        );
        attributes.insert("jacket".to_string(), ColorAttribute::default());
        Character {
            id: "ch-1".into(),
            name: "Aiko".into(),
            notes: String::new(),
            attributes,
            created_at: 0,
        }
    }

    #[test]
    fn prompt_carries_trigger_never_unknowns() {
        let ch = char_fixture();
        let outfit = Outfit {
            id: "of-1".into(),
            character_id: "ch-1".into(),
            name: "uniform".into(),
            garments: vec![
                Garment {
                    name: "jacket".into(),
                    gid: Some("gm-1".into()),
                    category: Some("jacket".into()),
                    subtype: None,
                    hex: Some("#233E78".into()),
                    status: "verified".into(),
                    source_ref_id: None,
                    attrs: Default::default(),
                    notes: String::new(),
                },
                Garment {
                    name: "tie".into(),
                    gid: Some("gm-2".into()),
                    category: Some("tie".into()),
                    subtype: None,
                    hex: None,
                    status: "unknown".into(),
                    source_ref_id: None,
                    attrs: Default::default(),
                    notes: String::new(),
                },
            ],
            status: "confirmed".into(),
            source_page: None,
            scene_notes: String::new(),
            created_at: 0,
        };
        let p = build_prompt(&[(&ch, Some(&outfit))], true, None);
        assert!(p.starts_with("mngclranm"));
        assert!(p.contains("#191919") && p.contains("#233E78"));
        assert!(!p.contains("tie:")); // unknown never asserted
        assert!(p.to_lowercase().contains("base colors"));
    }

    #[test]
    fn same_color_holds_under_lighting_shifts_not_hue_swaps() {
        assert!(same_color("#233E78", "#1A2E5C")); // navy under night light
        assert!(!same_color("#233E78", "#7A2878")); // navy vs purple
    }

    #[test]
    fn hex_normalizes() {
        assert_eq!(normalize_hex(" 233e78 ").as_deref(), Some("#233E78"));
        assert_eq!(normalize_hex("#12"), None);
        assert_eq!(normalize_hex("zzzzzz"), None);
    }

    #[test]
    fn clothing_fields_default_when_absent_old_json_loads() {
        // an outfits.json written BEFORE the clothing layer must load with
        // the new fields defaulted — no migration step exists by design.
        let doc: OutfitsDoc = serde_json::from_str(
            r##"{"outfits":[{"id":"of-1","character_id":"ch-1","name":"old",
                "garments":[{"name":"jacket","hex":"#233E78","status":"verified",
                             "source_ref_id":null,"notes":""}],
                "scene_notes":"","created_at":0}]}"##,
        )
        .unwrap();
        let o = &doc.outfits[0];
        assert_eq!(o.status, "confirmed");
        assert_eq!(o.source_page, None);
        assert_eq!(o.garments[0].gid, None);
        assert_eq!(o.garments[0].category, None);
        assert!(o.garments[0].attrs.is_empty());

        // refs written before the garment link still load
        let lib: LibraryDoc = serde_json::from_str(
            r#"{"refs":[{"id":"ref-1","category":"outfit","file":"ref-1.png",
                "notes":"","palette":[],"created_at":0}]}"#,
        )
        .unwrap();
        assert_eq!(lib.refs[0].garment_id, None);
    }

    #[test]
    fn garment_attrs_round_trip() {
        let g: Garment = serde_json::from_str(
            r#"{"name":"blazer","gid":"gm-9","category":"blazer","status":"unknown",
                "attrs":{"sleeve":{"value":"long","status":"inferred","confidence":0.7},
                         "collar":{"status":"unknown"}},
                "notes":""}"#,
        )
        .unwrap();
        assert_eq!(g.attrs["sleeve"].value.as_deref(), Some("long"));
        assert_eq!(g.attrs["sleeve"].confidence, Some(0.7));
        assert_eq!(g.attrs["collar"].status, "unknown");
        let back = serde_json::to_string(&g).unwrap();
        assert!(back.contains("\"sleeve\"") && back.contains("inferred"));
    }
}
