//! WD booru tagger (SmilingWolf wd-*-tagger-v3 family).
//!
//! Classifies an image against the selected Danbooru tag vocabulary
//! (~10.8k tags incl. explicit content tags). Used OUTSIDE the translation
//! pipeline as an optional pre-step to give untagged uploads (bare zips)
//! usable tags.
//!
//! ONNX contract (verified empirically, do NOT "fix" to match config.json —
//! the pretrained_cfg mean/std there does NOT apply to the exported graph):
//!   input  "input"  [1, 448, 448, 3] f32, RGB, RAW 0-255 values (NHWC,
//!          stretched to square). Normalized input yields garbage confidences.
//!   output "output" [1, num_tags]   f32, sigmoid scores already applied.

use std::path::Path;

use anyhow::{bail, Context, Result};
use base_util::onnx::{new_session, Providers};
use image::{imageops::FilterType, DynamicImage};
use interface_model::ModelSource;
use ndarray::Array;
use ort::{session::Session, value::Tensor};

pub const RES: usize = 448;
pub const MODEL_VIT: &str = "wd-vit-tagger-v3";
pub const MODEL_EVA02: &str = "wd-eva02-large-v3";

/// Registry for ModelDb: kind "tagger", name = key. Hashes are the sha256 of
/// the exact HF `resolve/main` files (pinned — never rename these URLs).
pub fn model_source(model: &str, file: &str) -> Option<ModelSource> {
    let (url, hash) = match (model, file) {
        (MODEL_VIT, "model.onnx") => (
            "https://huggingface.co/SmilingWolf/wd-vit-tagger-v3/resolve/main/model.onnx",
            "35f23693620b668f4d53fd3c62bf65e40af739bc52c7eb0fbc49258b58d065b6",
        ),
        (MODEL_EVA02, "model.onnx") => (
            "https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3/resolve/main/model.onnx",
            "9e768793060c7939b277ccb382783e8670e8a042d29d77aa736be0c8cc898bfc",
        ),
        // Both v3 repos ship the identical selected_tags.csv.
        (MODEL_VIT, "selected_tags.csv") | (MODEL_EVA02, "selected_tags.csv") => (
            "https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3/resolve/main/selected_tags.csv",
            "298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217",
        ),
        _ => return None,
    };
    Some(ModelSource { url, hash })
}

pub struct Hit {
    pub tag: String,
    pub score: f32,
    /// WD category: general / character / copyright.
    pub kind: &'static str,
}

pub struct Tagger {
    session: Session,
    tags: Vec<String>,
    kinds: Vec<&'static str>,
}

impl Tagger {
    /// `model_dir` holds `model.onnx` + `selected_tags.csv`.
    pub fn load(model_dir: &Path, providers: &[Providers]) -> Result<Self> {
        let session = new_session(providers)?
            .commit_from_file(model_dir.join("model.onnx"))
            .with_context(|| format!("open {}", model_dir.display()))?;
        let csv = std::fs::read_to_string(model_dir.join("selected_tags.csv"))
            .with_context(|| format!("read {}", model_dir.display()))?;
        let (tags, kinds) = parse_tags_csv(&csv)?;
        Ok(Tagger {
            session,
            tags,
            kinds,
        })
    }

    pub fn tag_count(&self) -> usize {
        self.tags.len()
    }

    pub fn tag_kind(&self, idx: usize) -> &'static str {
        self.kinds.get(idx).copied().unwrap_or("general")
    }

    pub fn tag_index(&self, tag: &str) -> Option<usize> {
        self.tags.iter().position(|t| t == tag)
    }

    /// Sigmoid scores for every tag in vocab order.
    pub fn scores(&mut self, img: &DynamicImage) -> Result<Vec<f32>> {
        let img = img
            .resize_exact(RES as u32, RES as u32, FilterType::CatmullRom)
            .to_rgb8();
        let batch = Array::from_shape_vec((1, RES, RES, 3), img.into_raw())
            .context("reshape NHWC")?
            .mapv(|x| x as f32);
        let tensor = Tensor::from_array(batch)?;
        let outputs = self.session.run(ort::inputs!["input" => tensor])?;
        let out = outputs["output"].try_extract_array::<f32>()?;
        Ok(out.iter().copied().collect())
    }

    /// Highest-scoring tags at or above `thr`, capped at `top_k`.
    pub fn top(&self, scores: &[f32], thr: f32, top_k: usize) -> Vec<Hit> {
        let mut idx: Vec<usize> = (0..scores.len()).filter(|&i| scores[i] >= thr).collect();
        idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        idx.truncate(top_k);
        idx.into_iter()
            .map(|i| Hit {
                tag: self.tags[i].clone(),
                score: scores[i],
                kind: self.tag_kind(i),
            })
            .collect()
    }
}

/// `selected_tags.csv` header: `tag_id,name,category,count` — keep `name`
/// and map `category` (0=general, 4=character, 9=copyright) to a stable kind.
fn parse_tags_csv(csv: &str) -> Result<(Vec<String>, Vec<&'static str>)> {
    let mut names = Vec::new();
    let mut kinds = Vec::new();
    for (n, line) in csv.lines().enumerate() {
        if n == 0 {
            continue; // header
        }
        let mut cols = line.split(',');
        match (cols.next(), cols.next(), cols.next()) {
            (Some(_), Some(name), Some(cat)) if !name.is_empty() => {
                names.push(name.to_string());
                kinds.push(match cat.trim() {
                    "4" => "character",
                    "9" => "copyright",
                    _ => "general",
                });
            }
            _ => bail!("selected_tags.csv line {n}: missing name field"),
        }
    }
    if names.is_empty() {
        bail!("selected_tags.csv: no tags parsed");
    }
    Ok((names, kinds))
}

/// Entry-level aggregation over per-page score vectors: a tag survives when
/// it clears `thr` on at least `ceil(N * min_frac)` pages; reported score is
/// the mean of the pages that voted for it. Max-over-pages alone lets a
/// single cover/text page mislabel the whole entry.
pub fn aggregate(
    tagger: &Tagger,
    pages: &[Vec<f32>],
    thr: f32,
    min_frac: f32,
    top_k: usize,
) -> Vec<(String, &'static str, usize, f32)> {
    if pages.is_empty() {
        return Vec::new();
    }
    let min_pages = ((pages.len() as f32) * min_frac).ceil().max(1.0) as usize;
    let mut votes: Vec<(usize, usize, f32)> = Vec::new();
    for i in 0..tagger.tag_count() {
        let (mut v, mut s) = (0usize, 0f32);
        for p in pages {
            if p[i] >= thr {
                v += 1;
                s += p[i];
            }
        }
        if v >= min_pages {
            votes.push((i, v, s / v as f32));
        }
    }
    votes.sort_by(|a, b| b.2.total_cmp(&a.2));
    votes.truncate(top_k);
    votes
        .into_iter()
        .map(|(i, v, s)| (tagger.tags[i].clone(), tagger.tag_kind(i), v, s))
        .collect()
}

/// Small starter map WD vocab name -> manga-library tag name (nhentai-style,
/// spaced). Deliberately partial: only pairs that mean the SAME thing.
/// `sole female` != `1girl` (whole-work count vs per-page), so it stays out.
pub fn library_synonym(tag: &str) -> Option<&'static str> {
    Some(match tag {
        "large_breasts" | "huge_breasts" => "big breasts",
        "fellatio" => "blowjob",
        "anal" => "anal",
        "bondage" => "bondage",
        "footjob" => "footjob",
        "handjob" => "handjob",
        _ => return None,
    })
}

/// Convenience for callers that only need (page -> top hits).
pub fn page_hits(tagger: &mut Tagger, img: &DynamicImage, thr: f32, top_k: usize) -> Result<Vec<Hit>> {
    let s = tagger.scores(img)?;
    Ok(tagger.top(&s, thr, top_k))
}
