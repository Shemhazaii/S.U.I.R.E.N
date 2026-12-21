//! taggerd — optional WD auto-tagger sidecar (runs OUTSIDE the translation
//! pipeline). Accepts image files, directories, or .zip/.cbz archives and
//! prints page-level tags plus an entry-level aggregated tag set as JSON.
//!
//! Same model store + EP selection as the engine (honors ENGINE_EP=cpu and
//! the ORT_DYLIB_PATH dynamic-lib setup).

use std::{io::Read, path::PathBuf};

use anyhow::{bail, Context, Result};
use base_util::onnx::all_providers;
use clap::Parser;
use image::DynamicImage;
use interface_model::db::ModelDb;
use serde::Serialize;
use wd_tagger::{aggregate, model_source, Tagger};

#[derive(Parser)]
#[command(about = "WD booru tagger for untagged uploads (zip/cbz/images)")]
struct Args {
    /// Image files, folders, or .zip/.cbz archives.
    paths: Vec<PathBuf>,
    /// wd-eva02-large-v3 (accurate) or wd-vit-tagger-v3 (fast).
    #[arg(long, default_value = wd_tagger::MODEL_EVA02)]
    model: String,
    /// Per-tag sigmoid threshold.
    #[arg(long, default_value_t = 0.35)]
    thr: f32,
    /// Fraction of sampled pages a tag must clear `thr` on to survive entry-level.
    #[arg(long, default_value_t = 0.15)]
    min_frac: f32,
    /// Cap per page / per entry.
    #[arg(long, default_value_t = 50)]
    top: usize,
    /// Max pages to sample from an archive (evenly spread). 0 = all.
    #[arg(long, default_value_t = 0)]
    sample: usize,
    #[arg(long)]
    no_agg: bool,
}

#[derive(Serialize)]
struct PageOut {
    file: String,
    hits: Vec<TagScore>,
}

#[derive(Serialize)]
struct TagScore {
    tag: String,
    score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pages: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    library_tag: Option<String>,
}

#[derive(Serialize)]
struct Out {
    model: String,
    pages: Vec<PageOut>,
    #[serde(skip_serializing_if = "Option::is_none")]
    entry: Option<Vec<TagScore>>,
}

fn main() -> Result<()> {
    env_logger::init_from_env(env_logger::Env::default().default_filter_or("info"));
    // Surface cold model downloads to the parent (service) as machine-readable
    // stderr lines so the web library can show its model_download byte bar —
    // otherwise a first tagging run looks frozen for minutes (no toast).
    interface_model::db::set_download_progress_hook(std::sync::Arc::new(|label, done, total| {
        use std::sync::atomic::{AtomicU64, Ordering};
        static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
        let last = LAST.swap(done, Ordering::Relaxed);
        if done == 0 || (total > 0 && done >= total) || done.saturating_sub(last) >= 1_000_000 {
            eprintln!("MODELDL\t{label}\t{done}\t{total}");
        }
    }));
    let args = Args::parse();

    // ModelDb layout: models/tagger/<model>/{model.onnx,selected_tags.csv}
    let db = ModelDb {};
    let onnx = {
        let src = model_source(&args.model, "model.onnx").context("unknown --model")?;
        db.get("tagger", &args.model, "model.onnx", src.url, src.hash)?
    };
    let csv = {
        let src = model_source(&args.model, "selected_tags.csv")
            .context("unknown --model for tags csv")?;
        db.get("tagger", &args.model, "selected_tags.csv", src.url, src.hash)?
    };
    let dir = onnx.parent().context("model dir")?.to_path_buf();
    if dir.join("selected_tags.csv").canonicalize()? != csv.canonicalize()? {
        // ModelDb may hand back a path elsewhere; the loader wants both in one dir.
        bail!("model and tags csv must sit in {} (model store corruption?)", dir.display());
    }
    let mut tagger = Tagger::load(&dir, &all_providers())?;

    let mut images: Vec<(String, DynamicImage)> = Vec::new();
    for p in &args.paths {
        if p.is_dir() {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(p)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|f| is_img(f))
                .collect();
            entries.sort();
            for f in entries {
                images.push((f.display().to_string(), load(&f)?));
            }
        } else if is_archive(p) {
            images.extend(load_archive(p)?);
        } else {
            images.push((p.display().to_string(), load(p)?));
        }
    }
    if images.is_empty() {
        bail!("no readable images in {:?}", args.paths);
    }
    if args.sample > 0 && images.len() > args.sample {
        let n = images.len();
        images = (0..args.sample)
            .map(|i| images[i * n / args.sample].clone())
            .collect();
    }

    let mut pages = Vec::new();
    let mut all_scores = Vec::new();
    for (name, img) in &images {
        let s = tagger.scores(img)?;
        let hits = tagger
            .top(&s, args.thr, args.top)
            .into_iter()
            .map(|h| TagScore {
                tag: h.tag,
                score: (h.score * 1000.0 / 1000.0),
                kind: Some(h.kind.to_string()),
                pages: None,
                library_tag: None,
            })
            .collect();
        pages.push(PageOut {
            file: name.clone(),
            hits,
        });
        all_scores.push(s);
    }

    let entry = (!args.no_agg).then(|| {
        aggregate(&tagger, &all_scores, args.thr, args.min_frac, args.top)
            .into_iter()
            .map(|(tag, kind, pcount, score)| TagScore {
                library_tag: wd_tagger::library_synonym(&tag).map(str::to_string),
                tag,
                kind: Some(kind.to_string()),
                pages: Some(pcount),
                score,
            })
            .collect()
    });

    let out = Out {
        model: args.model,
        pages,
        entry,
    };
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

fn is_img(f: &std::path::Path) -> bool {
    matches!(
        f.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase())
            .as_deref(),
        Some("png") | Some("jpg") | Some("jpeg") | Some("webp") | Some("bmp")
    )
}

fn is_archive(f: &std::path::Path) -> bool {
    matches!(
        f.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase())
            .as_deref(),
        Some("zip") | Some("cbz")
    )
}

fn load(f: &std::path::Path) -> Result<image::DynamicImage> {
    image::ImageReader::open(f)
        .with_context(|| format!("open {}", f.display()))?
        .with_guessed_format()
        .with_context(|| format!("guess {}", f.display()))?
        .decode()
        .with_context(|| format!("decode {}", f.display()))
}

fn load_archive(f: &std::path::Path) -> Result<Vec<(String, image::DynamicImage)>> {
    let file = std::fs::File::open(f).with_context(|| format!("open {}", f.display()))?;
    let mut zip = zip::ZipArchive::new(file)?;
    let mut out = Vec::new();
    for i in 0..zip.len() {
        let mut e = zip.by_index(i)?;
        let name = e.name().to_string();
        if !is_img(std::path::Path::new(&name)) || name.contains('/') || name.starts_with('.') {
            continue;
        }
        let mut buf = Vec::new();
        e.read_to_end(&mut buf)?;
        let cur = std::io::Cursor::new(buf);
        let img = image::ImageReader::new(cur)
            .with_guessed_format()
            .with_context(|| format!("guess {name}"))?
            .decode()
            .with_context(|| format!("decode {name}"))?;
        out.push((format!("{}::{name}", f.display()), img));
    }
    Ok(out)
}
