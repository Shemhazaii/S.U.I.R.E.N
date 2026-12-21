//! File layout on disk + ZIP in/out. Mirrors the Java service:
//!   <root>/uploads/<jobId>/{input.zip, extracted/**, meta/**}
//!   <root>/results/<jobId>/{translated/**, translated.zip}
//! The engine addresses the same tree as `files/...` relative to its own
//! root (ENGINE_ROOT), so storage root must live at <engine>/files.

use std::fs::File;
use std::io::{copy, Write};
use std::path::{Path, PathBuf};

use serde_json::Value;
use thiserror::Error;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

pub const IMAGE_EXTS: [&str; 5] = ["jpg", "jpeg", "png", "webp", "bmp"];

const MAX_ENTRIES: usize = 10_000;
const MAX_EXPANDED_BYTES: u64 = 2 * 1024 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum StorageError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Zip(#[from] zip::result::ZipError),
    #[error("ZIP archive contains an unsafe path")]
    UnsafePath,
    #[error("ZIP archive contains too many entries")]
    TooManyEntries,
    #[error("Expanded ZIP exceeds the 2 GiB limit")]
    TooLarge,
    #[error("Invalid ZIP archive")]
    InvalidArchive,
}

pub struct Storage {
    pub root: PathBuf,
}

impl Storage {
    pub fn from_env() -> Self {
        let root = std::env::var("TRANSLATION_STORAGE_ROOT")
            .unwrap_or_else(|_| "files".to_string());
        Self {
            root: PathBuf::from(root),
        }
    }

    pub fn uploads(&self, job_id: &str) -> PathBuf {
        self.root.join("uploads").join(job_id)
    }

    pub fn extracted(&self, job_id: &str) -> PathBuf {
        self.uploads(job_id).join("extracted")
    }

    pub fn meta(&self, job_id: &str) -> PathBuf {
        self.uploads(job_id).join("meta")
    }

    pub fn results(&self, job_id: &str) -> PathBuf {
        self.root.join("results").join(job_id)
    }

    pub fn translated(&self, job_id: &str) -> PathBuf {
        self.results(job_id).join("translated")
    }

    pub fn archive(&self, job_id: &str) -> PathBuf {
        self.results(job_id).join("translated.zip")
    }

    /// Recursively count supported images under `dir`, skipping the
    /// `backgrounds`/`blocks` sidecar folders (same rule as the pages API).
    pub fn count_images(&self, dir: &Path) -> usize {
        let mut count = 0usize;
        let mut stack = vec![dir.to_path_buf()];
        while let Some(current) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&current) else { continue };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    let name = path.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
                    if name != "backgrounds" && name != "blocks" {
                        stack.push(path);
                    }
                } else if Self::is_supported_image(&path) {
                    count += 1;
                }
            }
        }
        count
    }

    /// Path relative to the ENGINE root (`files/...`) as the Suiren engine's
    /// WS commands expect. Returns None when the path escapes the root.
    pub fn engine_rel(&self, path: &Path) -> Option<String> {
        let rel = path.strip_prefix(&self.root).ok()?;
        if rel.as_os_str().is_empty() {
            return None;
        }
        Some(format!(
            "files/{}",
            rel.to_string_lossy().replace('\\', "/")
        ))
    }

    pub fn is_supported_image(path: &Path) -> bool {
        let Some(name) = path.file_name() else {
            return false;
        };
        let name = name.to_string_lossy().to_lowercase();
        let Some(dot) = name.rfind('.') else {
            return false;
        };
        dot > 0 && dot + 1 < name.len() && IMAGE_EXTS.contains(&&name[dot + 1..])
    }

    /// Extract page images into `dest`, non-image members (ComicInfo.xml …)
    /// into `meta` so the engine only ever sees images and packaging can
    /// re-inject the rest later. macOS junk is dropped entirely.
    pub fn extract_archive(
        &self,
        archive: &Path,
        dest: &Path,
        meta_dest: &Path,
    ) -> Result<(), StorageError> {
        let file = File::open(archive).map_err(|_| StorageError::InvalidArchive)?;
        let mut zip = match ZipArchive::new(file) {
            Ok(z) => z,
            Err(zip::result::ZipError::InvalidArchive(_)) => {
                return Err(StorageError::InvalidArchive);
            }
            Err(e) => return Err(e.into()),
        };

        if zip.len() > MAX_ENTRIES {
            return Err(StorageError::TooManyEntries);
        }

        let mut expanded: u64 = 0;
        for i in 0..zip.len() {
            let entry = zip.by_index(i)?;
            let name = entry.name().to_string();

            let leaf = name.rsplit('/').next().unwrap_or(&name);
            if name.starts_with("__MACOSX/") || name.contains("/.__") || leaf.starts_with('.') {
                continue;
            }

            let Some(rel) = entry.enclosed_name() else {
                return Err(StorageError::UnsafePath);
            };

            let root = if Self::is_supported_image(&rel) {
                dest
            } else {
                meta_dest
            };
            let target = root.join(&rel);

            if entry.is_dir() {
                std::fs::create_dir_all(&target)?;
                continue;
            }
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent)?;
            }

            let mut reader = entry;
            let mut out = std::io::BufWriter::new(File::create(&target)?);
            let mut buf = [0u8; 8192];
            loop {
                let n = reader.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                expanded += n as u64;
                if expanded > MAX_EXPANDED_BYTES {
                    return Err(StorageError::TooLarge);
                }
                out.write_all(&buf[..n])?;
            }
        }
        Ok(())
    }

    /// Zip the translated pages (top level only — editor artifacts under
    /// blocks/ and backgrounds/ are excluded) plus the side-car meta files,
    /// atomically replacing results/<jobId>/translated.zip.
    pub fn package_batch(&self, job_id: &str) -> Result<PathBuf, StorageError> {
        self.package_batch_with_tags(job_id, None)
    }

    /// As above, but embeds the generated WD tags: injected into
    /// ComicInfo.xml (<Genre>/<Tags>) and written verbatim as tags.json at
    /// the archive root — readers keep searchable metadata after export.
    pub fn package_batch_with_tags(
        &self,
        job_id: &str,
        wd_tags: Option<&serde_json::Value>,
    ) -> Result<PathBuf, StorageError> {
        let source = self.translated(job_id);
        let archive = self.archive(job_id);
        if !source.is_dir() {
            return Err(StorageError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("Translated output directory does not exist: {}", source.display()),
            )));
        }
        std::fs::create_dir_all(archive.parent().unwrap_or(Path::new(".")))?;
        let tmp = archive.with_extension("zip.tmp");

        let result = (|| -> Result<(), StorageError> {
            let mut zip = ZipWriter::new(File::create(&tmp)?);
            let options = SimpleFileOptions::default()
                .compression_method(CompressionMethod::Deflated);

            let mut pages: Vec<PathBuf> = Vec::new();
            collect_files(&source, &mut pages)?;
            pages.sort();
            for path in pages {
                let rel = path.strip_prefix(&source).unwrap();
                let mut comps = rel.iter();
                if let Some(top) = comps.next() {
                    let top = top.to_string_lossy();
                    if rel.iter().count() > 1
                        && (top == "blocks" || top == "backgrounds" || top == "originals")
                    {
                        continue;
                    }
                }
                let entry = rel.to_string_lossy().replace('\\', "/");
                if entry.ends_with(".zip") {
                    continue;
                }
                zip.start_file(&entry, options)?;
                let mut input = std::io::BufReader::new(File::open(path)?);
                copy(&mut input, &mut zip)?;
            }

            let meta_dir = self.meta(job_id);
            let tag_names: Vec<String> = wd_tags
                .and_then(|t| t.get("tags").and_then(Value::as_array))
                .map(|arr| {
                    arr.iter()
                        .filter_map(|t| t.get("tag").and_then(Value::as_str))
                        .take(30)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let mut saw_comicinfo = false;
            if meta_dir.is_dir() {
                let mut metas: Vec<PathBuf> = Vec::new();
                collect_files(&meta_dir, &mut metas)?;
                metas.sort();
                for path in metas {
                    let entry = path
                        .strip_prefix(&meta_dir)
                        .unwrap()
                        .to_string_lossy()
                        .replace('\\', "/");
                    if entry == "ComicInfo.xml" && !tag_names.is_empty() {
                        saw_comicinfo = true;
                        let raw = std::fs::read_to_string(path).unwrap_or_default();
                        let patched = inject_comicinfo_tags(&raw, &tag_names);
                        zip.start_file(&entry, options)?;
                        zip.write_all(patched.as_bytes())?;
                        continue;
                    }
                    zip.start_file(&entry, options)?;
                    let mut input = std::io::BufReader::new(File::open(path)?);
                    copy(&mut input, &mut zip)?;
                }
            }
            if !tag_names.is_empty() {
                if !saw_comicinfo {
                    let xml = format!(
                        "<?xml version=\"1.0\"?>\n<ComicInfo>\n  <Genre>{}</Genre>\n  <Tags>{}</Tags>\n</ComicInfo>\n",
                        xml_escape(&tag_names.join(", ")),
                        xml_escape(&tag_names.join(", "))
                    );
                    zip.start_file("ComicInfo.xml", options)?;
                    zip.write_all(xml.as_bytes())?;
                }
                if let Some(t) = wd_tags {
                    zip.start_file("tags.json", options)?;
                    zip.write_all(serde_json::to_vec_pretty(t).unwrap_or_default().as_slice())?;
                }
            }
            zip.finish()?;
            Ok(())
        })();

        match result {
            Ok(()) => {
                std::fs::rename(&tmp, &archive)?;
                Ok(archive)
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                Err(e)
            }
        }
    }
}

use std::io::Read;

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), std::io::Error> {
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            collect_files(&path, out)?;
        } else if path.is_file() {
            out.push(path);
        }
    }
    Ok(())
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Add <Genre>/<Tags> to an existing ComicInfo.xml (readers like Komga/Tachiyomi
/// surface these), keeping any values the source archive already had.
fn inject_comicinfo_tags(xml: &str, names: &[String]) -> String {
    let Some(pos) = xml.rfind("</ComicInfo>") else {
        return xml.to_string();
    };
    let joined = xml_escape(&names.join(", "));
    let mut out = String::with_capacity(xml.len() + 1024);
    out.push_str(&xml[..pos]);
    if !xml.contains("<Genre>") {
        out.push_str(&format!("\n  <Genre>{joined}</Genre>"));
    }
    if !xml.contains("<Tags>") {
        out.push_str(&format!("\n  <Tags>{joined}</Tags>"));
    }
    out.push_str(&xml[pos..]);
    out
}
