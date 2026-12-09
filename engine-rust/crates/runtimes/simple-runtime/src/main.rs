use std::{
    fs::{create_dir_all, File},
    io::Write,
    path::PathBuf,
};

use clap::Parser as _;
use config::Config;
use html::HtmlRenderer;
use log::{error, info, warn};
use tracing_subscriber::EnvFilter;
use walkdir::WalkDir;

use crate::{
    settings::{Renderer, Settings},
    setup::Models,
    update::{check_crate_version, check_cuda},
};

mod api;
mod cache;
pub mod cli;
mod debug;
mod dict;
mod execute;
pub mod settings;
pub mod setup;
mod ui;
mod update;
mod ws;

#[tokio::main]
async fn main() {
    let cli = cli::Cli::parse();
    let (level, ort_level) = match cli.verbose {
        3 | 2 => ("debug", "ort=debug"),
        1 => ("info", "ort=warn"),
        _ => ("warn", "ort=error"),
    };

    let base_filter = EnvFilter::new(level);
    let filter = base_filter.add_directive(ort_level.parse().unwrap());

    tracing_subscriber::fmt()
        .with_level(true)
        .with_target(true)
        .with_env_filter(filter)
        .init();
    let mut cuda = check_cuda();
    if std::env::var("ENGINE_EP").is_ok_and(|v| v.eq_ignore_ascii_case("cpu")) {
        cuda = false;
        info!("ENGINE_EP=cpu: forcing CPU execution provider for ONNX models");
    }
    if !cuda && cfg!(all(target_arch = "x86_64", not(target_os = "macos"))) {
        warn!("CUDA is not available")
    }
    let _ = check_crate_version("frederik-uni/Suiren Engine").await;

    let mut models = Models::new(
        cli.max_batch_size_upscaler,
        cli.max_batch_size_ocr,
        true,
        cuda,
    )
    .await;
    match cli.command {
        cli::Commands::Cli {
            input,
            output,
            config,
            overwrite,
        } => {
            let mut input_list = WalkDir::new(&input)
                .into_iter()
                .filter_map(|v| v.ok())
                .map(|v| v.path().to_path_buf())
                .filter(|v| v.is_file())
                .filter(|v| !v.to_string_lossy().starts_with("."))
                .map(|v| v.strip_prefix(&input).map(|v| v.to_path_buf()).unwrap_or(v))
                //TODO: add other extensions
                .filter(|v| {
                    ["png", "jpg", "jpeg", "webp"].contains(
                        &v.extension()
                            .map(|v| v.to_string_lossy())
                            .unwrap_or_default()
                            .to_lowercase()
                            .as_str(),
                    )
                })
                .collect::<Vec<_>>();
            // Deterministic page order — the cross-page translation context
            // depends on pages being processed in reading order.
            input_list.sort();
            info!("cli: {} input file(s) under {:?}", input_list.len(), input);
            for v in &input_list {
                info!("  input: {v:?}");
            }
            let settings = match &config {
                Some(cfg_path) => {
                    let f = File::open(cfg_path).expect("Failed to open config file");
                    serde_json::from_reader(f).expect("Failed to parse settings JSON")
                }
                None => Settings::default(),
            };
            let out_ext = settings.render.renderer.extension();
            if !overwrite {
                input_list = input_list
                    .into_iter()
                    .filter(|v| {
                        let mut path = output.join(v);
                        path.set_extension(out_ext);
                        !path.exists()
                    })
                    .collect::<Vec<_>>();
            }

            for path in input_list {
                info!("Processing {}", path.display());
                let mut output = output.join(&path);
                let path = input.join(path);
                if !path.exists() || !path.is_file() {
                    warn!("File {} cant be found", path.display());
                    continue;
                }
                let img = match image::open(&path) {
                    Ok(img) => img,
                    Err(err) => {
                        error!("Failed to open image {}: {}", path.display(), err);
                        continue;
                    }
                };
                let debug_path = if cli.verbose > 2 {
                    let id = uuid::Uuid::new_v4();
                    let p = PathBuf::from(format!("debug/{}", id.to_string()));
                    create_dir_all(&p).expect("Failed to create debug directory");
                    Some(p)
                } else {
                    None
                };
                let exp = models.execute(img, &settings, debug_path).await.unwrap();
                let exp = match exp {
                    Some(v) => v,
                    None => {
                        info!("Failed to detect any translatable content");
                        continue;
                    }
                };
                output.set_extension(out_ext);
                if settings.render.renderer == Renderer::Html {
                    let (data, _) = HtmlRenderer::render(vec![exp], None, false);
                    if let Some(parent) = output.parent() {
                        create_dir_all(parent).expect("Failed to create parent directory");
                        html::copy_files(parent).expect("Failed to copy important js files");
                    }
                    File::create(output).unwrap().write_all(&data).unwrap();
                } else if settings.render.renderer == Renderer::Png {
                    let mut renderer = png::PngRenderer::default();
                    let rendered = renderer.render(exp, png::PngRenderConfig::default());
                    let img = rendered
                        .to_image()
                        .expect("Failed to convert rendered image");
                    if let Some(parent) = output.parent() {
                        create_dir_all(parent).expect("Failed to create parent directory");
                    }
                    img.save(&output)
                        .expect("Failed to save rendered png");
                } else {
                    let bin = exp.export();
                    if let Some(parent) = output.parent() {
                        create_dir_all(parent).expect("Failed to create parent directory");
                    }
                    File::create(output).unwrap().write_all(&bin).unwrap();
                }
            }
        }
        cli::Commands::Ws { port } => {
            let port = port
                .or_else(|| {
                    std::env::var("ENGINE_WS_PORT")
                        .ok()
                        .and_then(|v| v.parse().ok())
                })
                .unwrap_or(30767);
            ws::main(port, models).await.unwrap();
        }
        cli::Commands::Api { host, port } => api::main(&host, port).await.unwrap(),
        cli::Commands::Ui => {
            let native_options = eframe::NativeOptions {
                viewport: egui::ViewportBuilder::default()
                    .with_inner_size([400.0, 300.0])
                    .with_min_inner_size([300.0, 220.0]),
                // .with_icon(
                //     // NOTE: Adding an icon is optional
                //     eframe::icon_data::from_png_bytes(
                //         &include_bytes!("../assets/icon-256.png")[..],
                //     )
                //     .expect("Failed to load icon"),
                // ),
                ..Default::default()
            };
            eframe::run_native(
                "Suiren Engine",
                native_options,
                Box::new(|cc| Ok(Box::new(ui::MitApp::new(cc)))),
            )
            .expect("Failed to run egui");
            return;
        }
    }
}
