// Censor-bar decensor: heuristic detection of stacked solid black bars
// (clean-room reimplementation of the bar-v4 detector: per-row dark runs ->
// strip merge -> geometry/density filters -> vertical stack voting), then one
// diffusion edit pass that redraws what the bars cover. Runs before the
// detector so OCR and inpainting never see bar pixels, and the redrawn
// anatomy is available to every later stage.
//
// Detection here is deliberately conservative: a region only repaints when at
// least two bars stack vertically in the same x-range — single dark strips
// (speed lines, frames, hair) never trigger a generation on their own.

use interface_image::{Mask, RawImage};

use crate::{
    execute::{seg_bars, seg_white_bars, ImageProcessor},
    settings::{DecensorSettings, Inpainter},
    setup::Models,
};

// ---------------------------------------------------------------------------
// Learned segmentor path (P2): Er0mangaSeg (mmpretrain ConvNeXt-tiny + mmseg
// UPerHead, classes 0=bg 1=bars) exported to ONNX (see
// ~/Projects/suiren/tools/er0seg). Replaces the stacked-bar heuristic when
// `decensor.seg_model` is on; the heuristic stays as the fallback.
// ---------------------------------------------------------------------------

/// Fixed export size of the ONNX graph (train/test size of the source model).
const SEG_SIZE: usize = 1024;
/// mmseg SegDataPreProcessor constants, BGR order (bgr_to_rgb=True reverses
/// the config's RGB mean/std; the tensor channel order stays BGR).
const SEG_MEAN: [f32; 3] = [103.530, 116.280, 123.675];
const SEG_STD: [f32; 3] = [57.375, 57.120, 58.395];
/// Connected components smaller than this (page pixels) are noise.
const SEG_MIN_AREA: usize = 120;

static SEG_SESSION: std::sync::OnceLock<
    std::sync::Arc<std::sync::Mutex<Option<ort::session::Session>>>,
> = std::sync::OnceLock::new();

/// Pixels darker than this count as bar candidates.
const DARK_THR: u8 = 120;
/// Minimum horizontal run length for one row of a bar.
const MIN_RUN: i64 = 40;
/// Rows within this gap still belong to one strip.
const ROW_GAP: i64 = 1;
/// Horizontal tolerance when merging runs into strips.
const X_TOL: i64 = 8;
/// Bar body filters (height, width, aspect, coverage, density).
const MIN_THICK: i64 = 6;
const MAX_THICK: i64 = 34;
const MIN_WIDTH: i64 = 60;
const MAX_WIDTH: i64 = 420;
const MIN_COVERAGE: f64 = 0.55;
const MIN_DENSITY: f64 = 0.55;
const MIN_ASPECT: f64 = 2.5;
/// Stacking: x-overlap and vertical gap between bars in one stack.
const MIN_IOU_W: f64 = 0.6;
const MIN_GAP: i64 = 8;
const MAX_GAP: i64 = 60;
/// A stack needs at least this many bars to be treated as censoring.
const MIN_STACK: usize = 2;

/// Load (once per process) the Er0mangaSeg ONNX session. CPU execution
/// provider on purpose: ~2s/page with zero VRAM, which keeps the 8 GB-card
/// budget free for sd.cpp and the detector (an ORT CUDA EP loaded before
/// sd.cpp is fine, but CPU removes any VRAM pressure on the 5060 and the
/// cost is negligible against the rest of the pipeline).
fn seg_slot() -> std::sync::Arc<std::sync::Mutex<Option<ort::session::Session>>> {
    SEG_SESSION
        .get_or_init(|| std::sync::Arc::new(std::sync::Mutex::new(None)))
        .clone()
}

/// Release assets for the Er0mangaSeg bar segmentor (ONNX + external data).
/// Upstream model is Apache-2.0 (https://github.com/Er0manga/Er0mangaSeg);
/// exported to fixed 1024x1024 opset-17 for this stage.
const SEG_RELEASE_BASE: &str =
    "https://github.com/Shemhazaii/S.U.I.R.E.N/releases/download/er0seg-v1";
const SEG_ASSETS: [(&str, &str); 2] = [
    (
        "er0manga_convnext_tiny_upernet.onnx",
        "1b0fdbf392b506e246f63cdfeb1e099df692d037ab6e3a0e5cf27d8554e6abb7",
    ),
    (
        "er0manga_convnext_tiny_upernet.onnx.data",
        "8d32d2f72360ba594255d71eead249a2e73c7fa746c9d35e5a0d8d8c0951c115",
    ),
];

/// Fetch the segmentor into `files/models/er0manga/` and verify sha256.
async fn ensure_seg_model(root: &std::path::Path) -> anyhow::Result<std::path::PathBuf> {
    use sha2::{Digest, Sha256};
    let dir = root.join("files/models/er0manga");
    tokio::fs::create_dir_all(&dir).await?;
    for (name, want) in SEG_ASSETS {
        let path = dir.join(name);
        let url = format!("{SEG_RELEASE_BASE}/{name}");
        let mut tmp = path.clone().into_os_string();
        tmp.push(".part");
        let tmp = std::path::PathBuf::from(tmp);
        let mut hasher = Sha256::new();
        let mut downloaded: u64 = 0;
        let resp = reqwest::get(&url).await?.error_for_status()?;
        let mut stream = resp;
        let mut file = tokio::fs::File::create(&tmp).await?;
        while let Some(chunk) = stream
            .chunk()
            .await
            .map_err(|e| anyhow::anyhow!("download {name}: {e}"))?
        {
            tokio::io::AsyncWriteExt::write_all(&mut file, &chunk).await?;
            hasher.update(&chunk);
            downloaded += chunk.len() as u64;
        }
        tokio::io::AsyncWriteExt::shutdown(&mut file).await?;
        let got = format!("{:x}", hasher.finalize());
        anyhow::ensure!(
            got == want,
            "downloaded {name} hash mismatch: {got} (want {want}, {downloaded} bytes)"
        );
        tokio::fs::rename(&tmp, &path).await?;
        log::info!("decensor: fetched {name} ({} bytes)", downloaded);
    }
    Ok(dir.join(SEG_ASSETS[0].0))
}

/// Fit the page into SEG_SIZE x SEG keeping aspect, pad with raw 0s (mmseg
/// pad_val=0 happens BEFORE normalization), convert RGB->BGR, normalize,
/// CHW float32. Returns (tensor, scale, nw, nh).
fn seg_preprocess(img: &RawImage) -> (Vec<f32>, f64, usize, usize) {
    let (w, h) = (img.width as usize, img.height as usize);
    let scale = (SEG_SIZE as f64 / w as f64).min(SEG_SIZE as f64 / h as f64);
    let nw = (w as f64 * scale).round().max(1.0) as usize;
    let nh = (h as f64 * scale).round().max(1.0) as usize;
    let ch = img.channels.max(3) as usize;

    let mut chw = vec![0f32; 3 * SEG_SIZE * SEG_SIZE];
    // Bilinear sample (half-pixel centers) from the page into the padded square.
    for y in 0..nh {
        let sy = ((y as f64 + 0.5) / scale) - 0.5;
        let y0 = sy.floor().max(0.0) as usize;
        let y1 = (y0 + 1).min(h - 1);
        let fy = (sy - y0 as f64).clamp(0.0, 1.0);
        for x in 0..nw {
            let sx = ((x as f64 + 0.5) / scale) - 0.5;
            let x0 = sx.floor().max(0.0) as usize;
            let x1 = (x0 + 1).min(w - 1);
            let fx = (sx - x0 as f64).clamp(0.0, 1.0);
            for c in 0..3 {
                // channel 0 of the tensor = B = src channel 2 (BGR order)
                let sc = 2 - c;
                let p00 = (y0 * w + x0) * ch + sc;
                let p01 = (y0 * w + x1) * ch + sc;
                let p10 = (y1 * w + x0) * ch + sc;
                let p11 = (y1 * w + x1) * ch + sc;
                let v = img.data[p00] as f64 * (1.0 - fx) * (1.0 - fy)
                    + img.data[p01] as f64 * fx * (1.0 - fy)
                    + img.data[p10] as f64 * (1.0 - fx) * fy
                    + img.data[p11] as f64 * fx * fy;
                chw[c * SEG_SIZE * SEG_SIZE + y * SEG_SIZE + x] =
                    (v as f32 - SEG_MEAN[c]) / SEG_STD[c];
            }
        }
    }
    (chw, scale, nw, nh)
}

/// Build the censor-bar repaint mask from the segmentor: run the model,
/// softmax class-1 probability, threshold, drop small connected components,
/// keep the largest `max_regions` components, paint them white and dilate.
/// Returns (mask, components_kept, regions).
pub fn build_seg_mask(
    img: &RawImage,
    model_path: &std::path::Path,
    thr: f32,
    dilate_px: u32,
    max_regions: usize,
    mosaic: bool,
) -> anyhow::Result<(Mask, usize, usize)> {
    use ndarray::Array4;
    use ort::{inputs, value::Tensor};
    let slot = seg_slot();
    let mut guard = slot.lock().expect("seg session mutex");
    if guard.is_none() {
        let s = base_util::onnx::new_session(&[])
            .map_err(|e| anyhow::anyhow!("seg session builder: {e}"))?
            .commit_from_file(model_path)?;
        *guard = Some(s);
    }
    let session = guard.as_mut().expect("seg session loaded");
    let (chw, scale, _nw, _nh) = seg_preprocess(img);
    let arr = Array4::from_shape_vec((1, 3, SEG_SIZE, SEG_SIZE), chw)
        .map_err(|e| anyhow::anyhow!("seg input shape: {e}"))?;
    let tensor = Tensor::from_array(arr).map_err(|e| anyhow::anyhow!("seg tensor: {e}"))?;
    let input_name = session
        .inputs
        .first()
        .map(|i| i.name.clone())
        .unwrap_or_else(|| "image".to_string());
    let out = session
        .run(inputs! { input_name.as_str() => tensor })
        .map_err(|e| anyhow::anyhow!("seg run: {e}"))?;
    let arr = out[0]
        .try_extract_array::<f32>()
        .map_err(|e| anyhow::anyhow!("seg output tensor: {e}"))?;
    let dims = arr.shape().to_vec();
    if dims.len() != 4 || dims[0] != 1 || dims[1] < 2 {
        return Err(anyhow::anyhow!("unexpected seg output shape {dims:?}"));
    }
    let (oh, ow) = (dims[2], dims[3]);
    let flat = arr.iter().copied().collect::<Vec<f32>>();

    // Probability of class 1 ("bars") at each model-grid cell.
    let mut prob = vec![0f32; oh * ow];
    for i in 0..oh * ow {
        let l0 = flat[i];
        let l1 = flat[oh * ow + i];
        // softmax over two classes, only class 1 needed
        let m = l0.max(l1);
        let e0 = (l0 - m).exp();
        let e1 = (l1 - m).exp();
        prob[i] = e1 / (e0 + e1);
    }

    // Page-space probability map. Sample the probability grid bilinearly at the
    // page pixel's position INSIDE the padded square: the grid spans the whole
    // SEG_SIZE canvas, so mapping page px -> canvas px -> grid cell keeps the
    // sample inside the content region (the pad never bleeds into page pixels,
    // which a nearest-cell lookup on the raw grid did).
    let (w, h) = (img.width as usize, img.height as usize);
    let gx_scale = scale * (ow as f64 / SEG_SIZE as f64);
    let gy_scale = scale * (oh as f64 / SEG_SIZE as f64);
    let mut prob_page = vec![0f32; w * h];
    for y in 0..h {
        let gy = (y as f64 + 0.5) * gy_scale - 0.5;
        let y0 = gy.floor().max(0.0) as usize;
        let y1 = (y0 + 1).min(oh - 1);
        let fy = (gy - y0 as f64).clamp(0.0, 1.0) as f32;
        if gy > (oh - 1) as f64 {
            continue;
        }
        for x in 0..w {
            let gx = (x as f64 + 0.5) * gx_scale - 0.5;
            let x0 = gx.floor().max(0.0) as usize;
            let x1 = (x0 + 1).min(ow - 1);
            let fx = (gx - x0 as f64).clamp(0.0, 1.0) as f32;
            let p00 = prob[y0 * ow + x0];
            let p01 = prob[y0 * ow + x1];
            let p10 = prob[y1 * ow + x0];
            let p11 = prob[y1 * ow + x1];
            prob_page[y * w + x] = (p00 * (1.0 - fx) + p01 * fx) * (1.0 - fy)
                + (p10 * (1.0 - fx) + p11 * fx) * fy;
        }
    }

    // Raw probability -> three confidence levels, then Koharu's geometry pass
    // (`seg_bars`): morphological opening, stack grouping, completion. A blob
    // the model is confident about still has to look like a bar (dark, of
    // plausible thickness, stacked with neighbours) before we repaint it.
    let support = seg_bars::support_threshold(thr);
    let levels: Vec<u8> = prob_page
        .iter()
        .map(|&p| {
            if p >= thr {
                seg_bars::CONFIDENT
            } else if p >= support {
                seg_bars::SUPPORTED
            } else {
                0
            }
        })
        .collect();
    // Paper-white censor strokes are never dark, so the segmentor cannot see
    // them at all; that detector is purely geometric and runs on the page.
    let refined = seg_bars::bar_mask(&img.data, w, h, &levels, thr);
    let white = seg_white_bars::white_bar_mask(&img.data, w, h);
    log::info!(
        "decensor: white-stroke mask -> {} px of {}",
        white.iter().filter(|&&v| v != 0).count(),
        w * h
    );
    // Pixelated (mosaic) censoring is opt-in: measured on our 37-page set it
    // reports 0.4-1.7% of some *uncensored* pages as mosaic — the mask lands on
    // periodic textures (perspective floor planks, dithered grey tone) next to
    // panel borders — and on synthetic controls it only catches fine mosaics
    // (block ~8px; 12-16px blocks often missed), so it stays behind
    // `decensor.seg_mosaic`.
    let mosaic_mask = if mosaic {
        crate::execute::seg_mosaic::mosaic_mask(&img.data, w, h, &crate::execute::seg_mosaic::MosaicConfig::default())
    } else {
        Vec::new()
    };
    let mut sel = vec![false; w * h];
    if mosaic {
        log::info!(
            "decensor: mosaic mask -> {} px of {}",
            mosaic_mask.iter().filter(|&&v| v != 0).count(),
            w * h
        );
    }
    for i in 0..(w * h) {
        sel[i] = refined.as_ref().is_some_and(|m| m[i] != 0)
            || white[i] != 0
            || mosaic_mask.get(i).is_some_and(|&v| v != 0);
    }

    // Connected components (4-neighbour BFS), keep the largest ones.
    let mut comp = vec![-1i32; w * h];
    let mut areas: Vec<usize> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    for i in 0..(w * h) {
        if !sel[i] || comp[i] >= 0 {
            continue;
        }
        let id = areas.len() as i32;
        areas.push(0);
        stack.push(i);
        comp[i] = id;
        while let Some(p) = stack.pop() {
            areas[id as usize] += 1;
            let px = p % w;
            let py = p / w;
            if px > 0 && sel[p - 1] && comp[p - 1] < 0 {
                comp[p - 1] = id;
                stack.push(p - 1);
            }
            if px + 1 < w && sel[p + 1] && comp[p + 1] < 0 {
                comp[p + 1] = id;
                stack.push(p + 1);
            }
            if py > 0 && sel[p - w] && comp[p - w] < 0 {
                comp[p - w] = id;
                stack.push(p - w);
            }
            if py + 1 < h && sel[p + w] && comp[p + w] < 0 {
                comp[p + w] = id;
                stack.push(p + w);
            }
        }
    }
    let mut keep_ids: Vec<usize> = (0..areas.len())
        .filter(|&c| areas[c] >= SEG_MIN_AREA)
        .collect();
    keep_ids.sort_by_key(|&c| std::cmp::Reverse(areas[c]));
    let regions = keep_ids.len().min(max_regions.max(1));
    keep_ids.truncate(regions);
    let keep: Vec<bool> = {
        let mut k = vec![false; areas.len()];
        for id in keep_ids {
            k[id] = true;
        }
        k
    };

    let mut mask = vec![0u8; w * h];
    let mut bars = 0usize;
    for i in 0..(w * h) {
        if comp[i] >= 0 && keep[comp[i] as usize] {
            mask[i] = 255;
            bars += 1;
        }
    }
    let _ = bars; // bars for the seg path == painted pixels, report components

    // Dilate (same radius policy as the heuristic path).
    let dil = dilate_px as i64;
    if dil > 0 {
        let dilated = mask.clone();
        for y in 0..h {
            for x in 0..w {
                if dilated[y * w + x] != 0 {
                    continue;
                }
                let mut hit = false;
                'd: for dy in -dil..=dil {
                    let yy = y as i64 + dy;
                    if yy < 0 || yy >= h as i64 {
                        continue;
                    }
                    for dx in -dil..=dil {
                        let xx = x as i64 + dx;
                        if xx < 0 || xx >= w as i64 {
                            continue;
                        }
                        if dilated[(yy * w as i64 + xx) as usize] != 0 {
                            hit = true;
                            break 'd;
                        }
                    }
                }
                if hit {
                    mask[y * w + x] = 255;
                }
            }
        }
    }
    Ok((
        Mask {
            width: w as u16,
            height: h as u16,
            data: mask,
        },
        regions,
        regions,
    ))
}

pub const DEFAULT_DECENSOR_PROMPT: &str =
    "Remove the black censor bars covering the body and draw what they hide, \
     continuing the surrounding manga lineart and screentones seamlessly. \
     Monochrome black and white manga style.";
pub const DEFAULT_DECENSOR_NEGATIVE: &str =
    "censor bars, black bars, mosaic, pixelation, blur, blank white, empty, low quality, color";

#[derive(Clone, Copy, Debug)]
struct Strip {
    x0: i64,
    x1: i64,
    y0: i64,
    y1: i64,
    rows: u32,
}

#[derive(Clone, Copy, Debug)]
struct Bar {
    x0: i64,
    x1: i64,
    y0: i64,
    y1: i64,
}

/// Detect stacked bar regions and paint a repaint mask: dark pixels inside
/// every stacked region's bars, dilated by `dilate_px`.
/// Returns (mask, bars, regions).
pub fn build_bar_mask(img: &RawImage, dilate_px: u32, max_regions: usize) -> (Mask, usize, usize) {
    let w = img.width as i64;
    let h = img.height as i64;
    let n = (w * h) as usize;

    // 1. grayscale dark mask
    let mut dark = vec![false; n];
    let ch = img.channels.max(3) as usize;
    for i in 0..n {
        let p = i * ch;
        if p + 2 >= img.data.len() {
            break;
        }
        let (r, g, b) = (img.data[p] as u32, img.data[p + 1] as u32, img.data[p + 2] as u32);
        let lum = (r + g + b) / 3;
        if lum < DARK_THR as u32 {
            dark[i] = true;
        }
    }

    // 2. per-row horizontal runs of dark pixels
    let mut row_runs: Vec<Vec<(i64, i64)>> = vec![Vec::new(); h as usize];
    for y in 0..h {
        let mut x = 0;
        while x < w {
            if dark[(y * w + x) as usize] {
                let x0 = x;
                while x < w && dark[(y * w + x) as usize] {
                    x += 1;
                }
                if x - x0 >= MIN_RUN {
                    row_runs[y as usize].push((x0, x - 1));
                }
            } else {
                x += 1;
            }
        }
    }

    // 3. merge runs into strips: consecutive rows (gap <= ROW_GAP) with
    //    overlapping runs; the strip bbox is the UNION extent of its runs.
    let mut strips: Vec<Strip> = Vec::new();
    for y in 0..h {
        for &(x0, x1) in &row_runs[y as usize] {
            let mut merged = false;
            for s in strips.iter_mut() {
                if y - s.y1 <= ROW_GAP && s.x0 <= x1 + X_TOL && s.x1 >= x0 - X_TOL {
                    s.y1 = s.y1.max(y);
                    s.x0 = s.x0.min(x0);
                    s.x1 = s.x1.max(x1);
                    s.rows += 1;
                    merged = true;
                    break;
                }
            }
            if !merged {
                strips.push(Strip {
                    x0,
                    x1,
                    y0: y,
                    y1: y,
                    rows: 1,
                });
            }
        }
    }

    // 4. geometry + density filter -> bars
    let mut bars: Vec<Bar> = Vec::new();
    for s in &strips {
        let th = s.y1 - s.y0 + 1;
        let tw = s.x1 - s.x0 + 1;
        if th < MIN_THICK || th > MAX_THICK || tw < MIN_WIDTH || tw > MAX_WIDTH {
            continue;
        }
        let coverage = s.rows as f64 / th as f64;
        let mut dark_px = 0usize;
        let bbox = (th * tw) as usize;
        for yy in s.y0..=s.y1 {
            for xx in s.x0..=s.x1 {
                if dark[(yy * w + xx) as usize] {
                    dark_px += 1;
                }
            }
        }
        let density = dark_px as f64 / bbox as f64;
        if coverage >= MIN_COVERAGE
            && density >= MIN_DENSITY
            && tw as f64 / th as f64 >= MIN_ASPECT
        {
            bars.push(Bar {
                x0: s.x0,
                x1: s.x1,
                y0: s.y0,
                y1: s.y1,
            });
        }
    }

    // 5. stack voting: union bars sharing an x-range with a vertical gap
    let nb = bars.len();
    let mut parent: Vec<usize> = (0..nb).collect();
    fn find(parent: &mut Vec<usize>, mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for i in 0..nb {
        for j in i + 1..nb {
            let (a, b) = (bars[i], bars[j]);
            let ov = a.x1.min(b.x1) - a.x0.max(b.x0);
            let narrow = (a.x1 - a.x0).min(b.x1 - b.x0).max(1);
            let iou_w = ov as f64 / narrow as f64;
            let gap = (a.y0 - b.y1).max(b.y0 - a.y1);
            if iou_w >= MIN_IOU_W && (MIN_GAP..=MAX_GAP).contains(&gap) {
                let (ra, rb) = (find(&mut parent, i), find(&mut parent, j));
                if ra != rb {
                    parent[ra] = rb;
                }
            }
        }
    }
    let mut groups: std::collections::HashMap<usize, Vec<usize>> = std::collections::HashMap::new();
    for i in 0..nb {
        groups.entry(find(&mut parent, i)).or_default().push(i);
    }
    let mut regions: Vec<(i64, i64, i64, i64, usize)> = Vec::new(); // x0,y0,x1,y1,n
    for g in groups.values() {
        if g.len() < MIN_STACK {
            continue;
        }
        let x0 = g.iter().map(|&i| bars[i].x0).min().unwrap();
        let y0 = g.iter().map(|&i| bars[i].y0).min().unwrap();
        let x1 = g.iter().map(|&i| bars[i].x1).max().unwrap();
        let y1 = g.iter().map(|&i| bars[i].y1).max().unwrap();
        regions.push((x0, y0, x1, y1, g.len()));
    }
    // cost ceiling: largest stacks first
    regions.sort_by_key(|r| -(r.2 - r.0) * (r.3 - r.1));
    regions.truncate(max_regions.max(1));

    // 6. mask = the bars' own dark pixels (not the empty gaps in a stack),
    //    dilated so antialiased bar edges are covered
    let mut mask = vec![0u8; n];
    let in_region = |b: &Bar| -> bool {
        regions.iter().any(|&(rx0, ry0, rx1, ry1, _)| {
            b.x0 >= rx0 && b.x1 <= rx1 && b.y0 >= ry0 && b.y1 <= ry1
        })
    };
    for b in bars.iter().filter(|b| in_region(b)) {
        for yy in b.y0..=b.y1 {
            for xx in b.x0..=b.x1 {
                if dark[(yy * w + xx) as usize] {
                    mask[(yy * w + xx) as usize] = 255;
                }
            }
        }
    }
    let dil = dilate_px.min(32) as usize;
    for _ in 0..dil {
        let src = mask.clone();
        for y in 0..h {
            for x in 0..w {
                if src[(y * w + x) as usize] > 127 {
                    continue;
                }
                let near = (-1i64..=1).any(|dy| {
                    (x + dy >= 0
                        && x + dy < w
                        && y + dy >= 0
                        && y + dy < h
                        && src[((y + dy) * w + (x + dy)) as usize] > 127)
                });
                if near {
                    mask[(y * w + x) as usize] = 255;
                }
            }
        }
    }

    (
        Mask {
            width: img.width,
            height: img.height,
            data: mask,
        },
        nb,
        regions.len(),
    )
}

/// Built-in paper-white censor instruction, used when the detector finds
/// white strokes and the request left `white_prompt` empty. Mirrors the
/// dark-bar prompt but names the marks the dark-bar prompt cannot describe.
pub const DEFAULT_DECENSOR_WHITE_PROMPT: &str =
    "Remove the white censor strokes painted over the body and draw what they hide, continuing the surrounding manga lineart, screentone and shading seamlessly. Monochrome black and white manga style.";

/// Luma at/above which a bar group counts as PAPER-WHITE censoring rather than
/// ink. The white-stroke detector marks near-paper values, so the cut sits near
/// paper (255) rather than mid-grey: a grey or dark bar keeps the dark-bar
/// wording even when its median is above 128.
const PAPER_LUMA: u32 = 170;

/// BT.601 luma of one page pixel (same colour model the bar detectors use).
fn page_luma(img: &RawImage, i: usize) -> u32 {
    let r = img.data[i * 3] as u32;
    let g = img.data[i * 3 + 1] as u32;
    let b = img.data[i * 3 + 2] as u32;
    (r * 299 + g * 587 + b * 114) / 1000
}

/// Split a repaint mask into INK-BLACK groups and PAPER-WHITE groups by how
/// bright each group is, where a group is a set of mask components separated
/// by less than `group_px` — the same gap tolerance the edit windows use, so
/// one group is one crop. The class decision reads the mask CORE (shrunk by
/// `erode_px`, the dilation the detector added for safety) so the page pixels
/// ringing a thin dark bar cannot make that bar look white; a group with no
/// core left falls back to all of its mask pixels.
/// Urakatsu's decensor stage picks its prompt per group; running one edit pass
/// per class keeps that behaviour on pages that have both bars and strokes.
/// Returns (dark_mask, light_mask, dark_groups, light_groups).
fn split_mask_by_luma(
    img: &RawImage,
    mask: &Mask,
    group_px: u32,
    erode_px: u32,
) -> (Mask, Mask, usize, usize) {
    let w = mask.width as usize;
    let h = mask.height as usize;
    let n = w * h;
    let on = |i: usize| mask.data[i] > 127;
    // Grow the mask by group_px/2 px, then label the grown set.
    let r = (group_px / 2).min(32);
    let mut grown = vec![false; n];
    let mut frontier: Vec<usize> = Vec::new();
    for i in 0..n {
        if on(i) {
            grown[i] = true;
            frontier.push(i);
        }
    }
    for _ in 0..r {
        let mut next: Vec<usize> = Vec::new();
        for &p in &frontier {
            let px = (p % w) as isize;
            let py = (p / w) as isize;
            for (dx, dy) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                let nx = px + dx;
                let ny = py + dy;
                if nx < 0 || ny < 0 || nx as usize >= w || ny as usize >= h {
                    continue;
                }
                let ni = ny as usize * w + nx as usize;
                if !grown[ni] {
                    grown[ni] = true;
                    next.push(ni);
                }
            }
        }
        frontier = next;
        if frontier.is_empty() {
            break;
        }
    }
    let mut lab = vec![-1i32; n];
    let mut groups = 0usize;
    let mut stack: Vec<usize> = Vec::new();
    for si in 0..n {
        if !grown[si] || lab[si] >= 0 {
            continue;
        }
        let id = groups as i32;
        groups += 1;
        lab[si] = id;
        stack.push(si);
        while let Some(p) = stack.pop() {
            let px = (p % w) as isize;
            let py = (p / w) as isize;
            for (dx, dy) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                let nx = px + dx;
                let ny = py + dy;
                if nx < 0 || ny < 0 || nx as usize >= w || ny as usize >= h {
                    continue;
                }
                let ni = ny as usize * w + nx as usize;
                if lab[ni] < 0 && grown[ni] {
                    lab[ni] = id;
                    stack.push(ni);
                }
            }
        }
    }
    // Distance (4-connected) to the nearest non-mask pixel: pixels farther in
    // than the detector's dilation are the censoring itself, not its safety
    // ring. Computed by BFS outward from every page pixel.
    let mut dist = vec![u32::MAX; n];
    let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    for i in 0..n {
        if !on(i) {
            dist[i] = 0;
            queue.push_back(i);
        }
    }
    while let Some(p) = queue.pop_front() {
        let px = (p % w) as isize;
        let py = (p / w) as isize;
        for (dx, dy) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
            let nx = px + dx;
            let ny = py + dy;
            if nx < 0 || ny < 0 || nx as usize >= w || ny as usize >= h {
                continue;
            }
            let ni = ny as usize * w + nx as usize;
            if dist[ni] == u32::MAX {
                dist[ni] = dist[p] + 1;
                queue.push_back(ni);
            }
        }
    }
    // Class each group from its CORE luma (whole mask when no core survived).
    let mut vals: Vec<Vec<u32>> = vec![Vec::new(); groups];
    let mut ring: Vec<Vec<u32>> = vec![Vec::new(); groups];
    for i in 0..n {
        if !on(i) || lab[i] < 0 {
            continue;
        }
        let g = lab[i] as usize;
        if dist[i] > erode_px {
            vals[g].push(page_luma(img, i));
        } else {
            ring[g].push(page_luma(img, i));
        }
    }
    let mut white_group: Vec<bool> = Vec::with_capacity(groups);
    for g in 0..groups {
        let v = if vals[g].is_empty() {
            &mut ring[g]
        } else {
            &mut vals[g]
        };
        if v.is_empty() {
            white_group.push(false);
            continue;
        }
        v.sort_unstable();
        white_group.push(v[v.len() / 2] >= PAPER_LUMA);
    }
    let mut dark = vec![0u8; n];
    let mut light = vec![0u8; n];
    let mut dark_groups = 0usize;
    let mut light_groups = 0usize;
    for g in 0..groups {
        if white_group[g] {
            light_groups += 1;
        } else {
            dark_groups += 1;
        }
    }
    for i in 0..n {
        if !on(i) || lab[i] < 0 {
            continue;
        }
        if white_group[lab[i] as usize] {
            light[i] = 255;
        } else {
            dark[i] = 255;
        }
    }
    let size = (mask.width, mask.height);
    (
        Mask {
            width: size.0,
            height: size.1,
            data: dark,
        },
        Mask {
            width: size.0,
            height: size.1,
            data: light,
        },
        dark_groups,
        light_groups,
    )
}

impl Models {
    /// Detect censor bars and redraw them with the diffusion edit model.
    /// Returns (page, bars, regions); regions == 0 leaves the page untouched.
    pub async fn run_decensor(
        &self,
        img: &RawImage,
        config: &DecensorSettings,
        ip: &ImageProcessor,
    ) -> anyhow::Result<(RawImage, usize, usize)> {
        let probe = img.clone();
        let dilate = config.dilate_px;
        let max_regions = config.max_regions;
        let seg = config.seg_model;
        let seg_thr = config.seg_threshold as f32;
        let seg_mosaic = config.seg_mosaic;
        let seg_model_path = if seg {
            let root = std::env::var("ENGINE_ROOT")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|_| std::path::PathBuf::from("."));
            let local = [
                "models/er0manga/er0manga_convnext_tiny_upernet.onnx",
                "files/models/er0manga/er0manga_convnext_tiny_upernet.onnx",
            ]
            .iter()
            .map(|p| root.join(p))
            .find(|p| p.is_file());
            match local {
                Some(p) => Some(p),
                None => match ensure_seg_model(&root).await {
                    Ok(p) => Some(p),
                    Err(e) => {
                        log::warn!("decensor: segmentor download failed ({e}), using heuristic");
                        None
                    }
                },
            }
        } else {
            None
        };
        let (mask, bars, regions) = tokio::task::spawn_blocking(move || {
            if seg {
                match seg_model_path {
                    Some(path) => match build_seg_mask(
                        &probe,
                        &path,
                        seg_thr,
                        dilate,
                        max_regions,
                        seg_mosaic,
                    )
                    {
                        Ok(r) => {
                            log::info!("decensor: segmentor mask -> {} region(s)", r.2);
                            r
                        }
                        Err(e) => {
                            log::warn!("decensor: segmentor failed ({e}), using heuristic");
                            build_bar_mask(&probe, dilate, max_regions)
                        }
                    },
                    None => {
                        log::warn!(
                            "decensor: no segmentor model under models/er0manga, using heuristic"
                        );
                        build_bar_mask(&probe, dilate, max_regions)
                    }
                }
            } else {
                build_bar_mask(&probe, dilate, max_regions)
            }
        })
        .await?;
        if regions == 0 {
            return Ok((img.clone(), bars, 0));
        }
        log::info!("decensor: {bars} bar(s) in {regions} stacked region(s); redrawing");
        // Bar STACKS go to the model as one crop each: a lone bar gives the
        // editor nothing to continue the body from, and every bar costs its
        // own generation (why decensor was slow on bar-heavy pages).
        let group_px = config.bar_group_px.max(1);
        let base = interface_inpainter::InpainterOptions {
            inpainting_size: 1024,
            color: [255, 255, 255],
            prompt: Some(
                config
                    .prompt
                    .clone()
                    .filter(|p| !p.trim().is_empty())
                    .unwrap_or_else(|| DEFAULT_DECENSOR_PROMPT.to_owned()),
            ),
            negative: Some(
                config
                    .negative
                    .clone()
                    .filter(|p| !p.trim().is_empty())
                    .unwrap_or_else(|| DEFAULT_DECENSOR_NEGATIVE.to_owned()),
            ),
            variant: if config.use_uncensored {
                Some("uncensored".to_owned())
            } else {
                None
            },
            context: Some(config.window_context),
            group_px: Some(group_px),
        };
        // Black bars and white strokes need different instructions and the
        // model takes one per call: classify each bar group by how
        // paper-bright its core is, then run one pass per class on the page.
        let (dark_mask, light_mask, dark_groups, light_groups) =
            split_mask_by_luma(img, &mask, group_px, config.dilate_px);
        let dark_any = dark_mask.data.iter().any(|&v| v > 127);
        let light_any = light_mask.data.iter().any(|&v| v > 127);
        let white_prompt = config
            .white_prompt
            .clone()
            .filter(|p| !p.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_DECENSOR_WHITE_PROMPT.to_owned());
        let inpainter = self.get_inpainter(config.backend);
        let out = if dark_any && light_any {
            log::info!(
                "decensor: {dark_groups} ink + {light_groups} paper-white group(s), two edit passes"
            );
            let mid = inpainter.inpaint(img, dark_mask, base.clone(), ip).await?;
            let mut white_opts = base.clone();
            white_opts.prompt = Some(white_prompt);
            inpainter.inpaint(&mid, light_mask, white_opts, ip).await?
        } else if light_any {
            log::info!("decensor: {light_groups} paper-white group(s)");
            let mut opts = base.clone();
            opts.prompt = Some(white_prompt);
            inpainter.inpaint(img, light_mask, opts, ip).await?
        } else {
            inpainter.inpaint(img, dark_mask, base, ip).await?
        };
        // The rest of the pipeline needs the VRAM (ORT CUDA EP fails when
        // sd.cpp keeps residency); reloading the context costs ~2s.
        inpainter.release_weights().await;
        Ok((out, bars, regions))
    }
}

// ---------------------------------------------------------------------------
// Offline quality check of the segmentor detection path. Needs the GT asset
// set (37 pages + page-level bar boxes) that lives outside the repo:
//   ~/Projects/suiren/tools/er0seg/gt/{gt_pages.json,pages/}
// Run it with (ORT_DYLIB_PATH must point at the same onnxruntime the engine
// uses):
//   ORT_DYLIB_PATH=engine-rust/ort-dylib/libonnxruntime.so.1.32.0 \
//   cargo test -p simple-runtime --release gt_seg_quality -- --ignored --nocapture
// Metric notes (see the long discussion in the manga-translation skill): the
// GT boxes are coarse vision annotations, so a cluster counts as found when a
// detection component has >=40% of its own area inside a box — NOT when it
// covers the box. Absolute recall is soft; comparisons between configs are the
// point. `fp_area_per_page` is painted pixels that fall outside every box,
// normalised by page area (each such pixel costs a repaint and risks invented
// anatomy).
// ---------------------------------------------------------------------------

#[cfg(test)]
mod gt_quality {
    use interface_image::RawImage;

    /// 4-neighbour components of a 0/255 mask: (x0, y0, x1, y1, area).
    fn components(mask: &[u8], w: usize, h: usize) -> Vec<(usize, usize, usize, usize, usize)> {
        let mut seen = vec![false; w * h];
        let mut out = Vec::new();
        let mut stack = Vec::new();
        for i in 0..(w * h) {
            if mask[i] == 0 || seen[i] {
                continue;
            }
            seen[i] = true;
            stack.push(i);
            let (mut x0, mut y0, mut x1, mut y1, mut area) = (usize::MAX, usize::MAX, 0, 0, 0);
            while let Some(p) = stack.pop() {
                let (x, y) = (p % w, p / w);
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
                area += 1;
                for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y)] {
                    if nx < w && seen[nx + ny * w] == false && mask[nx + ny * w] != 0 {
                        seen[nx + ny * w] = true;
                        stack.push(nx + ny * w);
                    }
                }
                if y > 0 && seen[p - w] == false && mask[p - w] != 0 {
                    seen[p - w] = true;
                    stack.push(p - w);
                }
                if y + 1 < h && seen[p + w] == false && mask[p + w] != 0 {
                    seen[p + w] = true;
                    stack.push(p + w);
                }
            }
            if area >= super::SEG_MIN_AREA {
                out.push((x0, y0, x1, y1, area));
            }
        }
        out
    }

    #[test]
    #[ignore = "needs the local GT asset set + onnxruntime dylib"]
    fn gt_seg_quality() {
        let home = std::env::var("HOME").expect("HOME");
        let gt_dir = std::path::PathBuf::from(&home).join("Projects/suiren/tools/er0seg/gt");
        let model = std::path::PathBuf::from(&home).join(
            "Projects/translate-stack/engine-rust/files/models/er0manga/\
             er0manga_convnext_tiny_upernet.onnx",
        );
        if !model.exists() || !gt_dir.exists() {
            eprintln!("missing model or GT set; skipping");
            return;
        }
        let raw = std::fs::read_to_string(gt_dir.join("gt_pages.json")).expect("gt json");
        let gt: std::collections::BTreeMap<String, std::collections::BTreeMap<String, Vec<[f64; 4]>>> =
            serde_json::from_str(&raw).expect("parse gt json");
        let thr: f32 = std::env::var("SEG_GT_THR")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.5);

        let mut pages = 0usize;
        let mut cand = 0usize;
        let mut boxes = 0usize;
        let mut found = 0usize;
        let mut fp_px = 0f64;
        let mut page_px = 0f64;
        // Mosaic detector pass: SEG_GT_MOSAIC=1 scores the mosaic mask instead
        // of the bar path. SEG_GT_DIR points at another folder (used for the
        // synthetic pixelation controls in gt/mosaic/).
        if std::env::var("SEG_GT_MOSAIC").is_ok() {
            let dir = std::env::var("SEG_GT_DIR")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|_| gt_dir.join("pages"));
            let mut files: Vec<_> = std::fs::read_dir(&dir)
                .expect("read dir")
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "png"))
                .collect();
            files.sort();
            let cfg = crate::execute::seg_mosaic::MosaicConfig::default();
            for path in &files {
                let img8 = image::open(path)
                    .unwrap_or_else(|e| panic!("open {}: {e}", path.display()))
                    .to_rgb8();
                let (w, h) = (img8.width() as usize, img8.height() as usize);
                let mm = crate::execute::seg_mosaic::mosaic_mask(&img8.into_raw(), w, h, &cfg);
                let hits = mm.iter().filter(|&&v| v != 0).count();
                println!(
                    "mosaic {} -> {} px ({:.5} of page)",
                    path.file_name().unwrap().to_string_lossy(),
                    hits,
                    hits as f64 / (w * h) as f64
                );
                if std::env::var("SEG_GT_MOSAIC_DUMP").is_ok() {
                    image::save_buffer(
                        gt_dir.join(format!("mosaic_mask_{}.png", path.file_stem().unwrap().to_string_lossy())),
                        &mm,
                        w as u32,
                        h as u32,
                        image::ColorType::L8,
                    )
                    .expect("save mosaic mask");
                }
            }
            return;
        }
        for (stem, entry) in &gt {
            let png = gt_dir.join("pages").join(format!("{stem}.png"));
            let path = if png.exists() {
                png
            } else {
                gt_dir.join("pages").join(format!("{stem}.webp"))
            };
            let img8 = image::open(&path)
                .unwrap_or_else(|e| panic!("open {}: {e}", path.display()))
                .to_rgb8();
            let (w, h) = (img8.width() as usize, img8.height() as usize);
            let img = RawImage {
                data: img8.into_raw(),
                width: w as u16,
                height: h as u16,
                channels: 3,
            };
            // dilate 0 here: measure what the detector itself claims.
            // SEG_GT_HEUR=1 -> heuristic only; SEG_GT_HEUR=2 -> seg OR heuristic
            // (what "keep the heuristic as an add-on detector" would buy).
            let mode = std::env::var("SEG_GT_HEUR").unwrap_or_default();
            let mask = if mode == "1" {
                super::build_bar_mask(&img, 0, 12).0
            } else {
                let (m, _b, _r) = super::build_seg_mask(
                    &img,
                    &model,
                    thr,
                    0,
                    12,
                    std::env::var("SEG_GT_MOSAIC_UNION").is_ok(),
                )
                    .expect("seg mask");
                if mode == "2" {
                    let hmask = super::build_bar_mask(&img, 0, 12).0;
                    let mut merged = m.data;
                    for i in 0..merged.len() {
                        if hmask.data[i] != 0 {
                            merged[i] = 255;
                        }
                    }
                    interface_image::Mask {
                        width: m.width,
                        height: m.height,
                        data: merged,
                    }
                } else {
                    m
                }
            };
            let boxes_pct: &[[f64; 4]] = &entry["bars"];
            // SEG_GT_DUMP=1 writes the mask next to the pages for eyeballing.
            if std::env::var("SEG_GT_DUMP").is_ok() {
                image::save_buffer(
                    &gt_dir.join(format!("mask_{stem}.png")),
                    &mask.data,
                    w as u32,
                    h as u32,
                    image::ColorType::L8,
                )
                .expect("dump mask");
            }
            let boxes_px: Vec<(f64, f64, f64, f64)> = boxes_pct
                .iter()
                .map(|b| {
                    (
                        b[0] / 100.0 * w as f64,
                        b[1] / 100.0 * h as f64,
                        b[2] / 100.0 * w as f64,
                        b[3] / 100.0 * h as f64,
                    )
                })
                .collect();
            pages += 1;
            let mut hit = vec![false; boxes_px.len()];
            for (cx0, cy0, cx1, cy1, area) in components(&mask.data, w, h) {
                cand += 1;
                let mut best = 0f64;
                let mut best_b = usize::MAX;
                for (bi, (bx0, by0, bx1, by1)) in boxes_px.iter().enumerate() {
                    let ox = (cx1 as f64).min(*bx1) - (cx0 as f64).max(*bx0);
                    let oy = (cy1 as f64).min(*by1) - (cy0 as f64).max(*by0);
                    if ox > 0.0 && oy > 0.0 && ox * oy > best {
                        best = ox * oy;
                        best_b = bi;
                    }
                }
                if best_b != usize::MAX && best >= 0.4 * area as f64 {
                    hit[best_b] = true;
                }
            }
            for (bi, _) in boxes_px.iter().enumerate() {
                boxes += 1;
                if hit[bi] {
                    found += 1;
                }
            }
            for y in 0..h {
                for x in 0..w {
                    if mask.data[y * w + x] == 0 {
                        continue;
                    }
                    let (fx, fy) = (x as f64, y as f64);
                    let inside = boxes_px
                        .iter()
                        .any(|(bx0, by0, bx1, by1)| fx >= *bx0 && fx <= *bx1 && fy >= *by0 && fy <= *by1);
                    if !inside {
                        fp_px += 1.0;
                    }
                }
            }
            page_px += (w * h) as f64;
        }
        println!(
            "thr={thr} pages={pages} clusters={boxes} found={found} recall={:.2} \
             cand/page={:.1} fp_area/page={:.4}",
            found as f64 / boxes.max(1) as f64,
            cand as f64 / pages.max(1) as f64,
            fp_px / page_px.max(1.0),
        );
    }
}

#[cfg(test)]
mod split_tests {
    use super::*;

    fn page() -> RawImage {
        let w = 100usize;
        let h = 100usize;
        let mut data = vec![210u8; w * h * 3];
        // one ink-black bar, a second ink-black bar, and one paper-white
        // stroke on grey screentone
        for (y0, y1, v) in [
            (20usize, 26usize, 8u8),
            (34usize, 40usize, 8u8),
            (60usize, 66usize, 252u8),
        ] {
            for y in y0..y1 {
                for x in 20..60usize {
                    let i = (y * w + x) * 3;
                    data[i] = v;
                    data[i + 1] = v;
                    data[i + 2] = v;
                }
            }
        }
        RawImage {
            data,
            width: w as u16,
            height: h as u16,
            channels: 3,
        }
    }

    fn mask_with(rects: &[(usize, usize, usize, usize)]) -> Mask {
        let w = 100usize;
        let h = 100usize;
        let mut data = vec![0u8; w * h];
        for &(x0, y0, x1, y1) in rects {
            for y in y0..y1 {
                for x in x0..x1 {
                    data[y * w + x] = 255;
                }
            }
        }
        Mask {
            width: w as u16,
            height: h as u16,
            data,
        }
    }

    #[test]
    fn ink_bars_and_paper_strokes_take_different_passes() {
        let img = page();
        let m = mask_with(&[(20, 20, 60, 26), (20, 60, 60, 66)]);
        let (dark, light, dark_groups, light_groups) = split_mask_by_luma(&img, &m, 0, 0);
        assert_eq!((dark_groups, light_groups), (1, 1));
        assert!(dark.data[22 * 100 + 40] > 127, "black bar stays dark");
        assert!(light.data[22 * 100 + 40] == 0);
        assert!(light.data[62 * 100 + 40] > 127, "white stroke goes light");
        assert!(dark.data[62 * 100 + 40] == 0);
    }

    #[test]
    fn grouped_stack_gets_one_class_not_two() {
        let img = page();
        let m = mask_with(&[(20, 20, 60, 26), (20, 34, 60, 40)]);
        let (dark, light, dark_groups, light_groups) = split_mask_by_luma(&img, &m, 32, 0);
        assert_eq!(
            (dark_groups, light_groups),
            (1, 0),
            "an 8px gap joins one ink group at group_px=32"
        );
        assert!(dark.data[36 * 100 + 40] > 127);
        assert!(light.data.iter().all(|&v| v == 0));
    }

    #[test]
    fn a_dilated_ring_around_a_thin_dark_bar_does_not_make_it_white() {
        // thin ink bar (3px) whose mask was dilated to 16px tall: the ring is
        // page-grey, the core is ink, so the group must keep dark wording
        let mut img = page();
        for y in 30..33usize {
            for x in 20..60usize {
                let i = (y * 100 + x) * 3;
                img.data[i] = 10;
                img.data[i + 1] = 10;
                img.data[i + 2] = 10;
            }
        }
        let m = mask_with(&[(14, 24, 66, 40)]);
        let (_dark, light, dark_groups, light_groups) = split_mask_by_luma(&img, &m, 32, 6);
        assert_eq!(
            (dark_groups, light_groups),
            (1, 0),
            "core luma decides, not the safety ring"
        );
        assert!(light.data.iter().all(|&v| v == 0));
    }
}
