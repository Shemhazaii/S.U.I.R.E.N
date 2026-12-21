// Tiered cleanup, borrowed from Koharu's cleanup design
// (https://github.com/koharu-rs/koharu, Apache-2.0): most manga lettering sits on
// plain paper or a smooth gradient, which can be rebuilt exactly without an
// inpainting model. For each connected component of the inpaint mask we sample a
// ring of unmasked pixels just outside it; the first tier that can rebuild the
// ring fills the component directly, and only what remains goes to the model.

use interface_image::{Mask, RawImage};
use opencv::core::{MatExprTraitConst, MatTrait, MatTraitConst};

/// How far past the mask the sampled ring reaches.
const RING_DILATION: i64 = 5;
/// Flat tier: every ring sample within this many levels of the ring median.
const FLAT_MAX_DEV: i64 = 16;
/// Flat tier (lenient arm): mean ring deviation at most this...
/// (Koharu's cleanup gate: mean 10, hard cap 64 — tighter gates push
/// Western books' spotty flat fills to the model for no gain.)
const FLAT_MEAN_DEV: f64 = 10.0;
/// ...with no ring sample further than this from the median.
const FLAT_HARD_MAX: i64 = 64;
/// Gradient tier: mean ring deviation from a plane fitted to the ring...
const PLANE_MEAN_DEV: f64 = 10.0;
/// ...with no ring sample further than this from the plane.
const PLANE_HARD_MAX: i64 = 64;
/// Components larger than this are left to the model outright. Koharu
/// budgets one model window at a megapixel, so model-free fill goes the
/// same width; bigger masks are page-wide art, not lettering.
const MAX_COMPONENT_PX: usize = 1_000_000;
/// Cap ring samples so huge boxes stay cheap.
const MAX_RING_SAMPLES: usize = 20_000;

pub struct TieredPlan {
    /// Original image with the flat/gradient components already filled.
    pub base: RawImage,
    /// Components that still need the inpainting model (full-page sized mask).
    pub hard: Mask,
    /// Components resolved without the model.
    pub easy: usize,
    /// Components left for the model.
    pub hard_count: usize,
}

/// Page pixels resolved to layout objects (Koharu's places): each pixel maps
/// to the id of the balloon/panel instance containing it (-1 = none). Ring
/// sampling then stays inside the component's own container — the balloon
/// stroke and the neighbouring art stop poisoning the gate, exactly like
/// Koharu's `places()` walk over Panel/Balloon/Block.
pub struct Places {
    pub bubble: Vec<i16>,
    pub panel: Vec<i16>,
}

/// Which object's interior bounds a component's ring.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Container {
    Global,
    Bubble(i16),
    Panel(i16),
}

fn rasterize(instances: &[Mask], n: usize) -> Vec<i16> {
    let mut ids = vec![-1i16; n];
    for (i, m) in instances.iter().enumerate() {
        if m.data.len() != n {
            continue;
        }
        for (p, v) in m.data.iter().enumerate() {
            if *v > 127 {
                ids[p] = i as i16;
            }
        }
    }
    ids
}

impl Places {
    pub fn new(bubbles: &[Mask], panels: &[Mask], n: usize) -> Places {
        Places {
            bubble: rasterize(bubbles, n),
            panel: rasterize(panels, n),
        }
    }

    pub fn empty(n: usize) -> Places {
        Places {
            bubble: vec![-1i16; n],
            panel: vec![-1i16; n],
        }
    }

    /// The component votes its container from the objects its own pixels
    /// sit in; balloons win over panels, like Koharu's place walk.
    fn container(
        &self,
        labels: &[i32],
        id: i32,
        (x0, y0, x1, y1): (i64, i64, i64, i64),
        w: i64,
    ) -> Container {
        let mut bvotes: Vec<(i16, u32)> = Vec::new();
        let mut pvotes: Vec<(i16, u32)> = Vec::new();
        for y in y0..=y1 {
            let row = (y * w) as usize;
            for x in x0..=x1 {
                let p = row + x as usize;
                if labels[p] != id {
                    continue;
                }
                let b = self.bubble[p];
                if b >= 0 {
                    match bvotes.iter_mut().find(|(k, _)| *k == b) {
                        Some(e) => e.1 += 1,
                        None => bvotes.push((b, 1)),
                    }
                    continue;
                }
                let q = self.panel[p];
                if q >= 0 {
                    match pvotes.iter_mut().find(|(k, _)| *k == q) {
                        Some(e) => e.1 += 1,
                        None => pvotes.push((q, 1)),
                    }
                }
            }
        }
        if let Some((b, _)) = bvotes.into_iter().max_by_key(|e| e.1) {
            return Container::Bubble(b);
        }
        if let Some((q, _)) = pvotes.into_iter().max_by_key(|e| e.1) {
            return Container::Panel(q);
        }
        Container::Global
    }

    fn holds(&self, c: Container, p: usize) -> bool {
        match c {
            Container::Global => true,
            Container::Bubble(b) => self.bubble[p] == b,
            Container::Panel(q) => self.panel[p] == q,
        }
    }
}

/// Split `mask` into components and resolve the easy ones without a model.
/// `places` (balloon/panel instances from the layout detector) clips each
/// component's ring to its own container, Koharu-style.
pub fn plan_cleanup(img: &RawImage, mask: &Mask, places: Option<&Places>) -> TieredPlan {
    let w = img.width as i64;
    let h = img.height as i64;
    let n = (w * h) as usize;
    let binary = mask.data.iter().map(|&v| v > 127).collect::<Vec<bool>>();

    // Label 8-connected components (letters of one block are usually separate
    // components already; that is fine, each is judged on its own ring).
    let mut labels = vec![-1i32; n];
    let mut comps: Vec<(i64, i64, i64, i64, usize)> = Vec::new(); // x0 y0 x1 y1 size
    let mut stack: Vec<u32> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) as usize;
            if !binary[p] || labels[p] != -1 {
                continue;
            }
            let id = comps.len() as i32;
            let (mut x0, mut y0, mut x1, mut y1, mut size) = (x, y, x, y, 0usize);
            stack.push(p as u32);
            labels[p] = id;
            while let Some(cur) = stack.pop() {
                let cur = cur as i64;
                let (cx, cy) = (cur % w, cur / w);
                x0 = x0.min(cx);
                y0 = y0.min(cy);
                x1 = x1.max(cx);
                y1 = y1.max(cy);
                size += 1;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let (nx, ny) = (cx + dx, cy + dy);
                        if nx < 0 || ny < 0 || nx >= w || ny >= h {
                            continue;
                        }
                        let np = (ny * w + nx) as usize;
                        if binary[np] && labels[np] == -1 {
                            labels[np] = id;
                            stack.push(np as u32);
                        }
                    }
                }
            }
            comps.push((x0, y0, x1, y1, size));
        }
    }

    let mut base = img.clone();
    let mut hard = vec![0u8; n];
    let mut easy = 0usize;
    let mut hard_count = 0usize;

    for (id, (x0, y0, x1, y1, size)) in comps.iter().enumerate() {
        let decided = if *size > MAX_COMPONENT_PX {
            false
        } else {
            fill_component(img, &mut base, &mask.data, binary.as_slice(), &labels, id as i32, (*x0, *y0, *x1, *y1), places)
        };
        if decided {
            easy += 1;
        } else {
            hard_count += 1;
            for y in *y0..=*y1 {
                for x in *x0..=*x1 {
                    let p = (y * w + x) as usize;
                    if labels[p] == id as i32 {
                        hard[p] = 255;
                    }
                }
            }
        }
    }

    TieredPlan {
        base,
        hard: Mask {
            width: mask.width,
            height: mask.height,
            data: hard,
        },
        easy,
        hard_count,
    }
}

/// Fill one component into `base` if the ring around it is flat or a plane.
/// Returns true when the component was resolved without the model.
fn fill_component(
    img: &RawImage,
    base: &mut RawImage,
    mask_data: &[u8],
    _binary: &[bool],
    labels: &[i32],
    id: i32,
    (x0, y0, x1, y1): (i64, i64, i64, i64),
    places: Option<&Places>,
) -> bool {
    let w = img.width as i64;
    let h = img.height as i64;

    // Ring: unmasked pixels within RING_DILATION of the component bbox,
    // clipped to the component's own balloon/panel when places are known.
    let container = places
        .map(|pl| pl.container(labels, id, (x0, y0, x1, y1), w))
        .unwrap_or(Container::Global);
    let rx0 = (x0 - RING_DILATION).max(0);
    let ry0 = (y0 - RING_DILATION).max(0);
    let rx1 = (x1 + RING_DILATION).min(w - 1);
    let ry1 = (y1 + RING_DILATION).min(h - 1);
    let rw = rx1 - rx0 + 1;
    let rh = ry1 - ry0 + 1;
    let ring_len = (rw * rh) as usize;
    if ring_len == 0 {
        return false;
    }
    let stride = ((ring_len as f64 / MAX_RING_SAMPLES as f64).sqrt() as usize).max(1);

    let mut ring: Vec<(i64, i64)> = Vec::new();
    let mut idx = 0usize;
    for y in ry0..=ry1 {
        for x in rx0..=rx1 {
            idx += 1;
            if idx % stride != 0 {
                continue;
            }
            let p = (y * w + x) as usize;
            if mask_data[p] <= 127 && places.map(|pl| pl.holds(container, p)).unwrap_or(true) {
                ring.push((x, y));
            }
        }
    }
    if ring.len() < 16 {
        return false;
    }

    // Tier 1: one colour. Median per channel over the ring.
    let mut medians = [0u8; 3];
    {
        let mut flat = true;
        for c in 0..3 {
            let mut vals: Vec<i64> = ring.iter().map(|&(x, y)| img.data[(y * w + x) as usize * 3 + c] as i64).collect();
            vals.sort_unstable();
            let med = vals[vals.len() / 2];
            medians[c] = med as u8;
            let mut sum_dev = 0f64;
            let mut max_dev = 0i64;
            for v in &vals {
                let d = (*v - med).abs();
                sum_dev += d as f64;
                max_dev = max_dev.max(d);
            }
            if max_dev > FLAT_MAX_DEV
                && !(sum_dev / vals.len() as f64 <= FLAT_MEAN_DEV && max_dev <= FLAT_HARD_MAX)
            {
                flat = false;
            }
        }
        if flat {
            paint_component(base, labels, id, (x0, y0, x1, y1), |_, _, c| medians[c] as f64);
            return true;
        }
    }

    // Tier 2: smooth gradient. Least-squares plane per channel fitted to the
    // ring decides; the fill itself is Telea fast marching (Koharu's smooth
    // tier), so curved gradients carry their own shape instead of banding.
    let mut coeffs = [[0f64; 4]; 3];
    let mut plane_ok = true;
    for c in 0..3 {
        // Normal equations for [sum x^2, sum xy, sum x, sum y; ...] a x + b y + d = v
        let mut ata = [[0f64; 3]; 3];
        let mut atv = [0f64; 3];
        for &(x, y) in ring.iter() {
            let v = img.data[(y * w + x) as usize * 3 + c] as f64;
            let u = [x as f64, y as f64, 1.0];
            for i in 0..3 {
                atv[i] += u[i] * v;
                for j in 0..3 {
                    ata[i][j] += u[i] * u[j];
                }
            }
        }
        let Some(sol) = solve3(ata, atv) else {
            plane_ok = false;
            break;
        };
        let (mut sum_abs, mut max_abs) = (0f64, 0i64);
        for &(x, y) in ring.iter() {
            let v = img.data[(y * w + x) as usize * 3 + c] as f64;
            let pred = sol[0] * x as f64 + sol[1] * y as f64 + sol[2];
            let d = v - pred;
            sum_abs += d.abs();
            max_abs = max_abs.max(d.abs() as i64);
        }
        if sum_abs / ring.len() as f64 > PLANE_MEAN_DEV || max_abs > PLANE_HARD_MAX {
            plane_ok = false;
            break;
        }
        coeffs[c] = [sol[0], sol[1], sol[2], 0.0];
    }
    if plane_ok {
        if telea_fill(base, labels, id, (x0, y0, x1, y1)) {
            return true;
        }
        // OpenCV refused (odd geometry or a binding failure): a plane fill
        // still honors the gate the ring just passed.
        paint_component(base, labels, id, (x0, y0, x1, y1), |x, y, c| {
            coeffs[c][0] * x as f64 + coeffs[c][1] * y as f64 + coeffs[c][2]
        });
        return true;
    }

    false
}

/// Fill one component with Telea fast marching over a crop of its bbox, as
/// Koharu's smooth tier does; plane values only decide the gate. Returns
/// false only when the OpenCV binding refuses, so the caller can fall back.
fn telea_fill(
    base: &mut RawImage,
    labels: &[i32],
    id: i32,
    (x0, y0, x1, y1): (i64, i64, i64, i64),
) -> bool {
    let w = base.width as i64;
    let cw = (x1 - x0 + 1) as usize;
    let chh = (y1 - y0 + 1) as usize;
    let mut crop = vec![0u8; cw * chh * 3];
    let mut mvec = vec![0u8; cw * chh];
    for y in 0..chh {
        let src = ((y0 + y as i64) * w + x0) as usize;
        crop[y * cw * 3..(y + 1) * cw * 3].copy_from_slice(&base.data[src * 3..src * 3 + cw * 3]);
        for x in 0..cw {
            if labels[src + x] == id {
                mvec[y * cw + x] = 255;
            }
        }
    }
    let mut src = match opencv::core::Mat::zeros(chh as i32, cw as i32, opencv::core::CV_8UC3)
        .and_then(|e| e.to_mat())
    {
        Ok(m) => m,
        Err(_) => return false,
    };
    let mut msk = match opencv::core::Mat::zeros(chh as i32, cw as i32, opencv::core::CV_8UC1)
        .and_then(|e| e.to_mat())
    {
        Ok(m) => m,
        Err(_) => return false,
    };
    // Freshly allocated single-block Mats are contiguous.
    unsafe {
        std::ptr::copy_nonoverlapping(crop.as_ptr(), src.data_mut(), crop.len());
        std::ptr::copy_nonoverlapping(mvec.as_ptr(), msk.data_mut(), mvec.len());
    }
    let mut dst = opencv::core::Mat::default();
    if opencv::photo::inpaint(&src, &msk, &mut dst, 5.0, opencv::photo::INPAINT_TELEA).is_err() {
        return false;
    }
    if dst.rows() != chh as i32 || dst.cols() != cw as i32 || dst.channels() != 3 {
        return false;
    }
    let out = base_util::opencv_utils::as_slice::<u8>(&mut dst);
    for y in 0..chh {
        for x in 0..cw {
            let p = ((y0 + y as i64) * w + x0 + x as i64) as usize;
            if labels[p] != id {
                continue;
            }
            let d = (y * cw + x) * 3;
            for c in 0..3 {
                base.data[p * 3 + c] = out[d + c];
            }
        }
    }
    true
}

fn paint_component(
    base: &mut RawImage,
    labels: &[i32],
    id: i32,
    (x0, y0, x1, y1): (i64, i64, i64, i64),
    value: impl Fn(i64, i64, usize) -> f64,
) {
    let w = base.width as i64;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let p = (y * w + x) as usize;
            if labels[p] == id {
                let o = p * 3;
                for c in 0..3 {
                    base.data[o + c] = value(x, y, c).clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}

/// Solve a 3x3 linear system (Gaussian elimination with partial pivoting).
fn solve3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut piv = col;
        for r in col + 1..3 {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() < 1e-9 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for r in col + 1..3 {
            let f = a[r][col] / a[col][col];
            for c in col..3 {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0f64; 3];
    for r in (0..3).rev() {
        let mut s = b[r];
        for c in r + 1..3 {
            s -= a[r][c] * x[c];
        }
        x[r] = s / a[r][r];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_img() -> RawImage {
        // White page with a grey noise "lettering" block in a white balloon.
        let (w, h) = (128u16, 128u16);
        let mut data = vec![250u8; (w as usize) * (h as usize) * 3];
        for y in 40..60 {
            for x in 40..90 {
                let o = (y * w as usize + x) * 3;
                data[o] = 30;
                data[o + 1] = 30;
                data[o + 2] = 30;
            }
        }
        RawImage {
            data,
            width: w,
            height: h,
            channels: 3,
        }
    }

    fn mask_rect(w: u16, h: u16, x0: u32, y0: u32, x1: u32, y1: u32) -> Mask {
        let mut data = vec![0u8; (w as usize) * (h as usize)];
        for y in y0..y1 {
            for x in x0..x1 {
                data[(y as usize * w as usize) + x as usize] = 255;
            }
        }
        Mask {
            width: w,
            height: h,
            data,
        }
    }

    #[test]
    fn flat_region_is_filled_without_model() {
        let img = flat_img();
        let mask = mask_rect(128, 128, 40, 40, 90, 60);
        let plan = plan_cleanup(&img, &mask, None);
        assert_eq!(plan.hard_count, 0, "flat ring should not need the model");
        assert_eq!(plan.easy, 1);
        assert!(!plan.hard.data.iter().any(|&v| v > 0));
        // The filled pixels are back to the paper colour.
        let o = (50 * 128 + 60) * 3;
        assert!(plan.base.data[o] > 240);
    }

    #[test]
    fn textured_region_goes_to_model() {
        let (w, h) = (128u16, 128u16);
        let mut data = vec![0u8; (w as usize) * (h as usize) * 3];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let v = if (x / 8 + y / 8) % 2 == 0 { 255 } else { 0 };
                let o = (y * w as usize + x) * 3;
                data[o] = v;
                data[o + 1] = v;
                data[o + 2] = v;
            }
        }
        let img = RawImage {
            data,
            width: w,
            height: h,
            channels: 3,
        };
        let mask = mask_rect(128, 128, 40, 40, 90, 60);
        let plan = plan_cleanup(&img, &mask, None);
        assert_eq!(plan.hard_count, 1, "checkerboard ring needs the model");
        assert_eq!(plan.easy, 0);
        assert!(plan.hard.data.iter().any(|&v| v > 0));
    }

    #[test]
    fn gradient_region_is_filled_without_model() {
        let (w, h) = (128u16, 128u16);
        let mut data = vec![0u8; (w as usize) * (h as usize) * 3];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let v = (x + y).min(250) as u8;
                let o = (y * w as usize + x) * 3;
                data[o] = v;
                data[o + 1] = v;
                data[o + 2] = v;
            }
        }
        let img = RawImage {
            data,
            width: w,
            height: h,
            channels: 3,
        };
        let mask = mask_rect(128, 128, 40, 40, 90, 60);
        let plan = plan_cleanup(&img, &mask, None);
        assert_eq!(plan.hard_count, 0, "smooth gradient ring should not need the model");
        // Interior should be close to the gradient value at that pixel.
        let (px, py) = (60usize, 50usize);
        let o = (py * 128 + px) * 3;
        let want = (px + py).min(250) as i32;
        assert!((plan.base.data[o] as i32 - want).abs() <= 12);
    }

    #[test]
    fn spotty_flat_ring_fills_without_model() {
        // Koharu's lenient flat arm: a few ring outliers up to 64 levels off
        // the median, mean under 10, must fill without the model. Tighter
        // gates sent Western balloons' speckled paper to LaMa for no gain.
        let (w, h) = (128u16, 128u16);
        let mut data = vec![240u8; (w as usize) * (h as usize) * 3];
        for (x, y) in [
            (36usize, 36usize),
            (37, 36),
            (36, 37),
            (93, 63),
            (92, 63),
            (93, 62),
            (64, 36),
            (65, 36),
        ] {
            let o = (y * w as usize + x) * 3;
            for c in 0..3 {
                data[o + c] = 180;
            }
        }
        let img = RawImage {
            data,
            width: w,
            height: h,
            channels: 3,
        };
        let mask = mask_rect(128, 128, 40, 40, 90, 60);
        let plan = plan_cleanup(&img, &mask, None);
        assert_eq!(plan.hard_count, 0, "speckled flat ring must not need the model");
        let o = (50 * 128 + 60) * 3;
        assert!(plan.base.data[o] > 200);
    }

    #[test]
    fn balloon_ring_clips_to_bubble_and_fills() {
        // Western layout: lettering close to the balloon edge, dark busy art
        // outside it. A global ring crosses the edge, mixes balloon white with
        // art, and hands the region to the model — with places the ring is
        // clipped to the balloon interior and the region fills flat.
        let (w, h) = (128u16, 128u16);
        let mut data = vec![40u8; (w as usize) * (h as usize) * 3];
        for y in 30..70 {
            // balloon interior
            for x in 30..70 {
                let o = (y * w as usize + x) * 3;
                for c in 0..3 {
                    data[o + c] = 240;
                }
            }
        }
        for y in 45..76 {
            for x in 50..66 {
                let o = (y * w as usize + x) * 3;
                for c in 0..3 {
                    data[o + c] = 15;
                }
            }
        }
        let img = RawImage {
            data,
            width: w,
            height: h,
            channels: 3,
        };
        let mask = mask_rect(128, 128, 50, 45, 66, 76);
        let plan = plan_cleanup(&img, &mask, None);
        assert_eq!(plan.hard_count, 1, "unguided ring samples the art: model tier");
        let bubble = mask_rect(128, 128, 30, 30, 70, 70);
        let places = Places::new(&[bubble], &[], (w as usize) * (h as usize));
        let plan = plan_cleanup(&img, &mask, Some(&places));
        assert_eq!(plan.hard_count, 0, "ring clipped to the balloon: flat fill");
        let o = (60 * 128 + 58) * 3;
        assert!(plan.base.data[o] > 200);
    }
}

/// TextBox line boxes guarantee every glyph the OCR read gets covered, but
/// they also swallow the blank paper around the glyphs: the model then has
/// to repaint whole balloon interiors (its soft seams read as smudge), and
/// the tiered cleanup's ring samples land on balloon strokes, so no
/// component ever qualifies for the model-free flat fill. This trims the
/// mask to actual ink: pixels whose color deviates from the component's
/// background median. Inside the raw OCR boxes (`core`) high-contrast
/// pixels always survive; in the grown margin only pixels adjacent to core
/// ink do, so line art grazed by the margin stays untouched.
pub fn contrast_refine(
    img: &RawImage,
    mask: &mut Mask,
    core: &[bool],
    auth: &[bool],
) -> (usize, usize) {
    const CONTRAST: i64 = 60;
    const MARGIN_LINK: usize = 4;
    const INK_GROW: usize = 2;

    let w = img.width as i64;
    let h = img.height as i64;
    let n = (w * h) as usize;
    let binary: Vec<bool> = mask.data.iter().map(|&v| v > 127).collect();

    let mut labels = vec![-1i32; n];
    let mut comps: Vec<(i64, i64, i64, i64, usize)> = Vec::new();
    let mut stack: Vec<u32> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) as usize;
            if !binary[p] || labels[p] != -1 {
                continue;
            }
            let id = comps.len() as i32;
            let (mut x0, mut y0, mut x1, mut y1, mut size) = (x, y, x, y, 0usize);
            stack.push(p as u32);
            labels[p] = id;
            while let Some(cur) = stack.pop() {
                let cur = cur as i64;
                let (cx, cy) = (cur % w, cur / w);
                x0 = x0.min(cx);
                y0 = y0.min(cy);
                x1 = x1.max(cx);
                y1 = y1.max(cy);
                size += 1;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let (nx, ny) = (cx + dx, cy + dy);
                        if nx < 0 || ny < 0 || nx >= w || ny >= h {
                            continue;
                        }
                        let np = (ny * w + nx) as usize;
                        if binary[np] && labels[np] == -1 {
                            labels[np] = id;
                            stack.push(np as u32);
                        }
                    }
                }
            }
            comps.push((x0, y0, x1, y1, size));
        }
    }

    let mut touched = 0usize;
    let mut removed = 0usize;

    for (id, (x0, y0, x1, y1, size)) in comps.iter().enumerate() {
        let id = id as i32;
        if *size < 8 {
            continue;
        }
        touched += 1;

        // Per-channel background median over the component's pixels: the
        // paper color behind it (text pixels are the minority in a box).
        let mut meds = [0i64; 3];
        for c in 0..3 {
            let mut vals: Vec<i64> = Vec::with_capacity(*size);
            for y in *y0..=*y1 {
                let row = (y * w) as usize;
                for x in *x0..=*x1 {
                    let p = row + x as usize;
                    if labels[p] == id {
                        vals.push(img.data[p * 3 + c] as i64);
                    }
                }
            }
            vals.sort_unstable();
            meds[c] = vals[vals.len() / 2];
        }

        let bw = (x1 - x0 + 1) as usize;
        let bh = (y1 - y0 + 1) as usize;
        let mut ink = vec![false; bw * bh];
        let mut core_ink = vec![false; bw * bh];
        let mut core_ink_count = 0usize;
        for y in *y0..=*y1 {
            for x in *x0..=*x1 {
                let p = (y * w + x) as usize;
                if labels[p] != id {
                    continue;
                }
                let hi = (0..3).any(|c| (img.data[p * 3 + c] as i64 - meds[c]).abs() > CONTRAST);
                if hi {
                    let q = ((y - y0) as usize) * bw + (x - x0) as usize;
                    ink[q] = true;
                    if core[p] {
                        core_ink[q] = true;
                        core_ink_count += 1;
                    }
                }
            }
        }

        if core_ink_count == 0 {
            // Mid-tone lettering where the contrast estimate is useless:
            // keep the raw OCR box and authoritative detector pixels, drop
            // bare margin.
            for y in *y0..=*y1 {
                for x in *x0..=*x1 {
                    let p = (y * w + x) as usize;
                    if labels[p] == id && !core[p] && !auth[p] {
                        mask.data[p] = 0;
                        removed += 1;
                    }
                }
            }
            continue;
        }

        // Margin ink survives only within MARGIN_LINK of core ink, then the
        // whole kept set grows by INK_GROW to cover antialiased stroke edges.
        let allowed = dilate_grid(&core_ink, bw, bh, MARGIN_LINK);
        let mut kept = vec![false; bw * bh];
        for y in *y0..=*y1 {
            for x in *x0..=*x1 {
                let p = (y * w + x) as usize;
                if labels[p] != id {
                    continue;
                }
                let q = ((y - y0) as usize) * bw + (x - x0) as usize;
                kept[q] = auth[p] || (ink[q] && (core_ink[q] || allowed[q]));
            }
        }
        let grown = dilate_grid(&kept, bw, bh, INK_GROW);
        for y in *y0..=*y1 {
            for x in *x0..=*x1 {
                let p = (y * w + x) as usize;
                if labels[p] != id {
                    continue;
                }
                let q = ((y - y0) as usize) * bw + (x - x0) as usize;
                if !grown[q] && !auth[p] {
                    mask.data[p] = 0;
                    removed += 1;
                }
            }
        }
    }

    (touched, removed)
}

/// 8-connected dilation of a small bbox-local boolean grid.
fn dilate_grid(g: &[bool], bw: usize, bh: usize, steps: usize) -> Vec<bool> {
    let mut cur = g.to_vec();
    for _ in 0..steps {
        let mut nxt = vec![false; bw * bh];
        for y in 0..bh {
            for x in 0..bw {
                if !cur[y * bw + x] {
                    continue;
                }
                for dy in 0..3i64 {
                    for dx in 0..3i64 {
                        let ny = y as i64 + dy - 1;
                        let nx = x as i64 + dx - 1;
                        if ny >= 0 && nx >= 0 && (ny as usize) < bh && (nx as usize) < bw {
                            nxt[ny as usize * bw + nx as usize] = true;
                        }
                    }
                }
            }
        }
        cur = nxt;
    }
    cur
}

/// Page-scale 8-connected dilation (single step).
pub fn dilate_page(g: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut out = g.to_vec();
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            if g[i] {
                continue;
            }
            for dy in 0..3usize {
                for dx in 0..3usize {
                    if g[(y + dy - 1) * w + x + dx - 1] {
                        out[i] = true;
                        break;
                    }
                }
                if out[i] {
                    break;
                }
            }
        }
    }
    out
}

/// Clear mask pixels that sit on ART ink in the margin around text. An
/// ink component (lum < 150) counts as art when it never touches the
/// protected glyph zone (`near_core`) AND either it lies mostly OUTSIDE
/// the mask — the grow/halo margin only clipped a fragment of a longer
/// structure (bubble outline ring, panel frame, speed line, tone
/// cluster) — or it is a sub-30px speck (screentone fleck) entirely
/// swallowed by the margin. Glyph fragments fully inside the mask are
/// kept; a glyph genuinely crossing a stroke joins a component that
/// touches the glyph zone, so the whole thing survives. LaMa repaints
/// these thin strokes soft and broken — that is the smudge band around
/// every SFX on busy art. Returns cleared pixel count.
pub fn art_margin_clearance(
    img: &RawImage,
    mask: &mut Mask,
    near_core: &[bool],
    authoritative: &[bool],
) -> usize {
    let (w, h) = (mask.width as usize, mask.height as usize);
    let mut ink = vec![false; w * h];
    for i in 0..w * h {
        let lum = (img.data[i * 3] as u32 + img.data[i * 3 + 1] as u32 + img.data[i * 3 + 2] as u32) / 3;
        ink[i] = lum < 150;
    }
    let mut seen = vec![false; w * h];
    let mut stack: Vec<usize> = Vec::new();
    let mut cleared = 0usize;
    for start in 0..w * h {
        if !ink[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let mut members: Vec<usize> = Vec::new();
        let mut masked = 0usize;
        let mut touches = 0usize;
        let mut auth_hit = false;
        while let Some(p) = stack.pop() {
            members.push(p);
            if mask.data[p] > 127 {
                masked += 1;
            }
            let (px, py) = (p % w, p / w);
            if near_core[p] {
                touches += 1;
            }
            if authoritative[p] {
                auth_hit = true;
            }
            for (dx, dy) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                let (nx, ny) = (px as isize + dx, py as isize + dy);
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let np = ny as usize * w + nx as usize;
                if ink[np] && !seen[np] {
                    seen[np] = true;
                    stack.push(np);
                }
            }
        }
        // Anything containing an authoritative text pixel (detector-verified
        // or OCR-refilled glyph) is lettering — small glyphs would otherwise
        // fail the graze test purely because of their size.
        if auth_hit {
            continue;
        }
        // A component that only grazes the glyph zone is still art —
        // balloon-edge doodles (heart, sparkle, chevron) picked up as
        // SFX-adjacent noise keep at most ~100 raw px, while real
        // lettering overlaps its segmentation by hundreds-to-thousands.
        // For a doodle even full coverage must go: the mask reached it
        // via grow bleed, not because anything is written on it.
        if touches > 150 {
            let frac_masked = masked as f64 / members.len() as f64;
            if frac_masked > 0.6 && members.len() > 30 {
                continue; // real lettering fully inside the mask
            }
        }
        for p in members {
            if mask.data[p] > 127 {
                mask.data[p] = 0;
                cleared += 1;
            }
        }
    }
    cleared
}

/// `dilate_page` applied n times.
pub fn dilate_n_page(g: &[bool], w: usize, h: usize, n: usize) -> Vec<bool> {
    let mut out = g.to_vec();
    for _ in 0..n {
        out = dilate_page(&out, w, h);
    }
    out
}
