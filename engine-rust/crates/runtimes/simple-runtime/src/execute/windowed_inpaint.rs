// Windowed inpainting, borrowed from Koharu's cleanup design
// (https://github.com/koharu-rs/koharu, Apache-2.0): the inpainting model works in
// windows at the page's own scale — each window holds masked lettering whole with
// context around it, overlapping windows merge, and a window never needs the whole
// page. Running at page scale avoids the glyph-shaped patches a whole-page shrink
// leaves behind, and small windows are much cheaper than one page-sized pass.

use crate::execute::tiered_fill::Places;
use interface_image::Mask;

/// Context kept around each masked component.
const CONTEXT_PX: i64 = 256;

/// Hard ceiling on one window's side, independent of `inpainting_size`.
/// LaMa's ONNX FFT layers (ffc) have no CUDA kernels in ORT and fall back to
/// CPU with heavy H2D/D2H shuttling: cost is super-linear in window side, so
/// a 2048-side window costs minutes, not seconds. Keeping windows <= 1024
/// bounds every model call to the pre-2048 cost budget while still running at
/// page scale (no shrink) — which is what the 2048 bump was actually for.
const MAX_WINDOW_SIDE: i64 = 1024;

pub struct Window {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl Window {
    pub fn area(&self) -> u64 {
        (self.x1 - self.x0) as u64 * (self.y1 - self.y0) as u64
    }
}

/// Group the mask's components into merged, page-clamped inpaint windows.
/// `inpainting_size` bounds the intended window side: when a component's own box
/// plus context exceeds it, context is trimmed toward that cap (a component
/// larger than the cap still gets one window and the model's own resize).
/// `places` keeps each window inside the panel its component sits in — like
/// Koharu, the windowed model never sees across a panel border — while always
/// keeping every mask pixel covered.
pub fn plan_windows(mask: &Mask, inpainting_size: u16, places: Option<&Places>) -> Vec<Window> {
    let w = mask.width as i64;
    let h = mask.height as i64;
    let n = (w * h) as usize;

    // Connected components -> boxes (labels kept for the panel vote).
    let mut labels = vec![-1i32; n];
    let mut boxes: Vec<(i64, i64, i64, i64)> = Vec::new();
    let mut stack: Vec<u32> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) as usize;
            if mask.data[p] <= 127 || labels[p] >= 0 {
                continue;
            }
            let id = boxes.len() as i32 + 1;
            let (mut x0, mut y0, mut x1, mut y1) = (x, y, x, y);
            stack.push(p as u32);
            labels[p] = id;
            while let Some(cur) = stack.pop() {
                let cur = cur as i64;
                let (cx, cy) = (cur % w, cur / w);
                x0 = x0.min(cx);
                y0 = y0.min(cy);
                x1 = x1.max(cx);
                y1 = y1.max(cy);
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
                        if mask.data[np] > 127 && labels[np] < 0 {
                            labels[np] = id;
                            stack.push(np as u32);
                        }
                    }
                }
            }
            boxes.push((x0, y0, x1, y1));
        }
    }

    struct Win {
        x0: i64,
        y0: i64,
        x1: i64,
        y1: i64,
        // Panel containing this window's components (-1 = unknown/global).
        panel: i16,
        // Mask bbox covered here: panel clamping trims context, never mask.
        mx0: i64,
        my0: i64,
        mx1: i64,
        my1: i64,
    }

    // Majority panel vote per component, from the component's own pixels.
    let mut wins: Vec<Win> = Vec::with_capacity(boxes.len());
    for (id, (x0, y0, x1, y1)) in (1i32..).zip(boxes.into_iter()) {
        let mut panel = -1i16;
        if let Some(pl) = places {
            let mut votes: Vec<(i16, u32)> = Vec::new();
            for y in y0..=y1 {
                let row = (y * w) as usize;
                for x in x0..=x1 {
                    let p = row + x as usize;
                    if labels[p] != id {
                        continue;
                    }
                    let cand = pl.panel[p];
                    if cand >= 0 {
                        match votes.iter_mut().find(|(k, _)| *k == cand) {
                            Some(e) => e.1 += 1,
                            None => votes.push((cand, 1)),
                        }
                    }
                }
            }
            panel = votes.into_iter().max_by_key(|e| e.1).map(|(k, _)| k).unwrap_or(-1);
        }
        wins.push(Win {
            x0,
            y0,
            x1,
            y1,
            panel,
            mx0: x0,
            my0: y0,
            mx1: x1,
            my1: y1,
        });
    }

    // Panel extents, for clamping window context.
    let mut pbounds: Vec<(i16, (i64, i64, i64, i64))> = Vec::new();
    if let Some(pl) = places {
        for y in 0..h {
            let row = (y * w) as usize;
            for x in 0..w {
                let q = pl.panel[row + x as usize];
                if q >= 0 {
                    match pbounds.iter_mut().find(|(k, _)| *k == q) {
                        Some((_, b)) => {
                            b.0 = b.0.min(x);
                            b.1 = b.1.min(y);
                            b.2 = b.2.max(x);
                            b.3 = b.3.max(y);
                        }
                        None => pbounds.push((q, (x, y, x, y))),
                    }
                }
            }
        }
    }

    let env_cap: i64 = std::env::var("SUIREN_WIN_MAX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(MAX_WINDOW_SIDE);
    let cap = (inpainting_size as i64).min(MAX_WINDOW_SIDE).min(env_cap);
    // Grow each box by the context, trimming the context so the box stays within
    // the model's size when the component itself is not already that big.
    for win in wins.iter_mut() {
        let bw = win.x1 - win.x0 + 1;
        let bh = win.y1 - win.y0 + 1;
        // The pad applies to BOTH sides, so it must be half the remaining
        // budget or the grown window reaches 2*cap-bw — which silently
        // doubled every window past the model's trained size (558x571 for a
        // 46px glyph: LaMa Large then pastes pure flat white, 255 const).
        let pad_w = if bw >= cap { 0 } else { CONTEXT_PX.min((cap - bw) / 2) };
        let pad_h = if bh >= cap { 0 } else { CONTEXT_PX.min((cap - bh) / 2) };
        win.x0 = (win.x0 - pad_w).max(0);
        win.y0 = (win.y0 - pad_h).max(0);
        win.x1 = (win.x1 + pad_w).min(w - 1);
        win.y1 = (win.y1 + pad_h).min(h - 1);
    }

    // Merge overlapping (or touching) windows of the same panel, but never
    // into a blob larger than the model's own working size: on dense pages
    // (wall-to-wall SFX) unrestricted merging chains every component into one
    // page-sized window, which the cost gate below then rejects — dropping
    // back to the shrunken whole-page pass, exactly the blurry path windows
    // exist to avoid. Components in different panels never merge: like
    // Koharu, a windowed inpaint never sees across a panel border.
    let merge_cap = cap;
    loop {
        let mut merged = false;
        'outer: for i in 0..wins.len() {
            for j in i + 1..wins.len() {
                if wins[i].panel != wins[j].panel {
                    continue;
                }
                let (ax0, ay0, ax1, ay1) = (wins[i].x0, wins[i].y0, wins[i].x1, wins[i].y1);
                let (bx0, by0, bx1, by1) = (wins[j].x0, wins[j].y0, wins[j].x1, wins[j].y1);
                if ax0 <= bx1 + 1 && bx0 <= ax1 + 1 && ay0 <= by1 + 1 && by0 <= ay1 + 1 {
                    let (nx0, ny0) = (ax0.min(bx0), ay0.min(by0));
                    let (nx1, ny1) = (ax1.max(bx1), ay1.max(by1));
                    if (nx1 - nx0 + 1) <= merge_cap && (ny1 - ny0 + 1) <= merge_cap {
                        wins[i].x0 = nx0;
                        wins[i].y0 = ny0;
                        wins[i].x1 = nx1;
                        wins[i].y1 = ny1;
                        wins[i].mx0 = wins[i].mx0.min(wins[j].mx0);
                        wins[i].my0 = wins[i].my0.min(wins[j].my0);
                        wins[i].mx1 = wins[i].mx1.max(wins[j].mx1);
                        wins[i].my1 = wins[i].my1.max(wins[j].my1);
                        wins.swap_remove(j);
                        merged = true;
                        break 'outer;
                    }
                }
            }
        }
        if !merged {
            break;
        }
    }

    // Trim context to the panel; the mask bbox always survives.
    for win in wins.iter_mut() {
        if win.panel >= 0 {
            if let Some((_, b)) = pbounds.iter().find(|(k, _)| *k == win.panel) {
                win.x0 = win.x0.max(b.0.min(win.mx0));
                win.y0 = win.y0.max(b.1.min(win.my0));
                win.x1 = win.x1.min(b.2.max(win.mx1));
                win.y1 = win.y1.min(b.3.max(win.my1));
            }
        }
    }

    wins.sort_by_key(|win| (win.my0, win.mx0));
    wins.into_iter()
        .map(|win| Window {
            x0: win.x0 as u32,
            y0: win.y0 as u32,
            x1: (win.x1 + 1) as u32, // exclusive
            y1: (win.y1 + 1) as u32,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank(w: u16, h: u16) -> Mask {
        Mask {
            width: w,
            height: h,
            data: vec![0u8; (w as usize) * (h as usize)],
        }
    }

    fn blob(m: &mut Mask, x0: u32, y0: u32, x1: u32, y1: u32) {
        for y in y0..y1 {
            for x in x0..x1 {
                m.data[(y as usize * m.width as usize) + x as usize] = 255;
            }
        }
    }

    #[test]
    fn nearby_components_share_one_window_far_ones_split() {
        let mut m = blank(2000, 2000);
        blob(&mut m, 100, 100, 140, 130); // bubble A
        blob(&mut m, 160, 110, 200, 140); // bubble B, within context of A
        blob(&mut m, 1500, 1500, 1560, 1560); // far SFX
        let wins = plan_windows(&m, 1024, None);
        assert_eq!(wins.len(), 2);
        // every component's pixels are covered by some window
        for (x, y) in [(120u32, 115u32), (180, 125), (1530, 1530)] {
            assert!(
                wins.iter()
                    .any(|w| w.x0 <= x && x < w.x1 && w.y0 <= y && y < w.y1),
                "({x},{y}) uncovered"
            );
        }
    }

    #[test]
    fn windows_clamp_to_page_and_cap() {
        let mut m = blank(800, 600);
        blob(&mut m, 0, 0, 50, 40); // corner: window must clamp at page edges
        let wins = plan_windows(&m, 1024, None);
        assert_eq!(wins.len(), 1);
        let w = &wins[0];
        assert_eq!(w.x0, 0);
        assert_eq!(w.y0, 0);
        assert!(w.x1 <= 800 && w.y1 <= 600);
    }

    #[test]
    fn big_component_gets_single_uncapped_window() {
        let mut m = blank(3000, 2000);
        blob(&mut m, 500, 500, 2100, 700); // wider than inpainting_size
        let wins = plan_windows(&m, 1024, None);
        assert_eq!(wins.len(), 1);
        let w = &wins[0];
        assert!(w.x0 <= 500 && w.x1 >= 2100);
        // component is wider than the cap: context trimmed to zero, window == component box
        assert_eq!(w.x1 - w.x0, 1600);
    }

    #[test]
    fn dense_page_with_big_inpainting_size_keeps_windows_capped() {
        // The 2048 inpainting_size regression: dense lettering rows chained
        // every component into ONE page-sized window, re-enabling the slow
        // whole-page LaMa pass. Window sides must stay <= 1024 regardless.
        let mut m = blank(2048, 1120);
        for row in 0..6 {
            for col in 0..8 {
                blob(&mut m, col * 240 + 20, row * 180 + 20, col * 240 + 80, row * 180 + 60);
            }
        }
        let wins = plan_windows(&m, 2048, None);
        assert!(wins.len() > 1, "dense page must split");
        for w in &wins {
            assert!(
                w.x1 - w.x0 <= 1024 && w.y1 - w.y0 <= 1024,
                "window {}x{} exceeds the 1024 cap",
                w.x1 - w.x0,
                w.y1 - w.y0
            );
        }
        // no masked pixel lost in the process
        for (x, y) in [(50u32, 50), (1950, 1050), (980, 560)] {
            assert!(
                wins.iter().any(|w| w.x0 <= x && x < w.x1 && w.y0 <= y && y < w.y1),
                "({x},{y}) uncovered"
            );
        }
    }

    #[test]
    fn empty_mask_no_windows() {
        let m = blank(500, 500);
        assert!(plan_windows(&m, 1024, None).is_empty());
    }

    #[test]
    fn windows_never_cross_a_panel_border() {
        // Two letterings on opposite sides of a panel gutter: without places
        // one merged window would span both panels; with places each panel
        // gets its own crop and the context stops at the gutter.
        let mut m = blank(2000, 1024);
        blob(&mut m, 400, 400, 460, 460); // panel 0
        blob(&mut m, 560, 400, 620, 460); // panel 1
        let mut p0 = blank(2000, 1024);
        blob(&mut p0, 0, 0, 510, 1024);
        let mut p1 = blank(2000, 1024);
        blob(&mut p1, 511, 0, 2000, 1024);
        let places = Places::new(&[], &[p0, p1], 2000 * 1024);
        let merged = plan_windows(&m, 1024, None);
        assert_eq!(merged.len(), 1, "unguided plan merges across the gutter");
        let wins = plan_windows(&m, 1024, Some(&places));
        assert_eq!(wins.len(), 2, "each panel gets its own window");
        for win in &wins {
            assert!(
                !(win.x0 < 500 && win.x1 > 520),
                "window {}..{} spans the panel gutter",
                win.x0,
                win.x1
            );
        }
        // mask coverage survives the clamp
        for (x, y) in [(430u32, 430u32), (590, 430)] {
            assert!(
                wins.iter()
                    .any(|w| w.x0 <= x && x < w.x1 && w.y0 <= y && y < w.y1),
                "({x},{y}) uncovered"
            );
        }
    }
}
