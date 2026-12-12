// Windowed inpainting, borrowed from Koharu's cleanup design
// (https://github.com/koharu-rs/koharu, Apache-2.0): the inpainting model works in
// windows at the page's own scale — each window holds masked lettering whole with
// context around it, overlapping windows merge, and a window never needs the whole
// page. Running at page scale avoids the glyph-shaped patches a whole-page shrink
// leaves behind, and small windows are much cheaper than one page-sized pass.

use interface_image::Mask;

/// Context kept around each masked component.
const CONTEXT_PX: i64 = 256;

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
pub fn plan_windows(mask: &Mask, inpainting_size: u16) -> Vec<Window> {
    let w = mask.width as i64;
    let h = mask.height as i64;
    let n = (w * h) as usize;

    // Connected components -> boxes.
    let mut seen = vec![false; n];
    let mut boxes: Vec<(i64, i64, i64, i64)> = Vec::new();
    let mut stack: Vec<u32> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) as usize;
            if mask.data[p] <= 127 || seen[p] {
                continue;
            }
            let (mut x0, mut y0, mut x1, mut y1) = (x, y, x, y);
            stack.push(p as u32);
            seen[p] = true;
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
                        if mask.data[np] > 127 && !seen[np] {
                            seen[np] = true;
                            stack.push(np as u32);
                        }
                    }
                }
            }
            boxes.push((x0, y0, x1, y1));
        }
    }

    let cap = inpainting_size as i64;
    // Grow each box by the context, trimming the context so the box stays within
    // the model's size when the component itself is not already that big.
    let mut wins: Vec<(i64, i64, i64, i64)> = boxes
        .into_iter()
        .map(|(x0, y0, x1, y1)| {
            let bw = x1 - x0 + 1;
            let bh = y1 - y0 + 1;
            let pad_w = if bw >= cap { 0 } else { CONTEXT_PX.min(cap - bw) };
            let pad_h = if bh >= cap { 0 } else { CONTEXT_PX.min(cap - bh) };
            (
                (x0 - pad_w).max(0),
                (y0 - pad_h).max(0),
                (x1 + pad_w).min(w - 1),
                (y1 + pad_h).min(h - 1),
            )
        })
        .collect();

    // Merge overlapping (or touching) windows, but never into a blob larger
    // than the model's own working size: on dense pages (wall-to-wall SFX)
    // unrestricted merging chains every component into one page-sized window,
    // which the cost gate below then rejects — dropping back to the shrunken
    // whole-page pass, exactly the blurry path windows exist to avoid. A merge
    // that would push either side past the cap (or past the page's own model
    // pass cost) is skipped; the windows simply overlap and each is inpainted
    // separately, with the caller keeping only mask pixels from each result.
    let merge_cap = cap;
    loop {
        let mut merged = false;
        'outer: for i in 0..wins.len() {
            for j in i + 1..wins.len() {
                let (ax0, ay0, ax1, ay1) = wins[i];
                let (bx0, by0, bx1, by1) = wins[j];
                if ax0 <= bx1 + 1 && bx0 <= ax1 + 1 && ay0 <= by1 + 1 && by0 <= ay1 + 1 {
                    let (nx0, ny0) = (ax0.min(bx0), ay0.min(by0));
                    let (nx1, ny1) = (ax1.max(bx1), ay1.max(by1));
                    if (nx1 - nx0 + 1) <= merge_cap && (ny1 - ny0 + 1) <= merge_cap {
                        wins[i] = (nx0, ny0, nx1, ny1);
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

    wins.sort_by_key(|(x0, y0, _, _)| (*y0, *x0));
    wins.into_iter()
        .map(|(x0, y0, x1, y1)| Window {
            x0: x0 as u32,
            y0: y0 as u32,
            x1: (x1 + 1) as u32, // exclusive
            y1: (y1 + 1) as u32,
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
        let wins = plan_windows(&m, 1024);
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
        let wins = plan_windows(&m, 1024);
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
        let wins = plan_windows(&m, 1024);
        assert_eq!(wins.len(), 1);
        let w = &wins[0];
        assert!(w.x0 <= 500 && w.x1 >= 2100);
        // component is wider than the cap: context trimmed to zero, window == component box
        assert_eq!(w.x1 - w.x0, 1600);
    }

    #[test]
    fn empty_mask_no_windows() {
        let m = blank(500, 500);
        assert!(plan_windows(&m, 1024).is_empty());
    }
}
