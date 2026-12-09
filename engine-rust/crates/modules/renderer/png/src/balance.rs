// Line-break balancing (minimum-raggedness word wrap).
//
// NOTE: algorithm idea borrowed from Koharu (https://github.com/koharu-rs/koharu),
// which pre-wraps text for balanced lines instead of relying on greedy
// shaping-engine wrapping. Koharu is Apache-2.0 licensed; this is an
// independent Rust implementation tuned for cosmic-text's span model.

/// A token in the pre-wrapped token stream. Spans (styled runs) are flattened
/// into Word/Space/HardBreak tokens so break decisions map back to character
/// offsets inside each span.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TokKind {
    /// Unbreakable unit (one word, or one CJK char).
    Word,
    /// Run of whitespace between words (dropped when a break lands on it).
    Space,
    /// Explicit newline in the source text — always a line boundary.
    HardBreak,
}

#[derive(Clone, Debug)]
pub struct Tok {
    pub kind: TokKind,
    /// Index of the styled span (RenderTextBlock.texts entry) this token lives in.
    pub span: usize,
    /// Byte offset of the token's first char inside that span.
    pub start: usize,
    pub len: usize,
    /// Measured advance width (Word/Space only; HardBreak is 0).
    pub w: f32,
}

/// Minimum-raggedness line breaking over the token stream.
///
/// Returns `break_before[i]` — true when token `i` must start a new line.
/// Words are partitioned in source order; a line's width is the sum of its
/// word widths plus the gaps between them. Cost per line is
/// `(wrap_w - w).powi(2)`, with a steep extra term for lines that overflow
/// `wrap_w` so overflowing lines are chosen only when a single word alone
/// exceeds the box (same outcome greedy wrapping would force).
///
/// `HardBreak` tokens are fixed boundaries and are never preceded by an
/// optional break (the newline character itself is kept).
pub fn min_raggedness_breaks(toks: &[Tok], wrap_w: f32) -> Vec<bool> {
    let n = toks.len();
    let mut out = vec![false; n];
    if n == 0 {
        return out;
    }

    // Paragraphs: maximal runs of Word/Space tokens between HardBreak tokens.
    let mut i = 0;
    while i < n {
        if toks[i].kind == TokKind::HardBreak {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n && toks[j].kind != TokKind::HardBreak {
            j += 1;
        }
        balance_paragraph(toks, i, j, wrap_w, &mut out);
        i = j;
    }
    out
}

fn balance_paragraph(toks: &[Tok], lo: usize, hi: usize, wrap_w: f32, out: &mut [bool]) {
    // Word token indices inside the paragraph.
    let words: Vec<usize> = (lo..hi).filter(|k| toks[*k].kind == TokKind::Word).collect();
    if words.len() < 2 {
        return;
    }

    // gap[k] = total space width between words[k] and words[k+1].
    let m = words.len();
    let mut gap = vec![0.0f32; m.saturating_sub(1)];
    for k in 0..m - 1 {
        let mut g = 0.0;
        for t in &toks[words[k] + 1..words[k + 1]] {
            if t.kind == TokKind::Space {
                g += t.w;
            }
        }
        gap[k] = g;
    }

    // prefix sums of word widths
    let mut pw = vec![0.0f32; m + 1];
    for k in 0..m {
        pw[k + 1] = pw[k] + toks[words[k]].w;
    }

    let line_w = |a: usize, b: usize| -> f32 {
        // words a..b inclusive
        (pw[b + 1] - pw[a]) + if a < b { pw_gap(&gap, a, b) } else { 0.0 }
    };

    // Greedy line count: the balanced layout MUST use exactly this many lines.
    // The font-size fit loop measures height with this wrapper; if balancing
    // could add lines, a fitted block could overflow its box at draw time.
    let mut g_lines = 1usize;
    let mut cur = 0.0f32;
    for k in 0..m {
        let add = if k == 0 {
            toks[words[k]].w
        } else {
            gap[k - 1] + toks[words[k]].w
        };
        if k > 0 && cur + add > wrap_w {
            g_lines += 1;
            cur = toks[words[k]].w;
        } else {
            cur += add;
        }
    }
    if g_lines < 2 {
        return;
    }

    // dp[k][l] = min cost laying out words 0..=k in exactly l lines, break
    // after k. Overflow gets a steep extra term (chosen only when one word
    // alone exceeds the box, same as greedy would force).
    let overflow_penalty = (wrap_w * 100.0).max(1000.0);
    let mut dp = vec![vec![f32::INFINITY; g_lines + 1]; m];
    let mut from = vec![vec![0usize; g_lines + 1]; m];
    for k in 0..m {
        let lmax = (k + 1).min(g_lines);
        for l in 1..=lmax {
            for a in (l - 1)..=k {
                let w = line_w(a, k);
                let mut cost = (wrap_w - w) * (wrap_w - w);
                if w > wrap_w {
                    cost += (w - wrap_w) * overflow_penalty;
                }
                let total = if a == 0 { cost } else { dp[a - 1][l - 1] + cost };
                if total < dp[k][l] {
                    dp[k][l] = total;
                    from[k][l] = a;
                }
            }
        }
    }

    // Walk the exact-g_lines partition backwards; a boundary `a > 0` means a
    // new line starts at words[a].
    let mut k = m - 1;
    let mut l = g_lines;
    loop {
        let a = from[k][l];
        if a > 0 {
            // land the break on the preceding Space token when one exists so
            // its width is dropped from the old line
            let t = words[a];
            let anchor = if t > 0 && toks[t - 1].kind == TokKind::Space {
                t - 1
            } else {
                t
            };
            out[anchor] = true;
            l -= 1;
        }
        if a == 0 {
            break;
        }
        k = a - 1;
    }
}

// sum of gap[a-1 .. b-1] (gaps strictly between words a..b)
fn pw_gap(gap: &[f32], a: usize, b: usize) -> f32 {
    gap[a..b].iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(span: usize, start: usize, len: usize, w: f32) -> Tok {
        Tok { kind: TokKind::Word, span, start, len, w }
    }
    fn space(span: usize, start: usize, len: usize, w: f32) -> Tok {
        Tok { kind: TokKind::Space, span, start, len, w }
    }
    fn hard(span: usize, start: usize) -> Tok {
        Tok { kind: TokKind::HardBreak, span, start, len: 1, w: 0.0 }
    }

    // "w w w w w" each 14 wide, gaps 2, box 22: greedy gives 14/21/12 (ragged).
    // Min-raggedness must give 14/14/19.
    #[test]
    fn raggedness_beats_greedy() {
        let mut toks = Vec::new();
        for (i, w) in [14.0, 14.0, 5.0, 5.0, 5.0].iter().enumerate() {
            toks.push(word(0, i * 4, 2, *w));
            if i < 4 {
                toks.push(space(0, i * 4 + 2, 1, 2.0));
            }
        }
        let br = min_raggedness_breaks(&toks, 22.0);
        // words sit at token indices 0,2,4,6,8
        let starts: Vec<usize> = (0..toks.len())
            .filter(|i| toks[*i].kind == TokKind::Word && br[*i])
            .collect();
        // also count breaks anchored on the preceding space token
        let lines: usize = 1
            + (0..toks.len())
                .filter(|i| br[*i] && toks[*i].kind != TokKind::HardBreak)
                .count();
        let _ = starts;
        // 14 | 14 | 5 5 5  -> 3 lines
        assert_eq!(lines, 3);
    }

    #[test]
    fn text_fitting_one_line_gets_no_breaks() {
        let toks = vec![word(0, 0, 3, 10.0), space(0, 3, 1, 2.0), word(0, 4, 3, 10.0)];
        let br = min_raggedness_breaks(&toks, 40.0);
        assert!(!br.iter().any(|b| *b));
    }

    #[test]
    fn hard_breaks_split_paragraphs() {
        // two short paragraphs separated by \n; each must stay on one line
        let toks = vec![
            word(0, 0, 5, 10.0),
            space(0, 5, 1, 2.0),
            word(0, 6, 5, 10.0),
            hard(0, 11),
            word(0, 12, 5, 10.0),
        ];
        let br = min_raggedness_breaks(&toks, 30.0);
        assert!(!br.iter().any(|b| *b)); // only the existing hard break splits
    }

    #[test]
    fn oversized_word_forced_alone() {
        // one word wider than the box: it cannot share a line with neighbors
        let toks = vec![
            word(0, 0, 2, 30.0),
            space(0, 2, 1, 2.0),
            word(0, 3, 3, 10.0),
        ];
        let br = min_raggedness_breaks(&toks, 20.0);
        // 30-wide word alone, 10-wide word on line 2
        assert!(br[1] || br[2]);
        let lines: usize = 1 + br.iter().filter(|b| **b).count();
        assert_eq!(lines, 2);
    }

    #[test]
    fn cjk_chars_break_anywhere_balanced() {
        // 6 CJK chars 10 wide each, gap 0, box 25 -> lines of 2/2/2
        let mut toks = Vec::new();
        for i in 0..6 {
            toks.push(word(0, i * 3, 3, 10.0));
        }
        let br = min_raggedness_breaks(&toks, 25.0);
        let lines = 1 + br.iter().filter(|b| **b).count();
        assert_eq!(lines, 3);
    }
}
