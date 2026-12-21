//! Koharu-style SFX handling: sound effects that the translator left in
//! Japanese script are romanized instead of rendering raw kana in the
//! output. Runs after translate stages; idempotent (romaji output is
//! ASCII, so re-runs don't re-touch it).

use textline_merge::TextBlock;

/// True when the string contains Japanese kana (hiragana or katakana).
pub fn has_kana(s: &str) -> bool {
    s.chars()
        .any(|c| matches!(c, '\u{3041}'..='\u{309F}' | '\u{30A0}'..='\u{30FF}'))
}

/// True when the string contains kanji (CJK ideographs).
fn has_kanji(s: &str) -> bool {
    s.chars().any(|c| matches!(c, '\u{4E00}'..='\u{9FFF}'))
}

/// Heuristic: short, symbol-padded kana-only blurb with no kanji and no
/// latin — typical floating SFX lettering (たゅぷ…♡, ドン!). Detector
/// flags win when present; this covers the ones the class misses.
pub fn looks_like_sfx(src: &str) -> bool {
    let t: String = src.chars().filter(|c| !c.is_whitespace()).collect();
    if t.is_empty() || t.chars().count() > 14 || !has_kana(&t) || has_kanji(&t) {
        return false;
    }
    t.chars().all(|c| {
        matches!(c, '\u{3041}'..='\u{30FF}')
            || matches!(
                c,
                '゛' | '゜' | '々' | 'ー' | '…' | '!' | '？' | '?' | '！' | '♡' | '♥' | '.' | '・' | '~'
            )
    })
}

const SMALL_TSU_MARKER: char = '\u{1}';

/// Rough Hepburn romanization good enough for manga SFX lettering.
pub fn to_romaji(src: &str) -> String {
    let mut out = String::new();
    for c in src.chars() {
        match c {
            '…' | '!' | '?' | '？' | '！' | '♡' | '♥' | '.' | '~' | '・' => out.push(c),
            'ー' => {
                // elongate: repeat the last vowel letter
                let v = out.chars().rev().find(|c| "aeiou".contains(*c)).unwrap_or('a');
                out.push(v);
            }
            'っ' | 'ッ' => out.push(SMALL_TSU_MARKER),
            ' ' => out.push(' '),
            _ => match kana_to_romaji(c) {
                Some(r) => out.push_str(r),
                None => out.push(c),
            },
        }
    }
    // small tsu doubles the following consonant; drop it at line ends
    let chars: Vec<char> = out.chars().collect();
    let mut res = String::new();
    for (i, c) in chars.iter().enumerate() {
        if *c == SMALL_TSU_MARKER {
            if let Some(&n) = chars.get(i + 1) {
                if "bcdfghjklmpqrstvwxyz".contains(n) {
                    res.push(n);
                }
            }
        } else {
            res.push(*c);
        }
    }
    res
}

/// Single-mora gojūon map (yōon combos come through as separate chars;
/// small ゃゅょ map to their full forms, which reads acceptably for SFX).
fn kana_to_romaji(c: char) -> Option<&'static str> {
    Some(match c {
        'あ' | 'ア' => "a",
        'い' | 'イ' => "i",
        'う' | 'ウ' => "u",
        'え' | 'エ' => "e",
        'お' | 'オ' => "o",
        'か' | 'カ' => "ka",
        'が' | 'ガ' => "ga",
        'き' | 'キ' => "ki",
        'ぎ' | 'ギ' => "gi",
        'く' | 'ク' => "ku",
        'ぐ' | 'グ' => "gu",
        'け' | 'ケ' => "ke",
        'げ' | 'ゲ' => "ge",
        'こ' | 'コ' => "ko",
        'ご' | 'ゴ' => "go",
        'さ' | 'サ' => "sa",
        'ざ' | 'ザ' => "za",
        'し' | 'シ' => "shi",
        'じ' | 'ジ' => "ji",
        'す' | 'ス' => "su",
        'ず' | 'ズ' => "zu",
        'せ' | 'セ' => "se",
        'ぜ' | 'ゼ' => "ze",
        'そ' | 'ソ' => "so",
        'ぞ' | 'ゾ' => "zo",
        'た' | 'タ' => "ta",
        'ち' | 'チ' => "chi",
        'つ' | 'ツ' => "tsu",
        'づ' | 'ヅ' => "zu",
        'て' | 'テ' => "te",
        'で' | 'デ' => "de",
        'と' | 'ト' => "to",
        'ど' | 'ド' => "do",
        'な' | 'ナ' => "na",
        'に' | 'ニ' => "ni",
        'ぬ' | 'ヌ' => "nu",
        'ね' | 'ネ' => "ne",
        'の' | 'ノ' => "no",
        'は' | 'ハ' => "ha",
        'ば' | 'バ' => "ba",
        'ぱ' | 'パ' => "pa",
        'ひ' | 'ヒ' => "hi",
        'び' | 'ビ' => "bi",
        'ぴ' | 'ピ' => "pi",
        'ふ' | 'フ' => "fu",
        'ぶ' | 'ブ' => "bu",
        'ぷ' | 'プ' => "pu",
        'へ' | 'ヘ' => "he",
        'べ' | 'ベ' => "be",
        'ぺ' | 'ペ' => "pe",
        'ほ' | 'ホ' => "ho",
        'ぼ' | 'ボ' => "bo",
        'ぽ' | 'ポ' => "po",
        'ま' | 'マ' => "ma",
        'み' | 'ミ' => "mi",
        'む' | 'ム' => "mu",
        'め' | 'メ' => "me",
        'も' | 'モ' => "mo",
        'ゃ' | 'ャ' | 'や' | 'ヤ' => "ya",
        'ゅ' | 'ュ' | 'ゆ' | 'ユ' => "yu",
        'ょ' | 'ョ' | 'よ' | 'ヨ' => "yo",
        'ら' | 'ラ' => "ra",
        'り' | 'リ' => "ri",
        'る' | 'ル' => "ru",
        'れ' | 'レ' => "re",
        'ろ' | 'ロ' => "ro",
        'わ' | 'ワ' | 'を' | 'ヲ' => "wa",
        'ん' | 'ン' => "n",
        'ゎ' | 'ヮ' => "wa",
        _ => return None,
    })
}

/// After translation surfaced, apply the SFX policy (Koharu parity):
/// - "auto"   (default): SFX still in Japanese script become romaji and
///            get the onomatopoeia flag for styled lettering.
/// - "keep"   : never rewrite; still flag SFX blocks for font styling.
/// - "off"    : completely passive (Koharu-unlike, raw model output).
pub fn romanize_untranslated_sfx(blocks: &mut [TextBlock], mode: &str) {
    if mode == "off" {
        return;
    }
    let mut touched = 0usize;
    for b in blocks.iter_mut() {
        let src = b.source_text.clone().unwrap_or_else(|| b.text.clone());
        if !(b.onomatopoeia || looks_like_sfx(&src)) {
            continue;
        }
        if mode == "keep" {
            b.onomatopoeia = true;
            continue;
        }
        // drawn text still kana = translator echoed / no target term
        if !has_kana(&b.text) {
            continue;
        }
        let ro = to_romaji(&src);
        if ro.trim().is_empty() || has_kana(&ro) {
            continue; // nothing sensible; keep source
        }
        // the renderers (png/html) draw the translations map, not .text —
        // patch both so editor and export agree (same rule as ws stages).
        b.text = ro.clone();
        if let Some(k) = b.translations.get("last_trans").cloned() {
            b.translations.insert(k, ro);
        }
        b.onomatopoeia = true;
        touched += 1;
    }
    if touched > 0 {
        tracing::info!("sfx: {touched} untranslated sound effect(s) romanized");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sfx_detection() {
        assert!(looks_like_sfx("たゅぷ…♡"));
        assert!(looks_like_sfx("ドン!"));
        assert!(looks_like_sfx("ざっ"));
        assert!(!looks_like_sfx("お義母さん怖い")); // kanji -> dialog
        assert!(!looks_like_sfx("Upacara Masuk")); // latin
        assert!(!looks_like_sfx("本当に挿れるの怖いよ")); // dialog-ish, kanji
    }

    #[test]
    fn romaji_basics() {
        assert_eq!(to_romaji("ドキドキ"), "dokidoki");
        assert_eq!(to_romaji("ざっ"), "za"); // trailing small tsu drops
        assert_eq!(to_romaji("ざっつ"), "zattsu"); // doubled t
        assert_eq!(to_romaji("ドン"), "don");
        assert_eq!(to_romaji("たゅぷ"), "tayupu");
        assert!(!has_kana(&to_romaji("ドキドキ")));
    }
}
