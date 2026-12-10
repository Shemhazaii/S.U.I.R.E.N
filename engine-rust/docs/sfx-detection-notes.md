# SFX / onomatopoeia detection — design notes (draft, 2026-12-10)

Problem (observed, old job 78dc4850): pages whose only lettering is hand-drawn
SFX/erangan produce ZERO detected blocks — pipeline inpaints nothing and
passes the page through raw (`translated == background` md5 match). The main
detector (DBNet/CTD) is trained mostly on bubble-contained horizontal text;
free-floating, rotated, stroked SFX glyphs fall under its score threshold.

No new model needed for a first pass — two cheap ideas:

1. **SFX fallback pass (`sfx_pass` setting, default off → on when proven):**
   - Fires only when the page has 0 blocks (or <2 and large blank area) —
     the exact failure signature, so zero cost on normal pages.
   - Re-run the SAME CRAFT detector at lowered thresholds
     (text/box/word ~0.5) on a 2-4x upscaled page (we already upscale ≤4x for
     OCR — reuse that path).
   - Keep candidates that pass: high stroke contrast (binarized ink ratio in
     bbox > 0.12), aspect ratio < 4:1, size within [40px, 40% of page].
   - Merge as regular blocks with `sfx: true` in the block JSON.

2. **Rotation handling:** DBNet misses rotated text but manga-ocr reads it.
   Mark blocks `rotated: true` when the OBB angle > 15°; renderer already
   keeps OBB info — draw SFX text at OBB angle, skip bubble-fit logic
   (`manual: true` path), single line, no balanced wrap.

Translation policy (defer decision to user): default = keep SFX untranslated
(glossary pass-through), optional `translate_sfx` flag feeding Hy-MT3 the way
bubbles work. SFX glossary table can come later; keep `sfx:true` in blocks
JSON so an editor "add layer from region" flow can override per-page.

Validation plan (needed before enabling):
- Harvest 10+ SFX-only pages from the NAS share (/mnt/suiren-files) — the old
  failing job's pages if still on disk, plus any action-heavy chapter.
- Ground truth: hand-mark bboxes on 5 pages; measure recall/precision of the
  fallback pass vs false positives on 10 normal pages (FP is the real risk).
- Bench: fallback adds ~0 cost on normal pages (gated by 0-block trigger);
  on SFX pages +1 detection pass ~3-6 s/page CPU.

Open questions for the user:
- Translate SFX (romaji/EN) or leave art untouched and only make them
  editable layers in the editor?
- Is a false positive (a random scribble boxed as SFX) worse than a missed
  SFX? Drives the thresholds.

## What actually shipped (branch feature/sfx-detection, 2026-12-10)
Implementation differs from the sketch above — simpler, measured:

- `sfx_pass` setting (default ON, WS override `"sfx_pass": false`); fires
  only when the main detector returns 0 areas (exact failure signature).
- Fallback = SAME DBNet at text 0.3 / box 0.4, unclip 2.3, detect 2048
  (same geometry as main pass), auto_rotate on.
- Filters: hard score floor 0.3 + dense-ink ratio >= 8% on a coarse grid
  (rejects smudges/scratches), min 24px side, max 1/4 page area.
- Survivors get their quads padded 25% from centroid and the mask is
  repainted from the padded quads — DBNet boxes only the dense core of
  vertical SFX strings; padding recovered the trailing strokes AND flipped
  OCR from 'せすぎ' (garbage) to the correct '甘すぎ' -> "Too sweet.".
- Normal pages (blocks > 0): fallback never fires, output byte-path
  unchanged; verified on 3 text pages (same block counts as v0.2.0).

Measured on the sketch-page sample (thin hand-drawn SFX, main pass 0):
- v1 2048/.3/.4/unclip2.0: 1 area score 0.507, OCR 'せすぎ' (unclip 2.0
  clipped a glyph), translation semantically OK but letter lost.
- v2 4096/.25/.35/unclip2.3: garbage — scores collapse to ~0, single-char
  OCR, hallucinated translations. detect_size changes score calibration:
  4096 is NOT "safer", it is worse. Score floor 0.3 kills this class.
- v5 final 2048/.3/.4 + floor + 25% pad + mask repaint: OCR '甘すぎ',
  translated "Too sweet.", main glyphs inpainted clean.
- known leftover: a ~25px chōonpu tail stroke survived FitText mask
  refinement (refit shrinks back to OCR textlines). Next iteration: either
  dilation bump for sfx blocks or skip refinement for them.
- FP probe (clean face crop, hatching + radial lines, zero glyphs):
  0 candidates -> identical pass-through as sfx_pass OFF.
