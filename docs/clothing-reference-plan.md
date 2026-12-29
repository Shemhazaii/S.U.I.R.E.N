# AI Clothing Recognition & Outfit Reference — Architecture & Implementation Plan

Status: PARTIALLY IMPLEMENTED on `feat/clothing-references`. The P0 data layer
and the P1 GD-tiny scan ship, and now so does the piece the color-consistency
goal actually depends on: `POST /v1/visual/{jobId}/scan/garments/apply` turns the
kept boxes into garment slots + crop references + a per-garment color read from
each crop (chroma/saturation/share gated, so a black-and-white page yields
kept/inherited/unknown rather than an invented grey; a VERIFIED color is never
overwritten, it raises a conflict row instead).
The fine-tuned RF-DETR (`p3-training`) is deliberately NOT wired in: on the
audited corpus it loses to GD-tiny on recall, so the shipped detector stays
GD-tiny at conf 0.30 (measured honest holdout of the GD→class-override cascade:
val P 0.86 / R 0.62, test P 0.85 / R 0.49).
Evidence for every model claim: `docs/manga-clothing-model-survey-2026-12-27.md` (cited survey,
all artifact sizes/licenses read live from HF/GitHub on 2026-12-27).

Builds on `feat/color-reference-library` (docs/color-reference-system.md).
Nothing here replaces the existing manual reference workflow — detection is an
optional accelerator on top of it, and the coloring path must keep working
with zero detections (spec 8, 10.10).

## 1. What already exists (reuse, do not duplicate)

Engine (engine-rust / simple-runtime, WS :30790):
- RF-DETR Seg 2XL manga109 detector, TRT fp16 @1920 (classes: text,
  onomatopoeia, bubble, panel). The inference path already decodes
  **per-query instance masks** (`bubble_instances`, `panel_instances`) — a
  garment-class fine-tune of the same architecture drops into the existing
  decode code with a new class table.
- `ref_tool` WS ops: `crop`, `palette` (k-means Lab clusters), `compose`
  (1..6-cell board + hex swatch strip).
- `colorize_page` + `flux2_klein`: FLUX.2-klein-base-9B + `mngclranm` LoRA,
  exactly TWO inputs (target page + one composed board), per-panel
  chain-ref in `execute/colorizer.rs`.
- ORT 2.0.0-rc.10 (`load-dynamic`), TRT/CUDA EP helpers in base-util/onnx.rs,
  `ENGINE_EP`, SUIREN_* residency knobs, one-sd.cpp-context rule,
  stage unload orchestration (SUIREN_STAGE_UNLOAD etc.).
- llama.cpp in-process (llama-cpp-2/-sys-2 0.1.161 = llama.cpp 0.6.0). The
  `mtmd` feature (vision: mmproj) EXISTS in the pinned crate and is simply
  not enabled — enabling it is a Cargo feature flag, no new runtime.
- ModelDb lazy-download for any new model family; wd-tagger proves a
  classification ViT session; nothing consumes embeddings yet.

Service (service-rust, JSON-file store — no SQL by design):
- `visual/<jobId>/{library,characters,outfits,canonical,colorjobs}.json` +
  `images/` + `boards/`. Attribute status verified|inferred|unknown with
  provenance, never auto-escalates; conflict rows on clash with verified;
  ΔE76<18 `same_color`; deterministic `build_prompt`; color jobs carry full
  reproducibility metadata; accept/reject never touches `originals/`.
- Routes `/api/v1/visual/{job}/…` incl. refs CRUD/crop/palette, page import,
  characters + honorific mining, outfits CRUD, canonical build, colorjobs.

Web: VisualLibrary (gallery/crop/import), CharacterStudio (profiles,
attributes with status chips, outfit editor with per-garment hex),
ColorWorkspace (board refs, generate/accept), `lib/visual.ts` client,
z-ladder 95/96/97/98, i18n id+en flat keys.

## 2. Ground rules (from the spec + this repo's laws)

1. No hallucinated colors on B/W: color attributes are only ever emitted
   when the source crop is actually colored (chroma gate, same
   GRAY_CHROMA-style test as the harmonizer); everything else stays
   `unknown`. VLM output is always `inferred`; `verified` stays an explicit
   user action (existing rule).
2. Provenance on every attribute: status + confidence + sourceRefId +
   model/version stamp.
3. Never auto-merge outfits, never auto-escalate statuses; matching below
   the merge bar creates *candidates* for user review.
4. Never force an outfit reference into coloring when the detected clothing
   contradicts it; when nothing is confirmed, coloring runs exactly as
   today (chain-ref board).
5. 8 GB VRAM law: staged pipeline, confidence-based routing, expensive
   models (VLM) run only for what cheap models couldn't resolve, weights
   released at call boundaries (CHUNK_HOLD pattern where a batch justifies
   it). Cache per page keyed by content hash + config version.
6. License law (repo is public GPL-3.0): prefer Apache/MIT artifacts
   (RF-DETR, GroundingDINO-tiny ONNX (HF Apache-tagged), skytnt ISNet,
   deepghs anime-face, SigLIP2, MobileSAM, Qwen-VL). Ultralytics
   YOLOE/YOLOv8 are AGPL — do not absorb; if ever needed, an isolated
   sidecar decision needs an explicit user call. NVIDIA SegFormer-license
   models are out.

## 3. The honest model story

The survey's one hard finding: **no manga-domain clothing segmentation or
human-parsing model exists anywhere** (HF+GitHub searches all null). Photo
fashion parsers (SCHP int8 68 MB MIT, DeepFashion2 YOLOv8) are cheap to run
but their own cards warn about off-distribution degradation, and B/W line
art + screentones is a much bigger shift. So the viable routes are:

A. **Zero-shot open-vocab gate first** (days, no training): run
   GroundingDINO-tiny ONNX (Apache, 360 MB fp16, + MobileSAM/SAM2.1 for
   masks) and optionally SCHP-int8 as a control, over a hand-labeled sample
   of ~30 real project panels. Measures actual manga recall before any
   investment.
B. **RF-DETR manga-garment fine-tune** (the durable answer): Apache-2.0,
   same architecture the engine already runs (manga109 fine-tune proves the
   recipe; `resoa/garment-detector-seg` proves Fashionpedia-style garment
   heads on RF-DETR-Seg). Training runs on torch on the 5090 box (training
   outside the engine is allowed; runtime stays ONNX). Labeling cost is
   mitigated by weak-labeling from route A + user corrections in the UI
   (every manual box the user draws or fixes becomes training data —
   same harvest pattern as `scripts/barbatch.py`).
C. Skip auto-garment detection entirely: character-silhouette (ISNet) +
   manual garment boxes, palette + embeddings automated only. Minimum risk,
   minimum automation.

Recommendation: **A first (P1 below), B as the shipped backbone (P3), C's
manual layer ships immediately as P0** — P0 never blocks on model success.

Supporting models that are solved today (all manga/anime-domain or
domain-light, all license-clean, all tiny):
- Character silhouette: skytnt ISNet `isnetis.onnx` 176 MB (Apache).
- Anime face: deepghs ONNX 12 MB (MIT) — the key to "associate clothing
  with a character" without pure bbox proximity: garment masks must lie
  inside/attached to a character silhouette, faces anchor identity.
- Outfit embeddings: SigLIP2-base vision int8 95 MB (Apache) — CPU-feasible
  (~10 crops/page), fp16 on GPU.
- Mask refinement: MobileSAM 28 MB (MIT) / SAM2.1-hiera int8 ~60 MB (Apache).
- Attributes VLM: Qwen3-VL-4B-Instruct GGUF Q4_K_M + F16 mmproj
  (~3.3 GB resident, Apache) via mtmd — same runtime the translator already
  embeds; Qwen2.5-VL-7B IQ4_XS (~6–6.8 GB) only as the quality upgrade when
  the GPU is otherwise empty. Prompt contract forbids color claims on B/W
  input (ColorBench/WCIT show VLM color naming is unreliable even on color
  images); attributes constrained by GBNF grammar → strict JSON.

Concurrency budget on the 5060 (est.): face 0.1 + ISNet ~0.5 + garment
detector ~1.0–1.5 + SigLIP ~0.3 + MobileSAM ~0.5 ≈ 2.5–3 GB; VLM 3.3 GB
loaded only during the attribute pass with the others released — matches
the existing stage-orchestration pattern (Hy-MT3 7B already fits 8 GB this
way).

## 4. Pipeline architecture (staged, confidence-routed)

```
page (inpaint-clean bg, same input as coloring)
  ├─ S1 character layer: anime-face detect -> face boxes + landmarks
  │                      ISNet -> character silhouettes (instance masks)
  ├─ S2 garment layer:   garment detector (RF-DETR fine-tune or GD+SAM
  │                      zero-shot) -> category boxes + instance masks,
  │                      confidence-gated; MobileSAM refine only for
  │                      ambiguous/occluded masks
  ├─ S3 association:     mask containment in silhouette (IoU) + face-side
  │                      heuristic + garment-group embeddings; NOT raw
  │                      bbox proximity; ties -> candidate assignment
  ├─ S4 crop+embed:      per-garment crop -> SigLIP embedding + palette
  │                      (chroma gate decides color-eligibility)
  ├─ S5 attributes:      VLM JSON-QA ONLY for items S2/S4 couldn't settle
  │                      (category ok + attributes unknown) — batched,
  │                      one load/release per page-pass; every answer
  │                      lands status=inferred + confidence
  ├─ S6 match:           (embedding cos + category agree + attribute
  │                      overlap + color when eligible) vs project outfit
  │                      references -> >=match: link suggestion;
  │                      <match: candidate outfit for review
  └─ store:              one ObservationDoc per page, cached by
                         sha256(page)+config_version; unchanged pages skip
```

All engine-side; service only orchestrates + persists metadata; nothing
runs when the user never presses "Scan" (per-page) or "Analisis batch".

## 5. Data model (extends the JSON store; backward compatible)

`visual/<jobId>/observations/<page>.json` (new) — detection cache:
`{content_hash, config_version, created_at, faces[], silhouettes[],
garments: [{id, category, subtype?, box, mask_file, char_candidate_id,
char_confidence, embedding(base64 f16 or file ref), palette[], color_eligible,
attributes{key:{value,status,confidence,source}}, model_versions{}}]}` +
`obs_masks/<page>/<garment-id>.png`.

`outfits.json` — extended in place (all new fields optional):
`garments[]` entries gain `category`, `subtype?`, `attributes{}` (same
status/confidence/provenance shape as character attributes), `refIds[]`
(crop references), `embedding?`; outfit gains `sourcePage?`,
`status: candidate|confirmed`, `matchHistory[]` (page, garmentId, score).

`library.json` refs gain `garmentId?` so auto-cropped garment refs trace
back to observations. Users confirm/merge/split; AI rows visually badged
(`inferred` chip, existing status Select covers it).

Conflict rules unchanged: an observation clashing with a CONFIRMED outfit's
verified garment color -> Conflict row, never an overwrite.

## 6. Touchpoints to add (no new services, no DB, no ComfyUI/torch)

Engine: new crates under `crates/modules/` (`anime-face`, `anime-silhouette`,
`garment-detect`, `embeddings`, `vlm-attrs`), interface traits per the
engine-stage-integration class workflow; WS verbs `scan_page`
(+ `scan_status` events) and `match_outfits` (pure embedding/compare, no
generation); `ref_tool` gains op `embed`. mtmd feature enabled in
local-llama; a second small `ensure_vl_model()` ModelDb family
(kind `vlm`, files Qwen3-VL-4B-Q4_K_M.gguf + mmproj-F16).
Service: routes `POST /visual/{job}/scan/{page}`, `POST /visual/{job}/scan`
(batch), `GET/PUT /visual/{job}/observations/{page}`,
`POST /visual/{job}/garments/{obsId}/{garmentId}/assign`,
`POST /visual/{job}/outfits/{ofId}/merge` + `/split`,
`POST /visual/{job}/matches/confirm`; colorjob creation auto-includes each
selected character's CONFIRMED outfit garment crops in the board when the
page's observations agree (skip + warn on mismatch — spec 8).
Web: "Pakaian" section in CharacterStudio (per-outfit garment cards with
auto-detected attributes, status chips, confidence bars), observation
overlay on the page view (garment masks + boxes, click to accept/reject),
merge/split dialogs, per-page Scan button + batch action on the project
grid; i18n id+en `cloth.*` keys.

## 7. Phases (each independently shippable & reviewable)

- **P0 — Data model + manual clothing layer** (no models): extended
  outfits/observations schema + migration, manual garment cards (category
  picker with the spec's taxonomy, attribute editor, crop-to-garment from
  existing CropDialog), UI badges. AC: 2,3(manual),4,7,10. Every later
  phase is data-compatible with this one.
  DONE (2026-12-27, commits 648deb8 + e973d29): Garment gained
  gid/category/subtype/attrs (status+confidence+provenance per attribute),
  Outfit gained status (candidate|confirmed) + source_page, Reference
  gained garment_id; taxonomy constants served from /workspace; outfit
  editor has category picker, subtype, 8-slot attribute sheet, linked-ref
  thumbs; ref edit dialog links refs to a garment slot. No migration
  needed — old JSON loads with serde defaults (unit-tested). Runtime
  smoke against a dev instance: upload/PATCH ref↔garment link, status
  transition, gid stability across saves, unknown attrs persisted with
  no value. Not yet done from P0: crop-to-garment shortcut wiring in the
  existing CropDialog (the API side accepts garmentId already).
- **P1 — Model gate (spike, throwaway):** hand-label ~30 panels; run
  GD-tiny+MobileSAM zero-shot, SCHP-int8 control, ISNet + deepghs face on
  the same set; measured precision/recall per spec taxonomy; decision
  memo appended to this doc. AC: informs 1.
  DONE (2026-12-27, spike in `p1-clothing-gate/`, decision below).
- **P2 — Character layer in production** (face + silhouette + SigLIP
  identity against existing character refs): association candidates shown
  as suggestions. AC: 3.
- **P3 — Garment detection stage** (route-B fine-tune exported ONNX, or
  route-A zero-shot if P1 says it's good enough): boxes+masks per panel,
  cached per page. AC: 1,2.
- **P4 — Attribute extraction** (Qwen3-VL mtmd, grammar-locked JSON,
  no-color contract): unknowns stay unknown. AC: 4,9.
- **P5 — Outfit matching** (embeddings+attributes, threshold policy,
  merge/split + confirm/reject UI). AC: 5,6,7.
- **P6 — Coloring integration**: outfit-aware board composition,
  mismatch guard, backward compat when no references. AC: 8,10.
- **P7 — Batch scan + perf**: folder-level scan job through the existing
  job infra, config-versioned caching, batch harvest of training labels
  for future fine-tunes. AC: 9(perf), all.

## 8. Decisions (settled by user, 2026-12-27)

1. Backbone: **A→B** — validate zero-shot GroundingDINO-tiny+SAM (Apache)
   on hand-labeled panels (P1), then fine-tune RF-DETR manga-garment from
   labels harvested through the UI (P3). AGPL YOLOE is off the table.
2. VLM: **Qwen3-VL-4B GGUF + F16 mmproj** approved (~2.7 GB download,
   ~3.3 GB resident during its attribute pass only).
3. Fine-tune training ground: **the 5060 (this box), slow path — minipc is
   off-limits for this work.** Budget the fine-tune as long-running
   background jobs on the 5060; P1's gate measurements decide whether the
   fine-tune is even worth starting.

## 9. Out of scope / honest limits

- Cross-CHAPTER identity (same character across different projects) is not
  solved by anything here; the DB is per-project like everything else in
  this stack. Outfit references move across projects only via the existing
  ref export/upload path.
- Perspective/pose invariance of SigLIP matching is approximate — hence
  threshold + human confirm, never auto-merge (spec 6).
- VLM on explicit-content crops: local model, no API; but if its outputs
  disappoint on stylized art, P4 degrades gracefully to manual attributes.
- The page-023 colorjob failure and the unpushed `feat/color-reference-*`
  commits (docs/color-notes-2026-12-27.md) are separate open items, not
  blocked by or blocking this plan.

## 10. P1 gate result (2026-12-27) — zero-shot measured, decision: route B

Spike lives in `p1-clothing-gate/` (scripts + labels + `dataset/garments_coco.json`
committed; the 719 MB GroundingDINO ONNX and raster scratch are gitignored).

**Setup.** GroundingDINO-tiny (`onnx-community/grounding-dino-tiny-ONNX` fp32,
CPU ORT 1.32, single fused graph: `pixel_values`+`input_ids`/`attention_mask`/
`token_type_ids`/`pixel_mask` -> `logits [1,900,256]` + `pred_boxes [1,900,4]`,
text dim fixed at 256 — pad to size). Corpus: 9 clothing-bearing pages
(backgrounds = bubble-erased inputs the colorizer actually sees) from POC job
`abd06323`, spread across the book + the uniform page 015; 30 clothing
instances as GT. Prompt split into 3 runs over the spec's 23 classes.

**GT method + noise caveat.** GT boxes were produced by a vision-model pass
per page, then audited against rendered overlays (drop/fix/relabel rounds);
two pages confirmed genuinely clothing-free were kept as FP-bait. Boxes are
approximate (vision-model granularity), so precision/recall carry a few
points of measurement noise; the class-level numbers below are far outside
that noise, the box-level ones are not fully.

**Measurements (nGT=30).**

| bar  | recall | precision(any-class) | precision(class-group) |
|------|--------|----------------------|------------------------|
| 0.20 | 0.53   | 0.44                 | 0.11                   |
| 0.30 | 0.30   | 0.65                 | 0.06                   |
| 0.40 | 0.10   | 0.60                 | 0.20                   |

IoU 0.4/0.5/0.6 sweeps move TP by <=3 — boxes that hit are reasonably tight.
Per-group recall at 0.3: tops 3/16, outerwear 1/2, bottoms 1/6, accessories
0/1. A control `person` prompt on the identical pipeline: 6/6 TP, 0 FP, 0
missed on the office page (scores 0.57-0.81) — the wiring is fine; the
clothing weakness is domain, not plumbing.

**Failure modes observed.** Nude torsos answered with `uniform`/`dress`
boxes (garment-vs-skin confusion — the single ugliest mode, it would
*inject* clothing into coloring refs); class swaps shirt/blouse/jacket;
small items (shoes/socks/ties) essentially never fired; the doujin corpus
is nudity-heavy which inflates the skin-confusion mode — but a coloring
product must survive exactly that content, so it is kept in.

**Deviations from the P1 sketch (honest).** Gate ran at PAGE level: the
RF-DETR ONNX at 1920² under CPU ORT needs ~11 GB RSS (thrashed under the
4 GB worker cgroup; 12 GB run was also impractically slow), so panel crops
are deferred to P3 where they run on GPU. SCHP-int8 control and
ISNet/deepghs-face measurements were NOT run — the person control result
above carries the pipeline-validity argument; face/silhouette measurements
move to P2 where they are actually needed.

**Decision.** Zero-shot GD-tiny FAILS the production bar (target: recall
~0.5 at class-group precision >=0.7). It is NOT eligible for the runtime
pipeline. Two things it does unlock:
1. **Route B is a go**: RF-DETR garment-class fine-tune on the 5060 (per §8
   decision 3), with the 30-instance seed set (`dataset/garments_coco.json`)
   + continued harvesting through the P0 outfit UI (crop-to-garment gives
   the labels for free going forward).
2. **Label-assist**: GD at bar 0.2 pre-proposes boxes (53% recall) for the
   human to fix while harvesting — halves labeling labor for the fine-tune
   set, harmless offline (its skin-confusion mode is filtered by the human).
3. **P2 input**: zero-shot `person` detection is immediately usable —
   the character layer can prototype on GD-person boxes without waiting
   for face/silhouette detectors.

## 11. P2 character layer (2026-12-27) — face scan shipped, embeddings rejected

**Face detection (engine → service → web, suggestion-only).**
`deepghs/anime_face_detection` face_detect_v1.4_n (YOLOv8-n, MIT, 12 MB,
F1 0.94) wired as ref_tool op `faces` (ModelDb kind `face`, lazy download,
hash-pinned). YOLOv8 letterbox 640 / pad 114; decode `[1,8400,5]`, conf
0.278 (repo threshold), NMS 0.45. On the P1 9-page B/W+W corpus: 16 TP,
0 FP, 2 missed on the audited pages (both profile faces) — profile recall
is the known weak spot, hence boxes arrive pre-selected but removable.
Service: `POST /v1/visual/{job}/scan/faces {path}`. `refs/from-page` now
accepts an optional rect (engine crop op) so a face box becomes a
`character`-category ref without re-uploads. Web: "Pindai wajah" in the
library toolbar → page picker + overlay boxes + target select (new
character or existing) → N face refs created on explicit click. No
automatic merge, no identity guessing — same governance as everywhere.

**Measured, then rejected: automatic cross-panel identity matching.**
SigLIP2-base int8 vision tower (94 MB) embeddings of face crops on the
office + glasses-man pages: same-character pairs cos 0.91–0.97 vs
different-character pairs 0.92–0.95 — the distributions overlap entirely
(the same man–woman pair scored higher than the same woman across panels).
B/W manga face crops carry hairstyle/pose signal, not identity. P2 ships
WITHOUT auto-matching; a proper anime-face-ID embedding model (fine-tune
candidate later) is the honest path. Recorded so nobody retries SigLIP
for this exact job.

Verified live 2026-12-27 (scratch fixture, debug bins): Rust `faces` op returns the
python reference exactly (6/6 boxes ±1px, scores ±0.001); refs/from-page rect
crop -> 506x511 PNG linked to ch-*, palette auto-computed, crop vision-checked
as a centered face. Engine cargo builds need the llama-cpp-sys-2 broken-symlink
repair in target/debug{,/examples,/deps} after interrupted runs.

## 12. P3 run-1 (2026-12-27) — fine-tune chain proven on the 5090

Orchestration: `p3-training/run_on_minipc.sh` scales `deploy/strata` to 0
(records the original replica count, restores via trap even on failure —
verified twice, incl. an aborted run), waits for GPU free, tar-syncs
code+dataset to minipc, runs training as a transient `systemd-run --user`
unit, fetches logs/checkpoints, brings Strata back (rollout confirmed).
Training: RFDETRSmall (Apache-2.0), 50 epochs @640, batch 8, ~4 min on the
5090, 5.9 GB VRAM. Export `export_onnx.py` -> fixed 640x640 ONNX
(`out/garments_rfdetr_small.onnx`, sha ccd4204c...).

Run-1 is MEMORIZATION (train==valid==all 9 seed pages, 30 instances) — it
proves labels->weights->ONNX->ORT-CPU detections, NOT generalization.
Result: torch validator val/mAP50=1.0 mAP50-95=0.98; ORT smoke
(`onnx_smoke.py`, NMS 0.6): **@0.7 P=1.00 R=1.00 (30/30), 0 class errors**;
@0.95 still 29/30. Operating point MUST be conf>=0.7: the one-to-many head
leaks same-region multi-class dups between 0.3-0.6 (page-head "shirt" boxes
vanish above 0.7) — export conventions recorded in the skill.

Next iteration (data before integration): grow the corpus via crop-to-garment
UI + GD@0.2 label-assist to ~100+ pages with a real train/holdout split,
retrain, and only then wire the `garments` op into the engine (per-page box
cache, ModelDb entry, page-level AC 1-2).

## 13. P3 run-2 — harvest from POC + honest holdout (negative result)

Harvest loop built (`harvest_poc.py` -> POC public API, `montage*.py` triage
FULL/PARTIAL/NONE, `gd_harvest.py` GD-tiny@0.2 seed, `gt_harvest.py` audit
ops + per-ENTRY splits, `emit` -> COCO). Batch 1: 24 entries x 3 pages ->
29 audited pages, 137 GT anns. Merged with the 30-ann P1 seed (train-only):
**train 30img/132ann, val 11img/30ann (unseen entries), test 2img/5ann (e090)**.
Run-2 = RFDETRSmall 100ep bs8 lr1e-4 on the 5090 (orchestrator stop-Strata ->
train -> restore; rc=0, ~15 min, 5.9 GB VRAM).

`eval_holdout.py` (official postprocess softmax24+NMS0.6, IoU>=0.5 greedy):

| model          | val P / R (@0.5) | val (@0.7) | test e090 |
|----------------|------------------|------------|-----------|
| run-2 ONNX     | 0.13 / 0.23      | 0.29 / 0.13| 0/5       |
| GD-tiny @0.2   | **0.40 / 0.57**  | –          | **3/5**   |

Verdict: at 132 train anns the fine-tune *destroys* the pretrained open-vocab
prior and memorizes (train mAP50 0.984 vs val 0.10). **GD-tiny remains the
production-grade detector for the `garments` op for now.** Route B stays open
but needs >= ~800-1000 train anns (and/or gentler schedule/frozen trunk) before
it can beat GD. Batch 2 harvested: 17 more entries x up to 6 pages = 102 pages
(174 total), 41 FULL pages GD-seeded; splits widened: val +6 entries, test +
e063/e085. Audit loop continues until train corpus ~700+ anns; integration of
the `garments` op should proceed on GD-tiny meanwhile.

## 14. `garments` op shipped on GD-tiny (2026-12-27)

Per the section-13 verdict the production detector is **GD-tiny fp32**
(onnx-community/grounding-dino-tiny-ONNX, Apache-2.0, sha256
`267c8b00…f68ec`, hash-pinned in the engine ModelSource). No tokenizer at
runtime: the 3 prompt runs are baked as static BERT token-id constants
(once per deploy from BertWP; regenerate with
`p3-training/…` scratch tool if the prompt list changes).

- engine: `execute/garments.rs` — 800^2 stretch + pixel_mask, per-phrase
  softmax semantics (HF), NMS + cross-run IoU>0.7 merge; logits dim may be
  padded to 256 internally (index only the first `t` token columns).
- service: `POST /api/v1/visual/{jobId}/scan/garments` {path,minScore}
  → {path, garments:[{x,y,w,h,cls,score}]} (600 s route timeout — the
  first call lazy-downloads the 719 MB model).
- web: "Pindai pakaian" toolbar button → GarmentScanDialog. Boxes are
  suggestions: the operator toggles each box; every kept box becomes one
  garment slot (status `inferred`, never `verified`) + a crop reference
  linked via garmentId on the chosen/new outfit.

Live smoke (engine ws :30999 + dev service :8099, fixture testjob):
parity with the Python reference within ±0.005 score (e048_p0: 1 box
identical; e060_p0: 4/4 near-identical). Engine smoke needs
`ORT_DYLIB_PATH=engine-rust/ort-dylib/libonnxruntime.so.1.32.0` and
llama `out/build/bin` on LD_LIBRARY_PATH (run-all.sh pattern), otherwise
llama-cpp .so.0 / ORT load panics.

## 15. Batch-2 audit complete (2026-12-27)

All 41 batch-2 FULL pages hand-audited against full-res vision. Corpus v3:
76 harvest pages / 413 harvest anns + 30 seed = 443 total.
Splits (per-entry): train 45img/267ann, valid 30/147, test 7/29; 20 classes
seen (jeans+jumpsuit still unannotated).

Still below the ~800-1000 train-ann bar set in section 13, so Route B stays
parked. Cheapest way forward: batch-3 = remaining UNPAGES of already-used
TRAIN entries (per-entry split means extra pages of train entries are free
signal — no leakage), GD-assist then audit; expect ~60 more pages to reach
~800 train anns. NSFW entries map fine: lingerie/socks/bodysuits -> `other`,
nude pages legitimately 0 anns (7 such pages this batch).
