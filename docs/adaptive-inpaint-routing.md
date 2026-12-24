# Adaptive Inpainting Pipeline + Routing — Technical Proposal

Status: PROPOSAL (no code changed). Inspected at `a929c33` (branch `feat/ink-contrast`;
shipped foundation = tag `inpaint-fixes-2212` / main `0.5.8`). Implementation must start
from a NEW branch off `main` per standing rule.

All line numbers refer to `engine-rust/crates/runtimes/simple-runtime/src/` unless stated.

---

## 1. Executive summary

The requested "Adaptive Inpainting Pipeline" is **~60% already shipped** as an implicit
cascade inside `execute/inpainter.rs::run_inpainter`:

- Flat + smooth-gradient reconstruction without any model already exists
  (`execute/tiered_fill.rs`, Koharu parity: ring-sampled flat gate, per-channel
  plane-fit gate, TELEA fast-marching fill). A page whose every mask component is
  easy **never loads LaMa at all** (`run_inpainter` returns at `hard_count == 0`,
  inpainter.rs:84-86).
- Native-scale window planning around remaining components exists
  (`execute/windowed_inpaint.rs`, panel-clamped, ≤1024/512 sides, cost-gated).
- Edge/line-art preservation lives in the **mask** stage, not in reconstruction
  (Raw grow-3 masks, ink backstops, `Places` balloon/panel instance clipping,
  `painted` first-writer guard) — verified in `execute/mod.rs` and tiered_fill.
- Per-call VRAM release + chunk-hold + free-VRAM probing
  (`base-util/src/onnx.rs:46 gpu_total_mb, :118 gpu_free_mb`, fit heuristic
  budgeting 4× weights + 300 MB floor) already exist.

What is missing vs. the request:

1. A **named per-component routing decision** (today it's a linear cascade with two
   info-log lines; no "why", no per-region strategy label).
2. **Texture/patch-based tier** (PatchMatch class) — nothing exists (grep across
   engine + `~/Projects/koharu` for patchmatch: zero).
3. **Post-reconstruction quality evaluation + intelligent fallback/escalation**
   (the `flat_fill_residue` cell-fill worked on the old `feat/western-inpaint`
   branch but is not in the shipped tree; escalation between models never happens).
4. An **"auto" job mode** through service/web/desktop + **routing diagnostics**.
5. **Configurable thresholds** (today they are `const`s; some `SUIREN_*` env knobs
   exist: `SUIREN_TIERED`, `SUIREN_LAMA_CPU`, `SUIREN_LAMA_FILL`).

So the correct move is **promotion, not rewrite**: extract the implicit cascade into
an explicit, configurable router layer in the engine, keep every existing model
module untouched behind the current `interface_inpainter::Inpainter` trait, and add
evaluation + escalation around it. Manual model selection keeps working by becoming
a *ceiling* on the same ladder (which is exactly what today's behavior already is).

---

## 2. Current architecture (verified anchors)

### 2.1 Model layer (unchanged by this proposal)

- Trait: `crates/interface/inpainter/src/lib.rs` — `Inpainter: Model` with
  `inpaint(image, mask, options, img_processor) -> RawImage` and
  `release_weights()`. `remove_mask_area()` (TELEA pre-erase before LaMa) lives here.
- Implementations: `crates/modules/inpainter/{lama_aot,lama_large,lama_mpe,qwen_edit,flux2_klein,flux3_klein}`.
  All are thin ORT/sd.cpp wrappers that receive an already-cropped/prepared image;
  none does region classification.
- Registry: `setup/inpainter.rs` — eager registration into `HashMap<Inpainter, Box<dyn Inpainter>>`;
  weights themselves are lazy (`ModelWrap`), LaMa Large/MPE get CUDA-split providers
  unless `SUIREN_LAMA_CPU=1`.

### 2.2 Orchestrator = the integration point

`execute/inpainter.rs::run_inpainter()` (325 lines) is the **single entry behind all
four inpaint paths**:

| Path | Call site |
|---|---|
| folder job Pass C | `execute/mod.rs:871` (via `execute_post`), ws.rs:2694 chunk-hold |
| single page | same `execute_post` |
| editor per-stage inpaint | ws.rs:1743 (`stage_page`, `inpaint_model` override at ws.rs:1683) |
| editor brush/generative fill | ws.rs:854 (`run_inpaint_region`, model picker at ws.rs:832-850) |

Its current control flow (this IS the requested pipeline, implicit):

```
mask select (Mask/RefinedMask/Both)
 → Places (bubble+panel instance raster)            inpainter.rs:49-60
 → tiered_fill::plan_cleanup  (classify+reconstruct easy)  inpainter.rs:61-73
     per 8-connected component: ring sample (≤20k)
       Tier1 flat: per-channel median, dev gate (max16 | mean≤10 & max≤64) → paint median
       Tier2 plane: least-squares fit + residual gate (mean≤10, max≤64) → TELEA r=5
       >1MP components → straight to model
     ⇒ base image + `hard` mask; hard==0 ⇒ return, NO model call
 → windowed_inpaint::plan_windows (hard mask, ≤512/1024, panel-clamped)
     caps: ≤40 LaMa windows / ≤8 diffusion; sum_area ≤ 12× shrunk-page cost
     `painted` guard: each mask px repainted once; later windows see it as context
 → fallback: one ≤1024 page pass
 → composite: paste model px only under mask (+ whole-window for edit_windows)
 → release_weights() unless CHUNK_HOLD                            inpainter.rs:304-314
```

Settings today: `settings/inpainter.rs` — `Inpainter{LamaAot,LamaLarge(default),LamaMpe,QwenEdit,Flux2Klein,Flux3Klein}`, `InpainterSettings{inpainting_size=2048, mask, tiered_cleanup=true, windowed_inpaint=true, edit_windows=false, prompt, variant}`. Thresholds are module `const`s in tiered_fill.rs (RING_DILATION 5, FLAT_MAX_DEV 16, …).

### 2.3 What already covers the request items

| Request | Present today | Where |
|---|---|---|
| 1. Flat background reconstruction | ✅ median-fill tier | tiered_fill.rs Tier1 (`fill_component`) |
| 2. Gradient reconstruction | ✅ plane-fit gate + TELEA fill | tiered_fill.rs Tier2 |
| 3. PatchMatch / texture | ❌ none | — |
| 4. AI inpainting (LaMa L + Qwen fallback) | ✅ both, but chosen only by user setting | setup/inpainter.rs, build_settings ws.rs:2129-2145 |
| 5. Edge preservation | ✅ mask-stage (Raw grow-3, ink backstop, Places, painted guard) — NOT reconstruction-side | execute/mod.rs mask surgery, windowed_inpaint.rs |
| 6. Residual artifact refinement | ❌ shipped tree (flat-fill-cells existed on retired branch, default-off; "LaMa re-run on residue = byte-identical no-op" rule proven) | skill refs western-inpaint.md |
| Adaptive routing | ⚠️ implicit linear cascade, no labels/why | run_inpainter |
| Intelligent fallback | ❌ | — |
| VRAM-aware selection | ✅ primitives: gpu_total_mb/gpu_free_mb/fit heuristic, small_gpu() keep-warm policy | base-util/src/onnx.rs:46,59,118 |
| Avoid multi-model residency | ✅ release_weights rule + CHUNK_HOLD | inpainter.rs:13-24, 304-324 |

### 2.4 Wiring surfaces (for the new "auto" mode)

- `ws.rs::build_settings` (2016): maps `inpainter` string → settings; note it
  already couples model choice to policy (`tiered_cleanup: !is_diff`,
  `windowed_inpaint: !is_diff`).
- service-rust `src/handlers.rs`: allowlist filter at lines 441/644/808
  (`lama|lama_large|lama_mpe|diffusion*`), retry passthrough table line 1708,
  cmd injection line 1957; `preload_inpainter` route line 393.
- web: `src/lib/pipeline.ts` (default `inpainter: 'lama_large'`),
  `SettingsDialog.tsx:256-259` picker (`lama|lama_large|diffusion|diffusion_uncensored`),
  `PageEditor.tsx` fill model picker. Desktop app serves the **web static export**
  (desktop/ has no own UI dir) → web changes cover desktop.

---

## 3. Proposed architecture

### 3.1 Layering — router separate from strategies

New module `execute/route/` in simple-runtime. `run_inpainter` becomes a thin
sequencer; model crates stay untouched.

```
run_inpainter(img, mask, cfg, places)
  1. Classify     route/classify.rs   components + per-region features (pure CV, CPU)
  2. Select       route/selector.rs   feature vector → StrategyId + "why" (config-driven)
  3. Reconstruct  route/strategies/*  grouped per strategy (one model pass per group,
                                      never one call per region)
  4. Evaluate     route/evaluate.rs   seam + residue score per region (CPU)
  5. Fallback     selector ladder     escalate failed regions to next strategy
                                      (localized windows only)
  6. Composite    existing masked paste + painted guard (unchanged)
```

### 3.2 Strategy interface (one consistent shape)

```rust
// execute/route/mod.rs
pub enum StrategyId { Paper, Gradient, Texture, Lama, Diffusion }

pub struct Cost { cpu_ms_per_mp: u32, model_mb: u32, is_gpu: bool }

pub struct Region {
    pub id: usize,                 // component id
    pub bbox: (i64, i64, i64, i64),
    pub px: usize,
    pub features: RegionFeatures,  // filled by classify
    pub strategy: StrategyId,      // filled by selector
    pub why: String,               // human-readable, per region
    pub attempts: Vec<(StrategyId, f64 /*score*/, u128 /*ms*/)>,
}

/// CPU strategies: whole-group, synchronous, no model.
pub trait LocalStrategy {
    fn id(&self) -> StrategyId;
    fn cost(&self) -> Cost;
    fn run(&self, base: &mut RawImage, hard: &mut Mask, regions: &[&Region], cfg: &RouterConfig);
}

/// GPU strategies: reuse the EXISTING window planner + Inpainter trait.
pub trait ModelStrategy {
    fn id(&self) -> StrategyId;
    fn cost(&self) -> Cost;
    fn budget_ok(&self, free_vram_mb: u64, cfg: &RouterConfig) -> bool;
    async fn run(&self, models: &Models, base: &mut RawImage,
                 regions: &[&Region], ctx: &mut PaintCtx, cfg: &RouterConfig) -> Result<()>;
}
```

`Lama` strategy = today's `plan_windows` loop extracted verbatim (group = all regions
routed to Lama; window plan computed on the group's sub-mask). `Diffusion` strategy =
same loop with the diffusion branch + caps. Grouping by strategy is what keeps GPU
cost flat: routing never turns one page pass into N model calls.

### 3.3 Region features (cheap CV, no LLM, no extra model)

`classify.rs` = today's component walk + ring sampling (plan_cleanup, kept verbatim)
**extended** with, per region (all bounded, ≤20k ring samples, already the pattern):

- `flat_dev` — existing per-channel median deviation stats.
- `plane_resid` — existing least-squares residuals.
- `texture_energy` — mean |Sobel| (opencv imgproc, already a dependency) over ring
  samples + color-histogram entropy of the ring.
- `edge_density` — fraction of ring/interior samples with gradient above a floor
  (line-art proximity proxy).
- `patch_support` — fraction of sampled 8×8 interior patches with a near-duplicate
  elsewhere in the ring annulus, via hashed color-bucket signatures (O(samples),
  no NNF needed for the *classifier*; the real PatchMatch tier, if it ships, builds
  a proper NNF itself).
- `size_px`, aspect, `container` (bubble/panel from `Places`, already exists).

Classification cost budget: < 0.5 s/page at 2 MP — plan_cleanup already does a
strictly larger job (component labels + ring sort + plane fit) and runs today on
every page.

### 3.4 Routing policy (config, not hardcoded)

```rust
pub struct RouterConfig {           // defaults = today's consts
    // gates (same values as today ⇒ byte-identical Phase 1)
    pub ring_dilation: i64,           // 5
    pub flat_mean_dev: f64,           // 10
    pub flat_max_dev: i64,            // 16 (strict arm) / flat_hard_max: 64
    pub plane_mean_dev: f64,          // 10 / plane_hard_max: 64
    pub max_component_px: usize,      // 1_000_000
    // texture tier (Phase 4, default OFF until measured)
    pub texture_enabled: bool,
    pub texture_min_energy: f64,
    pub patch_support_min: f64,
    // ceiling + escalation
    pub ceiling: StrategyCeiling,     // Paper|Gradient|Texture|Lama|Diffusion
    pub escalate: bool,               // default true under ceiling
    pub escalate_diffusion: bool,     // default FALSE (cost/VRAM reality, §6)
    pub diffusion_free_vram_mb: u64,  // gate via base_util::gpu_free_mb()
    pub diffusion_max_windows: usize, // 8 (today's cap)
    // evaluation
    pub seam_residual_max: f64,
    pub residue_flatfill: bool,       // localized cell-fill refinement (Phase 3)
}
```

Initial selection table (the requested table, expressed as code order):

```
flat gate pass            → Paper
plane gate pass           → Gradient (TELEA)
texture gate pass*        → Texture           (*Phase 4, default off)
component > max px        → Lama (never Paper)
else                      → Lama (windowed group, ≤512/1024 windows — model scale
                           rules from the 2212 white-patch incident stay intact)
post-Lama eval fail + escalate_diffusion + vram gate → Diffusion (localized windows)
```

**Manual mode semantics (preserves every existing option):** the `Inpainter` enum
value the user picks becomes the **ceiling**: `lama` ⇒ ceiling Lama(AOT), `lama_large`
⇒ ceiling Lama(Large), `diffusion` ⇒ ceiling Diffusion AND floor Diffusion for
non-trivial regions (today's `tiered_cleanup: !is_diff` semantics — user explicitly
opted into the generative model, never silently bypass it). `auto` (new) ⇒ full
ladder. This makes manual and auto one mechanism, matches 100% of shipped behavior
for every existing pick, and gives the user the requested override for free: picking
a model overrides the router; picking `auto` doesn't take away the editor's per-fill
model picker (that path stays bypass-everything for painted strokes, ws.rs:826-830).

`Settings::inpainter::Inpainter` gains `Auto`; every `match` in build_settings,
stage cfg (ws.rs:1683-1714), and the editor mapping (ws.rs:834-841) maps `"auto"`.

### 3.5 Quality evaluation + fallback rules

`evaluate.rs`, per region after reconstruction (CPU, bounded samples):

1. **Seam continuity**: ring stats recomputed on the *reconstructed* image; residual
   of the same flat/plane model. A good fill keeps the ring→interior gradient
   continuous. Reuse of the exact classifier gates ⇒ no new math.
2. **Residue inside region**: dominant-color deviation count per 64 px local cell
   (the proven western rule — **per local cell, never per merged component**, the
   per-component guard is structurally dead there).
3. Fallback ladder rules:
   - Paper/Gradient fail + residue is flat-localized → **flat cell-fill refinement**
     (paint only ≥60%-single-color cells with the cell's own mean, edge-guarded:
     skip pixels with strong local gradient in the pass-1 output). No model.
   - Texture/Lama fail → escalate to next model **with a different context shape**:
     widen that component's window (context changes), never re-run identical input —
     proven rule: LaMa deterministic re-run = byte-identical no-op.
   - Lama fail + `escalate_diffusion` + `gpu_free_mb() ≥ diffusion_free_vram_mb`
     (≈7 GB for QwenEdit on the 8 GB card) → Diffusion on that component's window
     only (existing `edit_windows` machinery is exactly this shape).
   - Diffusion setup failure (weights not downloaded — known Pass C pitfall) →
     keep best prior result, record `diffusion_skipped: setup` in the report; never
     fail the page.
   - Per page: at most `max_escalations` (default 2) model-switch round-trips, so
     a pathological page can't spiral; the rest are reported unresolved.

### 3.6 VRAM policy (no new mechanism, reuse + one table)

- Static cost table per strategy (model_mb: AOT ~23 MB weights / Large ~207 MB
  (ORT session arena ≈ 2 GB live), QwenEdit ~6.5 GB sd.cpp context, FLUX ~5–7 GB —
  from measured notes; keep in RouterConfig so cards can tune).
- Decision-time check with existing `gpu_free_mb()` + the existing fit heuristic
  (4× weights + 300 MB floor) — same function the OCR pool gating uses.
- The keep-warm/truce dance at ws.rs:1717-1741 stays exactly where it is (it is
  stage-level, not region-level). CHUNK_HOLD stays: if any region escalates to
  Diffusion mid-chunk, the context opens and releases at chunk end as today.
  **Constraint for the design: at most one GPU inpaint model resident at a time** —
  ladder runs Lama group fully (then `release_weights()` unless CHUNK_HOLD) before
  any Diffusion escalation. Diffusion never coexists with a TRT detector on small
  cards ⇒ reuse the existing detector/OCR unload branch (ws.rs:1724-1741 `big`
  match just needs to include the auto-escalated case: expose `route_escalated_big`
  or move that unload decision *after* classification, inside the stage path).
- LLM usage in classification: **zero** (pure CV). LLM translator untouched.

### 3.7 Diagnostics

- `RouteReport` per page:
  - strategy histogram (regions per strategy), escalation chains
  - per region: bbox, features, `why` (e.g. `"plane gate mean=4.2 max=11 ⇒ Gradient"`),
    attempts with score + ms
  - wall time per phase (classify/reconstruct/evaluate/escalate), free-VRAM snapshot
    at decision time, model calls count, window count/area (already logged today)
  - written to `results/<job>/routes/<page>.json` + journal line
    `Route: paper=12 gradient=5 lama=8(2win) diff=0 eval_fail=1 esc=1 t=2.4s` +
    WS event `inpaint_route` (fan-out via EVENTS, ws.rs already multi-sink).
- Web: job page shows the journal summary line (stage progress already surfaces
  `currentStage`); PageEditor route overlay (boxes colored by strategy from the
  routes JSON) = Phase 5, optional.

---

## 4. PatchMatch evaluation (requirement: no dependency without measured benefit)

- **opencv 0.102 (already a dependency)** `photo` module binds only Telea/NS
  (docs.rs verified). BUT `xphoto::inpaint` exists with `INPAINT_FSR_BEST`/`INPAINT_FSR_FAST`
  (Fast Surface Reconstruction — a genuine large-patch inpainting algorithm) and
  `INPAINT_SHIFTMAP`. Adding opencv feature `xphoto` = **no new crate**, but: needs
  opencv contrib compiled in (build-time cost; Windows CI has an OpenCV version pin —
  skill native-desktop.md), FSR_BEST is CPU-slow on 8 GB boxes, xphoto inpaint on 3-ch
  images is known to be temperamental. Verdict: cheap to *spike*, do not pre-commit.
- **crates.io** has `rust_motion_inpaint` (Wexler multiscale + PatchMatch NNF, from
  search hit; maturity/unmaintained-status unverified) and `patch-match` (NNF only,
  built for stereo). Verdict: evaluate the algorithm, not the crate; a Criminisi /
  Wexler-lite NNF over a bounded ring annulus is ~300-500 lines of ndarray Rust in
  the engine's own style (no new deps, testable like tiered_fill) if a spike proves
  the tier fires on real pages.
- **Decision gate (Phase 4)**: build a classifier-only `patch_support` feature first
  (Phase 1), measure how many real components land in "textured + repetitive"
  (expect: speedlines, screentone fields, fabric). If the population is < ~1 region
  per 5 pages, ship the classifier slot and defer the reconstructor — LaMa already
  handles most of that population acceptably today.

---

## 5. What must NOT change (regression guards)

1. **Mask geometry is untouched**: router consumes the already-refined mask
   (`FitText→Raw` + grow-3 for RfDetr, ink backstop `a929c33`, stroke clearance).
   "Mask width is physics" — any leakage of routing into mask surgery is banned.
2. Model-scale rules inside `Lama` strategy stay: windows ≤512 (Large/MPE trained
   scale), page pass ≤1024, window caps/cost gates (the 2212 white-patch and
   mega-window regressions).
3. `tiered_cleanup: false` for editor painted strokes and explicit diffusion picks
   (deliberate user intent — never paper-fill a user's brush).
4. VRAM rules: `release_weights()` per call, CHUNK_HOLD at chunk end, diffusion
   variant lock (first diffusion call in-process decides weights — auto mode picks
   exactly one variant, default `qwen_edit` turbo).
5. `dilate/mask` value convention: consumers test `>=127`; any new mask helper must
   unit-test with that convention (the 255-vs-1 incident).
6. Existing env kill switches keep working (`SUIREN_TIERED=0` ⇒ ceiling Lama, etc.)
   — map them onto RouterConfig so there is one knob system, not two.

---

## 6. Cost/quality reality table (RTX 5060 8 GB box, measured/prior runs)

| Strategy | Cost (measured) | VRAM | Use when |
|---|---|---|---|
| Paper | ~0 ms, CPU | 0 | flat gate passes (today: most balloon interiors) |
| Gradient/TELEA | <1 s/page CPU | 0 | plane gate passes |
| Texture (FSR/PatchMatch) | TBD Phase 4 spike | 0 | repetitive texture, gated |
| LaMa AOT | ~2.1 s whole page GPU | ~0.5 GB session | busy art, default |
| LaMa Large | 3.7 s/page CUDA-split (7.9 CPU-only); FFT Memcpy caveat | ~2 GB | quality pick (current default) |
| Qwen Edit | ~32 s/page warm, ~11 GB download once | ~6.5 GB ctx | escalation only; free-VRAM gated |
| FLUX.2/3 | minutes/window | 5–7 GB | editor-only, unchanged |

Auto-mode expected win (target acceptance): same-or-better resid_metric score,
**LaMa window-px strictly lower** than the `lama_large` manual baseline on the A/B
corpus (flat/gradient regions already skip the model today ⇒ the win comes from the
evaluation tier skipping *successful* regions' rework and from escalation
replacing whole-page diffusion jobs).

---

## 7. Implementation plan

**Phase 3 — evaluator + local escalation: DONE 2026-12-23 (`feat/inpaint-router` @ b9b7602).**
`route/evaluator.rs` measures every painted hard component: Sobel-lite edge energy +
luminance deviation vs a background ring whose first 3px are excluded (the blob's own
rim gradient otherwise dominates both sides and neuters the ratio — the key metric fix,
found because flat-plate units refused to condemn). Condemn = edge_r>2.5 AND dev_r>2.6
AND (edge_mean>=25 OR dev_mean>=80); floors calibrated on run6/run8 probe numbers
(real ghost: edge 38/dev 124; invisible p33 smudge: 11/9; west noise dev_r<2.6).
Escalation ladder per condemned component: model re-run on the crop with hole dilated
2px (input differs ⇒ output differs; painting stays strictly under the ORIGINAL
component mask) → Telea on that component alone. Budget: total failed area <= 8% of
page, else skip+report. `RouteConfig::for_auto()` = count cap 150 (area budget 12x
unchanged; p33 243-window/62MP fan-out still correctly rejected to page pass) +
evaluate=true; manual keeps default (40, off) and md5-matches the gate (run6).
Measured auto runs: p01/p12/p33 byte-exact vs gate, p20 windows (70/11.5MP), west
windows (94/19.5MP) 10 condemned -> 10 resolved, manhattan 3/36 -> 2 resolved, ghost
[510,372] on maroon gradient unresolved by both tiers = P4 texture-tier candidate.
changed_outside=0 on all pages (run9). Vision montage p0-baseline/p3_review_montage.png:
chibi-face color smudge + ghost line removed, no regressions. Python mirror of the
metric for calibration: p0-baseline/eval_probe.py (Rust unit probe: EVAL_PROBE_DIR=...
cargo test --release eval_probe_corpus -- --ignored --nocapture).

**Phase 5 — UX: DONE 2026-12-23 (`feat/inpaint-router`).**
Route overlay in PageEditor: toolbar toggle draws every escalation attempt from the
engine's per-page route report (amber = lama_dilated retry, orange = Telea fill, red
dashed = still unresolved, each labeled with its action); a corner chip summarizes
requested→resolved model, path, tier counts and evaluation counts. Clicking a box opens
a details panel (pre/post evaluator stats, ms) with a per-region model re-pick that
POSTs the existing /inpaint endpoint with a mask of EXACTLY the region rect (no dilation;
manual always wins). Plumbing: folder jobs now persist `translated/routes/<page>.json`
(execute_post `route_out` seam — the ws stage path also writes routes/<page>.json and
emits a `route_report` ws event); service passthrough GET
`/v1/translations/batch/{job}/routes/{page}` (candidates: translated/routes then routes,
mirroring page_background). Settings → Pipeline: collapsible "Advanced routing" card
(Koharu-style per-stage card, shown only when inpainter=auto, read-only policy text —
no editable knobs, thresholds stay engine-side). Also fixed: web upload dropped
`inpainter=auto` from the multipart form (auto silently became default lama).
Verified E2E on a live batch job (jp_manhattan, inpainter=auto): report served with
36 checked / 3 failed / 2 resolved / 2 telea incl. the known ghost region
[510,372,553,432] `telea→unresolved`; overlay boxes + labels render in-browser;
re-inpaint of the ghost region round-tripped (background rewritten). Screenshotted.

**Phase 4 — texture spike: FAILED THE GATE, reconstructor NOT promoted (2026-12-23).**
Code: `route/texture.rs` behind cargo feature `texture-spike` (opencv/xphoto — contrib;
system OpenCV 5 has libopencv_xphoto, bindings regenerate fine; shipped builds unaffected,
15/15 tests still pass without the feature). `RouteConfig.texture_mode` (0=off default)
selected ONLY via env `SUIREN_TEXTURE=shiftmap|fsr_best|fsr_fast|patch` in auto — single
variable A/B: the texture reconstructor REPLACES the lama_dilated rung for condemned
regions; paste-back still strictly under the original mask.
A/B on the corpus (runs p4_shiftmap/p4_fsr_best/p4_patch vs run9, debug dirs
`p0-baseline/debug_p4_fsr|debug_p4_patch`, grade: `p0-baseline/grade_p4.py`):
- shiftmap: process ABORT (C++ vector assert in xphoto shift-map on a 43x60 hole; known
  large-region algorithm). Guard added (refuses holes < 96px bbox / < 4000 px). FAILED.
- fsr_best: smears like Telea, up to 18s/region ([108,796] 147x114), failed to fill the
  manhattan ghost (None -> Telea, ghost still unresolved). FAILED.
- patch (in-house guided 1/4-scale matching + full-res copy): ~0 ms, all 36/3 manhattan
  + 53/53 west condemned regions "resolved" numerically, ghost dark 607->134,
  changed_outside=0, p01/p12/p20/p33 byte-identical. BUT vision grading at page scale
  (p0-baseline/p4_review_montage_1x.png): usable in 3/7 sampled regions, REJECTED in 4/7
  — staircase edges on gradient/flat fills, streaky smudge on the chibi face, color-bleed
  line artifacts, sawtooth bite on high-contrast outlines. Not visually better than the
  LaMa rung it replaces. FAILED.
Evaluator lesson (feeds back into P3 metric design): patch-synthesis fills score
dev_r<1 / edge_r up to 25 — the ring-relative metric cannot see patch artifacts; any
future texture tier needs its own visual acceptance gate, not just the evaluator.
Decision per pre-registered rule ("default stays OFF unless it beats LaMa windows at
equal or lower cost"): classifier + attempts-diagram machinery stays; reconstructors stay
compiled-out (feature + env both required). No new runtime dependency enters. This closes
the texture-tier question for v1; a real texture model (not CV) would be a separate spike.

**Phase 2 — auto mode + diagnostics: DONE 2026-12-23 (`feat/inpaint-router` @ 97735b7).**
`Inpainter::Auto` end-to-end (service allowlist, ws mappings, web dropdown labeled
experimental, engine `resolve_model` = LaMa Large P2 policy). Every call returns a
`RouteReport` (requested/resolved model, tier counts, path, window plan, why[]) →
`<debug>/6_route.json` + one `Route:` INFO line. Identity re-proven: run4 manual and
run5 auto both md5-match the P0 gate; 9/9 unit tests; web tsc clean. Default stays
lama_large until P3 evaluation.

**Phase 1 — router split: DONE 2026-12-23 (`feat/inpaint-router` @ 38da954).**
`execute/route/` = `RouteConfig` (thresholds: caps 40/8, factor 12.0, window cap
512, page cap 1024 — defaults = shipped constants) + `selector` (pure decisions,
8 unit tests incl. p12 window-pass and the >40 cliff pinned) + `strategies`
(`run_windowed`/`run_page_pass`, bodies moved verbatim). `run_inpainter` is now
classify → decide → reconstruct. **Identity gate PASS: all 5 processed corpus
pages md5-identical to P0 (run3 artifacts `p0-baseline/debug_run3/`), journal
decisions 1:1, VRAM peak 6476 MiB unchanged.**

**Phase 0 — baseline harness: DONE 2026-12-23.** Artifacts + measured table:
`p0-baseline/BASELINE.md` (6-page corpus: 5 JP manga incl. textless passthrough +
western p06; identity md5 set captured; VRAM peak 6476 MiB = translator window;
inpaint wall 0.5–4.2 s/page LamaLarge). Key finding: **4/5 pages flip to the shrunk
page pass because hard components exceed the `windows.len()<=40` cap** (73/270/94
left) — the router must replace that count gate with merge-aware clustering, which
is now a Phase-1 requirement. Harness + pitfalls recorded in skill ref
`adaptive-inpaint-routing.md`.

**Phase 0 — baseline harness (0.5 day).** Replay the proven A/B corpus
(tier_parity scratch + one manga volume + one Western sample) with the current
binary; record per page: wall time, `Tiered cleanup:`/`Windowed inpaint:` journal
counts, resid_metric scores, `backgrounds` md5s, `gpu_burst_sampler.sh` VRAM
timeline. Tools already exist: `scripts/inpaint_ws_bench.py`, `resid_metric.py`,
`stage_pass_batch.sh`, `bubble_resid_forensic.py`. Acceptance: baseline table +
md5 set.

**Phase 1 — refactor to explicit router, zero behavior change (1–2 days).**
New `execute/route/`: move plan_cleanup → `strategies/{paper,gradient}.rs` behind
`LocalStrategy`, move the window/page-pass loops into `Lama`/`Diffusion`
`ModelStrategy`, selector reproduces today's decision with RouterConfig defaults
= today's consts. Acceptance: **md5-identical backgrounds** on the whole corpus;
`cargo test` units from tiered_fill move with the code; unit tests for selector
(each gate boundary). New branch off `main`.

**Phase 2 — auto mode end-to-end + diagnostics (1–2 days).**
`Inpainter::Auto` + `ceiling` semantics in ws.rs build_settings / stage cfg /
editor mapping; RouteReport artifact + journal line + `inpaint_route` event;
service-rust allowlist `+ "auto"` (4 sites) and passthrough table; web
pipeline.ts default `auto` (keep all manual choices, labeled; i18n id/en);
desktop = static web export ⇒ free. Acceptance: job submitted with
`inpainter=auto` produces routes JSON per page; manual picks byte-identical to
Phase 1 (regression run).

**Phase 3 — evaluation + fallback (2–3 days).** Seam/residue evaluator, flat
cell-fill refinement (port western rule + edge guard, per-local-cell guard only),
escalation ladder (context must change; ≤2 escalations/page; diffusion off by
default, config/env `escalate_diffusion` to enable, VRAM-gated). Acceptance:
A/B vs Phase 0 on corpus — no page worse on resid_metric + vision grading
(inpaint_grade recipe), ghost_in counts not regressed; escalation fires ≥1x
on the seeded hard pages; zero duplicate-model-runs detected (attempts table).

**Phase 4 — texture tier evaluation, not commitment (2 days spike).**
Spike A: opencv `xphoto` FSR behind feature flag (watch CI OpenCV pin).
Spike B: in-house ring-annulus PatchMatch-lite on regions flagged by
`patch_support` in Phase 1. Decide with numbers (quality score delta, ms/region,
population frequency). Default stays OFF unless it beats LaMa windows at equal
or lower cost. This is where a new dependency could enter — only with the
spike's data.

**Phase 5 — UX (optional, after measurement).** Route overlay in PageEditor,
per-region manual re-pick (re-inpaint one region via existing `inpaint_region`
with the user's model), RouterConfig surfaced in Settings → Pipeline as a
collapsible "Advanced routing" card (Koharu-style per-stage cards convention —
never main-form dropdowns).

Total core work ≈ 1.5–2 weeks including A/B loops, no model-crate changes,
no new runtime dependency through Phase 3.

---

## 8. Risks

| Risk | Mitigation |
|---|---|
| Refactor drift silently changes pixels | Phase 1 md5-identity gate on full corpus |
| Diffusion escalation cost/VRAM blowup on 8 GB | escalate_diffusion default OFF, free-VRAM gate, ≤8 windows, setup-failure degradation |
| Evaluator false-positives cause useless churn | max_escalations cap; evaluator gates reuse the same thresholds that already bound the fill tiers |
| opencv feature creep (contrib, CI pin) | Phase 4 gate; spikes behind cargo features |
| Two knob systems (env vs config) drift | map SUIREN_* onto RouterConfig in Phase 1 |
| stage/editor path diverges from pipeline (the 2212 "cascade off" incident) | one run_inpainter for all 4 paths (already true) — keep it; editor grep `Tiered cleanup:` diagnostic convention still valid |
| Variant lock with escalation (first diffusion call wins) | auto mode fixes one diffusion variant per process (turbo), documented |

---

## 9. Open decisions (need owner input before Phase 3)

1. Should `escalate_diffusion` default ON in auto mode, or require explicit opt-in?
   (Recommendation: opt-in via Settings checkbox — the 32 s/page + 11 GB download +
   variant-lock costs are user-visible.)
2. Web default switch: flip `pipeline.ts` default from `lama_large` to `auto`
   now, or keep `lama_large` default for one release? (Recommendation: default
   `auto` in dev builds, one release of manual default for the shipped AppImage.)
3. Texture tier: if both spikes lose to LaMa windows, keep the classifier slot
   (for future PatchMatch work) or drop it? (Recommendation: keep the feature,
   drop the reconstructor — it costs one bounded CV pass.)
