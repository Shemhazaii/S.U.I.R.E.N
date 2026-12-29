# Project Visual Reference Library + FLUX.2 Klein Coloring

Feature: project-level references, character/outfit color profiles, and a
FLUX.2-klein-base-9B + `mngclranm` reference-LoRA coloring workspace.
Branch `feat/color-reference-library` (base: `feat/page-coloring`).

## Fixed model — never replaced

- Base: `black-forest-labs/FLUX.2-klein-base-9B`, GGUF
  `unsloth/FLUX.2-klein-base-9B-GGUF@62ede6c5` → `flux-2-klein-base-9b-Q4_K_M.gguf`.
- LoRA: `thedeoxen/FLUX.2-klein-9B-manga-colorization-by-reference-LORA@f12718f0`
  → `manga_colorization.safetensors` (165,704,456 B,
  sha256 1206d0e28425e7a5323231e6501a65f5b64dcf7b1108e0749e8cb9f40e1c7ff8),
  trigger `mngclranm`, weight default 1.0 (supported 0.8–1.0).
- Runtime: the existing sd.cpp stack (`suiren-diffusion` + pinned
  `libstable-diffusion.so`), same quantization/offload as the flux2_klein
  inpainter (Q4_K_M weights, `int8(true)`, CUDA0). TE `Qwen3-8B-Q4_K_M`,
  VAE `flux2-vae.safetensors`. Weight dir shared with the inpainter
  (`models/inpainter/flux2_klein/`) — ModelDb keys on (kind,name), the new
  crate declares the same pair so nothing re-downloads.
- Accepted baseline recipe (bench V6, `~/Projects/colorize-bench/fluxlora`):
  per-panel crops (panel box inset 6, snapped to 16), prompt `mngclranm`
  (+ profile clause), steps 20, cfg 5.0, LoRA @1.0, fit_to_page
  (Farneback) back to the crop, composite strictly inside eroded panel
  interiors, cross-panel identity via CHAIN REF (anchor panel colored from
  the project reference; later panels take the anchor's render as their
  reference). No color post-processing, no ink restore over the base-9B
  render (lettering only when the source is lettered).
- The LoRA consumes exactly TWO images: target + ONE composed reference
  board. Multi-reference jobs are composed into one board first; we never
  claim the model read N separate images.

## Storage (no new infrastructure)

File-based like `jobs.json`. New tree `<storage>/visual/<jobId>/`:

```
library.json     refs: id, category (character|outfit|color|style|background|page),
                 path, sourceRefId+sourceRect (crop lineage, source never mutated),
                 characterId, outfitId, notes, createdAt, palette [{hex,share}]
characters.json  id, name, notes, refs[], attributes {key: {status: verified|
                 inferred|unknown, hex, sourceRefId, confidence, confirmed,
                 updatedAt}}, conflicts[]
outfits.json     id, characterId, name, garments [{name, hex, status,
                 sourceRefId, notes}], refs[], sceneNotes
canonical.json   versions [{version, characterId, refId, builtFrom[], createdAt}]
images/          one binary per reference; crops are new files + lineage
colorjobs.json   full job metadata (targets, chars, outfits, refs, canonical
                 version, composed ref, prompt, loraWeight, steps, cfg, seed,
                 colorLock, chainRef, mode, outputs[], accepted, timings)
colorout/        generations — originals/backgrounds are NEVER overwritten
```

Accept copies a generation onto `results/<jobId>/backgrounds/<page>.png`
after backing the previous background up to `colorout/pre-<page>.png`;
the scan itself always survives in `originals/`.

## Engine (simple-runtime)

- `Colorizer::Flux2Klein` settings variant + `ColorizeOptions`-adjacent
  flux options (lora_weight, steps, cfg, seed) — the existing
  `interface_colorizer::Colorizer` gains `colorize_with_reference`
  (default = plain colorize, so manga-light is untouched).
- New crate `crates/modules/colorizer/flux2-klein`: sd.cpp context
  (base model + color LoRA keys in the shared model dir), one context at a
  time, released per call like every other diffusion module.
- WS `colorize_page` extended: `colorizer: "flux2_klein"`,
  `reference_paths`, `prompt`, `lora_weight`, `steps`, `cfg`, `seed`,
  `out` (separate output path), `panels` (per-panel mode via the rfdetr
  panel_instances masks already shipped for the Places cascade),
  `chain_ref`. manga-light path stays reachable at the API/WS level; the
  editor's in-place "Colorize page" quick action was dropped (2026-12-29) so
  colouring has exactly one entry point in the UI.
- WS `ref_tool`: ops `crop` (materialize a stored rect), `palette`
  (k-means hex clusters, same algorithm as the colorizer harmonizer),
  `compose` (reference board: item crops laid out on a canvas with hex
  swatch strips). Binary ops live engine-side; metadata lives service-side.

## Service

`visual.rs` (store, ids, conflict detection, prompt builder) +
`visual_handlers.rs` + routes under
`/api/v1/visual/{jobId}/…`: library get/put, refs upload/list/update/delete/crop,
characters + outfits CRUD with verified/inferred/unknown transitions that
NEVER auto-escalate inferred→verified, canonical build, colorjobs
generate/accept/reject/regenerate + job metadata for reproducibility.
Prompt builder is deterministic and data-driven; unknown attributes are
never emitted as facts; color-lock adds the base-color clause.

## Web

Project screen gains tabs (Editor | Referensi | Coloring).
Shipped shape (2026-12-29): ONE experimental entry point in the editor
toolbar ("Ruang Kerja Eksperimental") opens a full-screen workspace whose
header carries one title + one EXPERIMENTAL badge and three tabs —
Referensi Proyek / Karakter & Outfit / Ruang Pewarnaan. The last-used tab is
remembered (`suiren.visual.tab`), and the Settings switch hides the whole
workspace, not just the colouring tab.
`VisualLibrary` (gallery, category filters, crop tool, character manager
with swatch+status editor, outfit editor with per-garment HEX),
`ColorWorkspace` (target preview, resolved characters/outfits, reference
selection + board preview, prompt editor, LoRA weight/seed/panels/color-
lock controls, generate/regenerate, original-vs-output compare,
accept/reject). Theme tokens only; no visible scrollbars (global rule).

## Deliberate limits (honest state)

- Character auto-detection is not solved by anything in this stack;
  extraction is manual crop + palette analysis (per spec, manual always
  available). No VLM in the offline stack, so attribute guessing is
  palette-based and lands as `inferred`, never `verified`.
- FLUX coloring is minutes/page (per-panel generations) — manga-light
  stays the 1 s/page default pipeline stage; the workspace is the quality path.
- Verified colors are never silently overwritten; conflicts are recorded
  for the user to resolve.
