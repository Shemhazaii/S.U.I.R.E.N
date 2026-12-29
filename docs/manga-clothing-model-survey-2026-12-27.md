# Manga clothing detection / segmentation / attribute models for a Rust ONNX+GGUF stack — cited survey (Dec 2026)

Constraints assumed: ONNX-Runtime (CPU/CUDA/TensorRT), llama.cpp GGUF, stable-diffusion.cpp; no PyTorch/ComfyUI at runtime. Primary GPU 8 GB RTX 5060 (sm_120 Blackwell — needs ORT CUDA ≥12.8 builds; deployment note, not a model constraint). All file sizes below were read live from the HuggingFace API; VRAM figures are labeled *(est.)* and derived from artifact size ×1.5–2 activation overhead.

---

## 1. Open-vocabulary clothing detection + segmentation

**YOLO-World / YOLOE.** Ultralytics ships YOLOE, which "detects and segments any object class from a text prompt … with no retraining"; the library and its models are AGPL-3.0 (separate commercial Enterprise license exists)[1][2]. Community ONNX artifacts are ready: `Younicorn/yolo-world-{s,m,l,x}-ONNX` (YOLO-World-L: 188 MB fp32, 94.5 MB fp16; AGPL)[50] and `Younicorn/yoloe-26l-seg-ONNX` (114 MB fp32, 58.3 MB fp16; AGPL)[49]. Static-ONNX export with text prompts *baked in as constant class embeddings* is demonstrated by an independent exporter ("Static ONNX export of YOLOE (text prompt; segmentation, or detection only) … without the ultralytics package")[48]. VRAM: ~0.5–1 GB *(est.)* even at 1024 px — trivial for the 5060. **Rust/ONNX: very realistic** (plain detect/mask tensors + NMS glue). **License flag:** AGPL-3.0 — for the GPL S.U.I.R.E.N repo this cannot be absorbed; run as an isolated sidecar process or buy Ultralytics Enterprise.

**GroundingDINO + SAM.** ONNX export paths exist and are battle-tested: ZHEQIUSHUI's simplified export[6], hpc203's GroundingDINO-onnxrun ships C++ ONNX-Runtime inference code[7], and NVIDIA TAO exports to TensorRT. A ready Apache-2.0-tagged artifact: `onnx-community/grounding-dino-tiny-ONNX` — 719 MB fp32 / 360 MB fp16 / 204 MB int8[8]. Caveat: the original `ShilongLiu/GroundingDINO` GitHub repo has **no LICENSE file** (GitHub license API → null), so stick to the HF Apache-tagged tiny artifact rather than upstream weights. Pipeline: GD gives boxes, then SAM/SAM2 (Apache-2.0)[27][28] turns boxes into masks. VRAM: ~2–3 GB *(est.)* at 900–1200 px input. **Rust/ONNX: realistic**, but you must reimplement BERT tokenization of the prompt (`tokenizers` crate) + box denorm glue — days, not weeks.

**Florence-2.** Upstream `microsoft/Florence-2-{base,large}(-ft)` is **MIT**[42]; HF Transformers supports the full task list incl. `<OD>`, `<CAPTION_TO_PHRASE_GROUNDING>`, `<REFERRING_EXPRESSION_SEGMENTATION>`, `<REGION_TO_SEGMENTATION>`[5]. ONNX community exports exist (`onnx-community/Florence-2-{base,large}(-ft)`, MIT): base onnx dir 5.36 GB total across precisions[4]; large-fp16 parts: vision_encoder 727 MB + encoder 305 MB + decoder_merged 512 MB ≈ 1.5 GB weights, ~2.5–3 GB VRAM *(est.)*. **But**: the exported graph set is only vision_encoder/encoder_model/decoder_model_merged/embed_tokens — there is **no mask-head file**, the transformers.js port marks "Mask Generation ❌"[53], and the conversion script was never released (transformers.js issue #1165)[52]. So in ONNX you effectively get text-token tasks (caption, `<OD>`/grounding boxes, region captions); native `<SEG>` polygon masks are not available from these artifacts. **Rust/ONNX: realistic for caption/region-caption/OD; weak for segmentation** (would need to re-implement Florence's autoregressive decode + loc-token post-processing in Rust, a weeks-scale glue project, still without masks). No GGUF port exists (HF search for "florence-2 gguf" returns nothing).

**RF-DETR.** Roboflow's RF-DETR (ICLR 2026) is **Apache-2.0** and explicitly "commercially usable out of the box"[9][43]. Official ONNX export (`model.export()`) with documented ORT decoding notes[44]; ready community exports: `onnx-community/rfdetr_base-ONNX` (108 MB fp32 / 55 MB fp16 / 30 MB int8)[45], `onnx-community/rfdetr_large-ONNX` (486 MB fp32 / 246 MB fp16 / 140 MB int8)[46], plus clean fp32 exports with documented tensor semantics[44]. **Clothing fine-tunes exist — but only on photos:** `resoa/garment-detector-seg` is an RF-DETR-Seg-Small (Apache-2.0, DINOv2 backbone, 33.6 M params) fine-tuned on Fashionpedia's 46 garment/accessory/part classes, mask mAP 0.352, and its own card warns it degrades off its training distribution[10]. A manga-domain RF-DETR fine-tune also exists for *panels* (`forkger/manga-panel-rfdetr`, ONNX 120 MB, Apache-2.0) — proof the manga community already ships RF-DETR ONNX, but nothing garment-class yet[47]. **Rust/ONNX: realistic** (DETR head = no NMS; match outputs by name per the docs gotcha)[44]. **This is the best license-clean fine-tune backbone** for a manga garment model.

---

## 2. Photo-fashion detectors/parsers → do they survive on manga?

- **DeepFashion2**: dataset is 491 K *photographs* behind a consent form[26]; community detector: `dumbtintin/yolov8n-deepfashion2` — 12.3 MB ONNX, AGPL (YOLOv8)[25]. Nothing manga-adapted.
- **SCHP (Self-Correction Human Parsing)**: original repo MIT[21]; packaged with ONNX + INT8: `pirocheto/schp-atr-18` (ResNet-101; safetensors 267 MB; **int8 ONNX 68–69 MB**), ATR 18 classes (clothes+body), mIoU 82.29 on ATR[19][20]. All photo-trained (ATR/LIP).
- **FASHN Human Parser** (Jan 2026): SegFormer-B4, 18 classes, 384×576, 256 MB; ONNX mirror with fp16/int8 (257/130/67 MB)[22][23]. **License is `other → nvidia-segformer`** — NVlabs' SegFormer license is a custom non-standard license (GitHub license API: NOASSERTION), *not* Apache — must be legally reviewed for a shipped app[22][51].
- **Domain-gap evidence**: no published manga/anime clothing parser exists (HF/GitHub searches for "anime clothing segmentation", "anime human parsing", "DeepFashion2 anime" return nothing — see Gap section). The strongest direct signal from a trained model's own card: the Fashionpedia RF-DETR garment model degrades on *flat-lay and on-hanger photos* — a much smaller shift than photos→B/W line art[10]. Photo human-parsing models have never seen line art, screentones, or anatomical conventions of manga; treat any photo-trained parser on manga as unvalidated until gated on real scans (same lesson as the line-art-vs-scans grading rule used for decensor models).

**Manga-domain models that DO exist** (not clothing, but the right domain): `skytnt/anime-seg` ISNet *anime character* segmentation, Apache-2.0, 176 MB ONNX shipped in-repo (`isnetis.onnx`), 204 MB ckpt[12][13]; batched ONNX mirror `cherrvak/anime-seg`[14]. This gives character silhouettes — clothing regions would still have to come from an open-vocab detector or fine-tune inside those silhouettes.

**Verdict: Rust/ONNX fully realistic (int8 parsers are 28–69 MB), but every clothing parser is photo-trained; manga accuracy is an open question. Fine-tuning (RF-DETR path) or zero-shot open-vocab (YOLOE/GD) is the only path.**

---

## 3. Anime character/person instance detection

- **AnimeInstanceSegmentation (Mask R-CNN era)**: the original repo/weights are gone from GitHub (404); the modern successor is the MIT paper "Instance-guided Cartoon Editing with a Large-scale Dataset" — weights at `dreMaz/AnimeInstanceSegmentation` (MIT), incl. `rtmdetl_e60.ckpt` 230 MB (RTMDet-CondInst, not Mask R-CNN) and a Mask-RCNN-era `erika.pth` 173 MB, mmcv-based code in CartoonSegmentation[15][16].
- **ONNX availability**: community simplified ONNX at `Faor-Mati/anime-character-segmentation`: `anime_segmentor_rtmdet_e60_simplified.onnx` 239 MB + `mask_refiner_isnetdis_refine_last_simplified.onnx` 176 MB[17]; used by `comfyui_animeseg` (pure ONNX-Runtime, currently CPU-provider-hardcoded, "several seconds per frame", single-best-detection per call)[18]. ~1–1.5 GB VRAM *(est.)* on CUDA EP; the CPU-only note is a node-pack limitation, not an ONNX one.
- **Anime face detection**: `deepghs/anime_face_detection` — MIT, ONNX ready: nano 12.1 MB ONNX (3.01 M params, F1 0.94) and small 44.6 MB (F1 0.95)[11]. YuNet (`opencv_zoo` face_detection_yunet_2023mar.onnx) is a 233 KB real-face detector — WIDERFace-trained, it does not fire on anime faces; use deepghs instead[56].

**Verdict: Rust/ONNX realistic today** — face detect (12 MB) trivial; instance segmentation via the 239 MB RTMDet ONNX is fine on 8 GB with fp16.

---

## 4. Visual embeddings for cross-panel outfit matching

- **SigLIP2 / CLIP ONNX sizes (ready artifacts)**: `onnx-community/siglip2-base-patch16-224-ONNX` (Apache-2.0): vision_model 372 MB fp32 / 186 fp16 / 95 int8; full model 1.5 GB[31]. `onnx-community/clip-vit-large-patch14-ONNX`: 1.71 GB fp32 / 856 fp16 / 432 int8[32]. ViT-B/16 base CLIP ONNXs are ~350 MB fp32-class.
- **Anime-tuned variants**: `animetimm/vit_giantopt_patch16_siglip_384.dbv4-full` — anime-domain SigLIP ViT-giant, **GPL-3.0** (flag for a shipped app)[54]; `aki-0421/clip-anime-patch400-10k-v1` — Apache-2.0, 2.0 GB safetensors (needs own optimum export — standard SigLIP/CLIP architectures export fine)[55]. `nateraw/anaclip` (the old anime CLIP) is now private/404. Options exist but are niche; stock SigLIP2 already handles anime reasonably in retrieval use — [unverified] for outfit-level matching, gate-test it.
- **CPU feasibility at ~8–10 crops/page**: SigLIP2-base is a ViT-B (~375 M params total; vision tower ~270 M); int8 95 MB vision-only graph at 224 px is roughly 10–40 GFLOPs/crop → well under 1 s/crop on a desktop CPU (typical ViT-B/224 throughput), so 10 crops/page in a few seconds on CPU, or <1 s total on the 5060 *(estimate — no published benchmark fetched)*.

**Verdict: realistic; recommend SigLIP2-base int8 vision-only ONNX (Apache-2.0), fp16 on GPU.**

---

## 5. Segmentation refinement (SAM family)

- **MobileSAM**: original MIT[30]; ready ONNX: `Acly/MobileSAM` — image encoder **28.2 MB** + mask decoder 16.5 MB (MIT)[29]. CPU-friendly by design; ~0.5 GB VRAM *(est.)* on GPU.
- **SAM ViT-B**: `onnx-community/sam-vit-base-ONNX` (Apache-2.0): vision encoder 359 MB fp32 / 180 fp16 / 101 int8; decoder 16.5 MB[27]. ~1–1.5 GB VRAM *(est.)* at 1024.
- **SAM 2**: `onnx-community/sam2.1-hiera-tiny-ONNX` (Apache-2.0, 33 K downloads): vision encoder 134 MB fp32 / 67 fp16 / 53 int8; decoder 21 MB; hiera-small 163 MB fp32[28]; SharpAI also ships per-size ONNX[28]. For single-image box/mask refinement you use only the image+prompt encoders — SAM2's video memory bank is irrelevant to this pipeline.

**Verdict: realistic; MobileSAM (28 MB, MIT) for bulk pages, SAM2.1-hiera-small int8 (~60 MB) where quality matters. All fit 8 GB with room to spare.**

---

## 6. VLM for clothing-attribute QA on B/W manga (GGUF + mmproj)

**llama.cpp support is solid and in-process/server both work** — mtmd (`libmtmd`) encodes images via a separate mmproj GGUF; supported conversions include Qwen 2/2.5 VL, InternVL 2.5/3, SmolVLM/SmolVLM2, and its CI tests Qwen3-VL etc.[39]. So: `llama-server` or embedded llama.cpp (the stack already links llama-cpp) with mmproj — no Python.

**What fits 8 GB** (file sizes live; VRAM = weights + mmproj + KV + vision activations):

| model | quant (size) | mmproj (size) | total resident (est.) | verdict on 8 GB |
|---|---|---|---|---|
| Qwen2.5-VL-7B-Instruct (upstream **Apache-2.0**[34], GGUF[33]) | Q4_K_M 4.68 GB (IQ4_XS 4.24, Q5_K_M 5.44) | F16 1.35 GB / F32 2.70 GB | ~6.0–6.8 GB + ctx | **fits, tight** — nothing else resident; use F16 mmproj, small ctx (≤4k), IQ4_XS for headroom; Q8 (8.1 GB) impossible |
| Qwen3-VL-4B-Instruct (Apache-2.0, official GGUF[35]) | Q4_K_M 2.50 GB / Q8_0 4.28 GB | F16 0.84 / Q8 0.45 | ~3.3 GB (Q4) | **comfortable; newest strong default** — same mtmd family, leaves room for a concurrent ONNX segmenter |
| SmolVLM2-2.2B (Apache-2.0[36]) | Q4_K_M 1.11 GB | Q8 0.59 / F16 0.87 | ~1.8–2 GB | tiny, runs alongside everything |
| InternVL3-2B-Instruct (upstream Apache-2.0[38], ggml GGUF[37]) | Q4_K_M 1.12 GB | Q8 0.34 / F16 0.63 | ~1.5–1.8 GB | tiny; InternVL3 conversion supported (non-HF ckpt only per mtmd docs)[39] |

**Color hallucination on B/W input — documented, but not manga-specific.** ColorBench (NeurIPS'25) is the first systematic VLM color benchmark (perception/reasoning/robustness across 32 VLMs) and explicitly includes Grayscale+Text vs RGB+Text input settings — models answer color questions without chromatic evidence there[40]. The WCIT benchmark (Nov 2025) measures color-naming failure directly: exact color accuracy 6.3% under a 59-color vocabulary even for color images, though coarse 11-family color names are retained[41]. **I found no published eval specifically of VLMs describing garments in black-and-white manga** [unverified gap] — so the mitigation is prompt-design: ask for shape/material/coverage/style attributes and explicitly *forbid* color claims ("the image has no color; never name a color"), and never trust a VLM-stated color on B/W crops.

**Verdict: realistic and already in the stack's runtime.** Recommend Qwen3-VL-4B Q4_K_M + F16 mmproj as resident default; Qwen2.5-VL-7B IQ4_XS only when the 4B's answers disappoint and nothing else is on the GPU.

---

## 7. Florence-2 licensing & ONNX community status (region captioning)

- **License: MIT** on the Hub for all four upstream checkpoints[42][4], and the onnx-community ports carry the same MIT tag[3][4]. License-clean by far the best in its class (vs AGPL Ultralytics, NOASSERTION SegFormer).
- **ONNX status**: community exports only (onnx-community, made for Transformers.js, ~2.5 yr old)[4][3]; the official conversion script was requested and never released (issue #1165)[52]; HF Transformers' own Florence-2 integration (Aug 2025) is PyTorch[5]. No GGUF exists. Mask-generation not supported in the ONNX port[53]. For **region captioning** (`<DENSE_REGION_CAPTION>`, `<REGION_TO_DESCRIPTION>`) these ONNX files + a Rust re-implementation of construct_prompts / loc-token parsing / post_process_generation[5] are a workable MIT-licensed captioner — but a Qwen3-VL-4B GGUF gives better captions with far less Rust glue, so Florence-2 mainly wins on **license** (Apache Qwen already wins there too) and speed of small batch captioning.

---

## Categories with NO known manga-domain model (flagged explicitly)

1. **Manga/anime clothing segmentation or human parsing** — nothing on HF or GitHub ("anime clothing segmentation", "anime human parsing", "anime-parsing BiSeNet", "DeepFashion2 anime" all null; HF search for "anime human parsing" = 0 results, GitHub repo search = 0 results). Anime-domain models cover *character silhouettes* (skytnt ISNet[12][13]) and *cartoon instance segmentation* (dreMaz RTMDet[15][16][17]) — not garments. ⇒ **fine-tune (RF-DETR + Fashionpedia-style labels on manga, or weak-label from open-vocab detector) or zero-shot open-vocab is the only path.**
2. **Open-vocab clothing model tuned for line art** — none; YOLOE/GD prompt transfer to B/W manga is unmeasured[1][8].
3. **VLM eval on B/W manga garment attributes** — none found (only general color benchmarks[40][41]).
4. Anime-tuned *embeddings* exist but are marginal (one GPL SigLIP[54], one Apache anime CLIP[55]); treat stock SigLIP2 as the default.

---

## Per-category verdict table

| # | Category | Best candidate(s) (license) | Artifact ready for ORT/llama.cpp? | 8 GB fit (est.) | Rust deploy effort | Manga-domain risk |
|---|---|---|---|---|---|---|
| 1 | Open-vocab detect+seg | YOLOE-26l-seg (AGPL⚠)[49] / GroundingDINO-tiny ONNX + SAM2.1 (Apache)[8][28] / **RF-DETR fine-tune (Apache)**[43][45] | Yes: community ONNX all three | <1–3 GB | days (GD needs tokenizer glue) | zero-shot unmeasured; RF-DETR fine-tune is the fix |
| 2 | Photo-fashion → manga | SCHP int8 ONNX 68 MB (MIT)[19][21]; FASHN ONNX (⚠ NVIDIA custom)[22][51]; yolov8n-DF2 12 MB (AGPL)[25] | Yes | <1 GB | days | **HIGH — no manga model exists; gate before use** |
| 3 | Anime instance detection | RTMDet-e anime ONNX 239 MB (MIT weights)[15][17]; deepghs anime-face 12 MB (MIT)[11] | Yes (community ONNX) | ~1 GB | days | low — this niche is the one already solved for anime |
| 4 | Outfit embeddings | SigLIP2-base vision int8 95 MB (Apache)[31]; anime SigLIP ViT-g (GPL⚠)[54] | Yes | <1 GB; CPU-feasible *(est.)* | days | medium — unvalidated on outfit matching, cheap to A/B |
| 5 | Seg refinement | MobileSAM ONNX 28 MB (MIT)[29]; SAM2.1-hiera int8 ~60 MB (Apache)[28] | Yes | <1 GB | days | low (prompt-driven, domain-light) |
| 6 | Attribute QA VLM | **Qwen3-VL-4B GGUF+mmproj (Apache)**[35]; Qwen2.5-VL-7B Q4+mmproj (Apache)[33][34]; InternVL3-2B/SmolVLM2 fallbacks[36][37] | Yes — llama.cpp mtmd[39] | 4B ~3.3 GB; 7B ~6.5 GB tight | low (runtime already in stack) | medium — color-hallucination real[40][41], no manga eval |
| 7 | Florence-2 | onnx-community MIT[3][4][42] | ONNX yes, **no mask head, no GGUF, no official exporter**[52][53] | base ~1.5 GB / large ~3 GB (est.) | weeks (custom decode/post-process in Rust) | captioning OK-ish; segmentation NO |

**Bottom line for the 8 GB node:** RF-DETR (Apache, ONNX-native, only license-clean backbone with an existing garment fine-tune) + anime instance/face detectors (MIT, ONNX) + MobileSAM/SAM2.1 (ONNX) + SigLIP2 int8 embeddings (ONNX) + Qwen3-VL-4B GGUF/mmproj — everything above fits concurrently on one 5060 (~4–5 GB total resident at int8/fp16 quants)[est.]. The two hard licenses to route around are Ultralytics AGPL (sidecar or Enterprise) and NVIDIA SegFormer terms; the one genuinely open problem is that **no manga-domain clothing model exists anywhere** — plan the RF-DETR fine-tune or validate YOLOE/GD zero-shot on real scans first (cheap gate on the 5090 or CPU).

## Sources

[1] https://docs.ultralytics.com/models/yoloe — Ultralytics YOLOE docs
[2] https://www.ultralytics.com/license — Ultralytics AGPL-3.0 license
[3] https://huggingface.co/onnx-community/Florence-2-large — onnx-community/Florence-2-large ONNX
[4] https://huggingface.co/onnx-community/Florence-2-base — onnx-community/Florence-2-base ONNX
[5] https://huggingface.co/docs/transformers/model_doc/florence2 — Transformers Florence-2 task list
[6] https://github.com/ZHEQIUSHUI/GroundingDINO-ONNX-EXPORT — GroundingDINO-ONNX-EXPORT
[7] https://github.com/hpc203/GroundingDINO-onnxrun — GroundingDINO-onnxrun (C++/ORT)
[8] https://huggingface.co/onnx-community/grounding-dino-tiny-ONNX — onnx-community/grounding-dino-tiny-ONNX
[9] https://rfdetr.roboflow.com — RF-DETR docs/license
[10] https://huggingface.co/resoa/garment-detector-seg — resoa/garment-detector-seg
[11] https://huggingface.co/deepghs/anime_face_detection — deepghs/anime_face_detection (ONNX, MIT)
[12] https://github.com/SkyTNT/anime-segmentation — SkyTNT/anime-segmentation (ISNet anime)
[13] https://huggingface.co/skytnt/anime-seg — skytnt/anime-seg HF
[14] https://huggingface.co/cherrvak/anime-seg — cherrvak/anime-seg ONNX
[15] https://huggingface.co/dreMaz/AnimeInstanceSegmentation — dreMaz/AnimeInstanceSegmentation weights
[16] https://github.com/CartoonSegmentation/CartoonSegmentation — CartoonSegmentation repo
[17] https://huggingface.co/Faor-Mati/anime-character-segmentation — Faor-Mati anime seg ONNX
[18] https://github.com/craig-tanaka/comfyui_animeseg — comfyui_animeseg ONNX nodes
[19] https://huggingface.co/pirocheto/schp-atr-18 — pirocheto/schp-atr-18 ONNX
[20] https://github.com/pirocheto/schp-human-parsing — pirocheto/schp packaging README
[21] https://github.com/PeikeLi/Self-Correction-Human-Parsing — SCHP original (MIT)
[22] https://huggingface.co/fashn-ai/fashn-human-parser — fashn-ai/fashn-human-parser
[23] https://huggingface.co/faisal-shohag/fashn-human-parser-onnx — fashn parser ONNX
[25] https://huggingface.co/dumbtintin/yolov8n-deepfashion2 — YOLOv8n DeepFashion2 ONNX
[26] https://github.com/switchablenorms/DeepFashion2 — DeepFashion2 dataset
[27] https://huggingface.co/onnx-community/sam-vit-base-ONNX — SAM ViT-B ONNX
[28] https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX — SAM2.1 hiera ONNX
[29] https://huggingface.co/Acly/MobileSAM — Acly/MobileSAM ONNX
[30] https://github.com/dhkim2810/MobileSAM — MobileSAM original
[31] https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX — SigLIP2 base ONNX
[32] https://huggingface.co/onnx-community/clip-vit-large-patch14-ONNX — CLIP ViT-L ONNX
[33] https://huggingface.co/unsloth/Qwen2.5-VL-7B-Instruct-GGUF — Qwen2.5-VL-7B GGUF sizes
[34] https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct — Qwen2.5-VL-7B upstream license
[35] https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF — Qwen3-VL-4B GGUF official
[36] https://huggingface.co/ggml-org/SmolVLM2-2.2B-Instruct-GGUF — SmolVLM2 GGUF
[37] https://huggingface.co/ggml-org/InternVL3-2B-Instruct-GGUF — InternVL3-2B GGUF
[38] https://huggingface.co/OpenGVLab/InternVL3-2B — InternVL3-2B upstream license
[39] https://github.com/ggml-org/llama.cpp/blob/master/tools/mtmd/README.md — llama.cpp mtmd/mmproj docs
[40] https://arxiv.org/abs/2504.10514 — ColorBench (NeurIPS'25)
[41] https://arxiv.org/abs/2511.13400 — What Color Is the Text? WCIT benchmark
[42] https://huggingface.co/microsoft/Florence-2-large — Florence-2-large MIT upstream
[43] https://github.com/roboflow/rf-detr — roboflow/rf-detr
[44] https://rfdetr.roboflow.com/latest/exports/onnx — RF-DETR official ONNX export docs
[45] https://huggingface.co/onnx-community/rfdetr_base-ONNX — rfdetr_base ONNX
[46] https://huggingface.co/onnx-community/rfdetr_large-ONNX — rfdetr_large ONNX
[47] https://huggingface.co/forkger/manga-panel-rfdetr — manga-panel RF-DETR ONNX
[48] https://github.com/hanyu462/yoloe-hailo-export — YOLOE static ONNX export repo
[49] https://huggingface.co/Younicorn/yoloe-26l-seg-ONNX — YOLOE-26l-seg ONNX
[50] https://huggingface.co/Younicorn/yolo-world-l-ONNX — YOLO-World-l ONNX
[51] https://github.com/NVlabs/SegFormer — NVlabs/SegFormer license (NOASSERTION)
[52] https://github.com/huggingface/transformers.js/issues/1165 — Florence-2 ONNX conversion script unreleased
[53] https://huggingface.co/docs/transformers.js/index — transformers.js task matrix (mask-generation unsupported)
[54] https://huggingface.co/animetimm/vit_giantopt_patch16_siglip_384.dbv4-full — animetimm anime SigLIP (GPL-3.0)
[55] https://huggingface.co/aki-0421/clip-anime-patch400-10k-v1 — anime CLIP variant
[56] https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet — YuNet face detector (real faces)
