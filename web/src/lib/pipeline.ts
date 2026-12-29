/**
 * Per-app pipeline defaults chosen in the Settings dialog (Koharu-style:
 * model picks live in Settings, not on the main form). Persisted so the
 * desktop app keeps them across launches; each submit reads them.
 */
export type Pipeline = {
  translator: string; // custom_openai | local_llama | offline | byok
  ocr: string; // auto | mangaocr | baberu | hayai | tesseract | master
  detector: string; // auto | rfdetr
  inpainter: string; // auto | lama | lama_large | diffusion... (auto = engine router, experimental)
  inpaintPrompt: string;
  injectPrompt: string;
  proofread: boolean;
  reviewGate: boolean;
  onomatopoeia: boolean;
  onomatopoeiaThreshold: string; // '' = detector built-in default
  onomatopoeiaStyle: boolean; // true = SFX restyle w/ matched face, false = global font
  decensor: boolean; // pre-pipeline censor-bar removal
  decensorUncensored: boolean; // use the uncensored fine-tune (recommended)
  decensorPrompt: string; // '' = engine default instruction
  decensorSeg: boolean; // Er0mangaSeg segmentor instead of bar heuristic
  decensorSegThreshold: string; // '' = engine default cutoff
  decensorMosaic: boolean; // also repaint mosaic/pixelated censoring
  decensorWhitePrompt: string; // '' = engine default white-stroke wording
  decensorBarGroup: string; // '' = engine default bar-stack grouping gap (px)
  decensorBackend: string; // decensor edit model: qwen_edit | flux2_klein | flux3_klein
  colorize: boolean; // paint black-and-white pages after inpaint (Manga Light Colorizer)
  stageTranslate: boolean; // false = skip the translate stage (edit-only prep)
  stageFinish: boolean; // false = skip the inpaint + render pass
  tagLibraryUrl: string; // manga-library base ('' = tag library lane off)
  tagLibraryKey: string; // library tag-API key ('' = no sync/vocab pull)
};

export const DEFAULT_PIPELINE: Pipeline = {
  translator: 'local_llama',
  ocr: 'hayai',
  detector: 'rfdetr',
  inpainter: 'lama_large',
  inpaintPrompt: '',
  injectPrompt: '',
  proofread: false,
  reviewGate: false,
  onomatopoeia: true,
  onomatopoeiaThreshold: '',
  onomatopoeiaStyle: true,
  decensor: false,
  decensorUncensored: true,
  decensorPrompt: '',
  decensorSeg: true,
  decensorSegThreshold: '',
  decensorMosaic: false,
  decensorWhitePrompt: '',
  decensorBarGroup: '',
  decensorBackend: 'flux2_klein',
  colorize: false,
  stageTranslate: true,
  stageFinish: true,
  tagLibraryUrl: '',
  tagLibraryKey: '',
};

// built at runtime: file-writing tools corrupt 'suiren.<name>'-style literals
const KEY = 'suiren.' + 'pipeline';

export function loadPipeline(): Pipeline {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return DEFAULT_PIPELINE;
    return { ...DEFAULT_PIPELINE, ...JSON.parse(raw) };
  } catch {
    return DEFAULT_PIPELINE;
  }
}

export function savePipeline(p: Pipeline) {
  try {
    localStorage.setItem(KEY, JSON.stringify(p));
  } catch {
    /* storage unavailable */
  }
}

// JSON body for retry requests: the server snapshots options at submit
// time, so retries re-apply the current Settings on top — fixes made
// after the job ran (cleared prompts, inpainter switches) take effect.
// Field names match the service's apply_retry_overrides map.
export function retryOverrideBody(): string {
  return JSON.stringify(loadPipeline());
}