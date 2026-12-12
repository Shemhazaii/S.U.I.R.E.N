/**
 * Per-app pipeline defaults chosen in the Settings dialog (Koharu-style:
 * model picks live in Settings, not on the main form). Persisted so the
 * desktop app keeps them across launches; each submit reads them.
 */
export type Pipeline = {
  translator: string; // custom_openai | local_llama | offline | byok
  ocr: string; // auto | mangaocr | baberu | hayai | tesseract | master
  detector: string; // auto | rfdetr
  inpainter: string; // lama | diffusion
  inpaintPrompt: string;
  injectPrompt: string;
  proofread: boolean;
  reviewGate: boolean;
  onomatopoeia: boolean;
  onomatopoeiaThreshold: string; // '' = detector built-in default
  onomatopoeiaStyle: boolean; // true = SFX restyle w/ matched face, false = global font
};

export const DEFAULT_PIPELINE: Pipeline = {
  translator: 'local_llama',
  ocr: 'auto',
  detector: 'auto',
  inpainter: 'lama',
  inpaintPrompt: '',
  injectPrompt: '',
  proofread: false,
  reviewGate: false,
  onomatopoeia: true,
  onomatopoeiaThreshold: '',
  onomatopoeiaStyle: true,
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