// Project Visual Reference Library + coloring workspace API client
// (docs/color-reference-system.md). Endpoints live under
// /api/v1/visual/{jobId}/… on the Rust service.

import { apiUrl } from './api';

export const REF_CATEGORIES = [
  'character',
  'outfit',
  'color',
  'style',
  'background',
  'page',
] as const;
export type RefCategory = (typeof REF_CATEGORIES)[number];

export const ATTR_STATUSES = ['verified', 'inferred', 'unknown'] as const;
export type AttrStatus = (typeof ATTR_STATUSES)[number];

// Clothing taxonomy (docs/clothing-reference-plan.md, spec §1/§3). The
// workspace endpoint echoes the server lists; these are the wire ids and
// fallback seeds.
export const GARMENT_CATEGORIES = [
  'shirt', 'blouse', 'tshirt', 'sweater', 'hoodie', 'jacket', 'blazer', 'coat', 'uniform',
  'trousers', 'shorts', 'skirt', 'jeans', 'dress', 'jumpsuit',
  'shoes', 'boots', 'sandals',
  'hat', 'gloves', 'scarf', 'tie', 'belt',
  'other',
] as const;
export type GarmentCategory = (typeof GARMENT_CATEGORIES)[number];

export const GARMENT_ATTR_KEYS = [
  'sleeve', 'collar', 'neckline', 'length', 'fit', 'details', 'pattern', 'distinctive',
] as const;
export type GarmentAttrKey = (typeof GARMENT_ATTR_KEYS)[number];

export const OUTFIT_STATUSES = ['candidate', 'confirmed'] as const;
export type OutfitStatus = (typeof OUTFIT_STATUSES)[number];

export interface RefRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface PaletteEntry {
  hex: string;
  share: number;
}

export interface VisualRef {
  id: string;
  category: RefCategory;
  file: string;
  character_id?: string;
  outfit_id?: string;
  garment_id?: string;
  source_ref_id?: string;
  source_rect?: RefRect;
  notes: string;
  palette: PaletteEntry[];
  created_at: number;
}

export interface ColorAttribute {
  status: AttrStatus;
  hex?: string;
  source_ref_id?: string;
  confidence?: number;
  updated_at: number;
}

export interface VisualCharacter {
  id: string;
  name: string;
  notes: string;
  attributes: Record<string, ColorAttribute>;
  created_at: number;
}

// One structured clothing attribute: never a guess — an unresolved slot
// stays {status:'unknown'} with no value.
export interface GarmentAttr {
  value?: string;
  status: AttrStatus;
  confidence?: number;
  source_ref_id?: string;
}

export interface Garment {
  name: string;
  gid?: string;
  category?: GarmentCategory;
  subtype?: string;
  hex?: string;
  status: AttrStatus;
  source_ref_id?: string;
  attrs?: Record<string, GarmentAttr>;
  notes: string;
}

export interface VisualOutfit {
  id: string;
  character_id: string;
  name: string;
  garments: Garment[];
  // candidate = machine-suggested awaiting review; confirmed = user-owned.
  status?: OutfitStatus;
  source_page?: string;
  scene_notes: string;
  created_at: number;
}

export interface VisualConflict {
  id: string;
  entity: string;
  entity_id: string;
  key: string;
  verified_hex: string;
  candidate_hex: string;
  source_ref_id?: string;
  created_at: number;
  resolved: boolean;
}

export interface CanonicalVersion {
  version: number;
  character_id: string;
  ref_id: string;
  built_from: string[];
  created_at: number;
}

export interface ColorOutput {
  file: string;
  seed: number;
  elapsed_ms: number;
  status: string; // pending | accepted | rejected | superseded
  created_at: number;
}

export interface ColorJob {
  id: string;
  page: string;
  target_rel: string;
  character_ids: string[];
  outfit_ids: string[];
  reference_ids: string[];
  canonical_versions?: Record<string, number>;
  composed_ref?: string;
  prompt: string;
  lora_weight: number;
  steps: number;
  cfg: number;
  seed: number;
  color_lock: boolean;
  panels: boolean;
  chain_ref: boolean;
  outputs: ColorOutput[];
  created_at: number;
}

export interface Workspace {
  refs: VisualRef[];
  characters: VisualCharacter[];
  outfits: VisualOutfit[];
  conflicts: VisualConflict[];
  canonicalLatest: Record<string, number>;
  colorJobs: ColorJob[];
  garmentCategories?: string[];
  garmentAttrKeys?: string[];
}

export class VisualError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    throw new VisualError(res.status, body?.error || String(res.status));
  }
  return body as T;
}

const base = (jobId: string) => apiUrl(`/visual/${encodeURIComponent(jobId)}`);

const jsonReq = (method: string, payload: unknown) => ({
  method,
  headers: { 'content-type': 'application/json' },
  body: JSON.stringify(payload ?? {}),
});

export function refImageUrl(jobId: string, refId: string): string {
  return `${base(jobId)}/refs/${encodeURIComponent(refId)}/image`;
}

export function coloroutUrl(jobId: string, file: string): string {
  return `${base(jobId)}/colorout/${encodeURIComponent(file)}`;
}

export interface PageImageRow {
  rel: string;
  label: string;
  source: 'colorout' | 'translated' | 'background' | 'original';
  mtime: number;
}

// Engine face-scan suggestion: page pixels, never persisted until the
// user accepts a box as a character face reference.
export interface FaceBox {
  x: number;
  y: number;
  w: number;
  h: number;
  score: number;
}

export interface GarmentBox {
  x: number;
  y: number;
  w: number;
  h: number;
  cls: string;
  score: number;
}

/// One kept box after the server turned it into a slot + crop reference.
/// `colorStatus` is the honest answer for that garment on THAT page: a B/W
/// crop has no color to read, so it reports inherited/unknown rather than
/// inventing a grey.
export interface GarmentApplyRow {
  cls: string;
  gid: string;
  refId: string;
  reused: boolean;
  color: string | null;
  colorStatus: 'colored' | 'kept' | 'inherited' | 'unknown' | 'conflict' | 'agrees-verified';
  box: { x: number; y: number; w: number; h: number };
}

export function pageImageUrl(jobId: string, rel: string): string {
  return `${base(jobId)}/page-image?path=${encodeURIComponent(rel)}`;
}

export interface CharSuggestion {
  name: string;
  count: number;
  pages: number;
  pageList: string[];
  evidence: string;
  existingCharacterId?: string;
}

export const visualApi = {
  workspace: (jobId: string) => call<Workspace>(base(jobId) + '/workspace'),

  uploadRef: (
    jobId: string,
    file: File,
    meta: { category?: string; characterId?: string; outfitId?: string; garmentId?: string; notes?: string },
  ) => {
    const fd = new FormData();
    fd.append('file', file);
    for (const [k, v] of Object.entries(meta)) if (v) fd.append(k, v);
    return call<{ ref: VisualRef }>(base(jobId) + '/refs', { method: 'POST', body: fd });
  },
  updateRef: (jobId: string, refId: string, patchObj: Record<string, unknown>) =>
    call<{ ref: VisualRef }>(base(jobId) + `/refs/${encodeURIComponent(refId)}`, jsonReq('PATCH', patchObj)),
  deleteRef: (jobId: string, refId: string) =>
    call<unknown>(base(jobId) + `/refs/${encodeURIComponent(refId)}`, { method: 'DELETE' }),
  cropRef: (
    jobId: string,
    refId: string,
    rect: RefRect & { category?: string; characterId?: string; outfitId?: string; garmentId?: string; notes?: string },
  ) => call<{ ref: VisualRef }>(base(jobId) + `/refs/${encodeURIComponent(refId)}/crop`, jsonReq('POST', rect)),
  pageImages: (jobId: string) => call<{ images: PageImageRow[] }>(base(jobId) + '/page-images'),
  scanFaces: (jobId: string, path: string, minScore?: number) =>
    call<{ path: string; faces: FaceBox[] }>(
      base(jobId) + '/scan/faces',
      jsonReq('POST', { path, minScore }),
    ),
  scanGarments: (jobId: string, path: string, minScore?: number) =>
    call<{ path: string; garments: GarmentBox[] }>(
      base(jobId) + '/scan/garments',
      jsonReq('POST', { path, minScore }),
    ),
  // Keep boxes -> outfit slots + crop refs + per-garment color, in one call:
  // the server does the crop/palette round-trips and refuses to write a color
  // onto a crop that has no chroma (B/W page), inheriting the project's known
  // color for that category instead.
  applyGarmentScan: (
    jobId: string,
    payload: {
      path: string;
      characterId: string;
      outfitId?: string;
      name?: string;
      pageW: number;
      pageH: number;
      garments: { cls: string; x: number; y: number; w: number; h: number }[];
    },
  ) =>
    call<{ outfitId: string; applied: GarmentApplyRow[] }>(
      base(jobId) + '/scan/garments/apply',
      jsonReq('POST', payload),
    ),
  refFromPage: (
    jobId: string,
    payload: {
      path: string;
      category?: string;
      characterId?: string;
      outfitId?: string;
      garmentId?: string;
      notes?: string;
      x?: number;
      y?: number;
      w?: number;
      h?: number;
    },
  ) => call<{ ref: VisualRef }>(base(jobId) + '/refs/from-page', jsonReq('POST', payload)),
  paletteRef: (jobId: string, refId: string) =>
    call<{ palette: PaletteEntry[] }>(base(jobId) + `/refs/${encodeURIComponent(refId)}/palette`, { method: 'POST' }),

  createCharacter: (jobId: string, name: string, notes = '') =>
    call<{ character: VisualCharacter }>(base(jobId) + '/characters', jsonReq('POST', { name, notes })),
  updateCharacter: (
    jobId: string,
    chId: string,
    patchObj: { name?: string; notes?: string; attributes?: { key: string; status: AttrStatus; hex?: string; sourceRefId?: string }[] },
  ) => call<{ character: VisualCharacter; conflicts: number }>(base(jobId) + `/characters/${encodeURIComponent(chId)}`, jsonReq('PATCH', patchObj)),
  deleteCharacter: (jobId: string, chId: string) =>
    call<unknown>(base(jobId) + `/characters/${encodeURIComponent(chId)}`, { method: 'DELETE' }),
  suggestCharacters: (jobId: string) =>
    call<{ suggestions: CharSuggestion[]; scannedPages: number; textBlocks: number }>(
      base(jobId) + '/characters/suggest',
      { method: 'POST' },
    ),
  assignRefs: (jobId: string, payload: { refIds: string[]; characterId?: string }) =>
    call<{ updated: number }>(base(jobId) + '/refs/assign', jsonReq('POST', payload)),

  resolveConflict: (jobId: string, cfId: string, choice: 'keep' | 'replace') =>
    call<{ conflict: VisualConflict }>(base(jobId) + `/conflicts/${encodeURIComponent(cfId)}/resolve`, jsonReq('POST', { choice })),

  createOutfit: (jobId: string, payload: { characterId: string; name: string; garments?: Garment[]; sceneNotes?: string }) =>
    call<{ outfit: VisualOutfit }>(base(jobId) + '/outfits', jsonReq('POST', payload)),
  updateOutfit: (
    jobId: string,
    ofId: string,
    patchObj: { name?: string; garments?: Garment[]; sceneNotes?: string; status?: OutfitStatus; sourcePage?: string },
  ) => call<{ outfit: VisualOutfit }>(base(jobId) + `/outfits/${encodeURIComponent(ofId)}`, jsonReq('PATCH', patchObj)),
  deleteOutfit: (jobId: string, ofId: string) =>
    call<unknown>(base(jobId) + `/outfits/${encodeURIComponent(ofId)}`, { method: 'DELETE' }),

  buildCanonical: (jobId: string, payload: { characterId: string; outfitId?: string; refIds: string[] }) =>
    call<{ ref: VisualRef; version: CanonicalVersion }>(base(jobId) + '/canonical/build', jsonReq('POST', payload)),

  colorJobs: (jobId: string) => call<{ jobs: ColorJob[] }>(base(jobId) + '/colorjobs'),
  createColorJob: (jobId: string, payload: Record<string, unknown>) =>
    call<{ colorJob: ColorJob; result: { output: ColorOutput } }>(base(jobId) + '/colorjobs', jsonReq('POST', payload)),
  regenerateColorJob: (jobId: string, cjId: string, payload: Record<string, unknown> = {}) =>
    call<{ colorJob: ColorJob; result: { output: ColorOutput } }>(base(jobId) + `/colorjobs/${encodeURIComponent(cjId)}/regenerate`, jsonReq('POST', payload)),
  acceptColorOutput: (jobId: string, cjId: string, outputIndex: number) =>
    call<{ colorJob: ColorJob }>(base(jobId) + `/colorjobs/${encodeURIComponent(cjId)}/accept`, jsonReq('POST', { outputIndex })),
  rejectColorOutput: (jobId: string, cjId: string, outputIndex: number) =>
    call<{ colorJob: ColorJob }>(base(jobId) + `/colorjobs/${encodeURIComponent(cjId)}/reject`, jsonReq('POST', { outputIndex })),
  deleteColorJob: (jobId: string, cjId: string) =>
    call<unknown>(base(jobId) + `/colorjobs/${encodeURIComponent(cjId)}`, { method: 'DELETE' }),
};
