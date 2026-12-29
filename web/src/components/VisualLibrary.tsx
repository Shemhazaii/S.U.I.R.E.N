'use client';

// Project Visual Reference Library — gallery of reference images with
// categories, character/outfit association, crop lineage and palettes
// (spec Part 2/3/14.1). Crops never touch the source: the crop is a NEW
// reference that remembers its parent reference and source rect.

import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Check,
  Crop,
  FolderOpen,
  ImagePlus,
  Palette,
  RefreshCw,
  RotateCcw,
  ScanFace,
  Shirt,
  Trash2,
  X,
} from 'lucide-react';

import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { useI18n } from '@/lib/i18n';
import { confirmAction } from '@/lib/native';
import {
  REF_CATEGORIES,
  pageImageUrl,
  refImageUrl,
  visualApi,
  type ColorJob,
  type FaceBox,
  type GarmentApplyRow,
  type GarmentBox,
  type GarmentCategory,
  type PageImageRow,
  type VisualCharacter,
  type VisualOutfit,
  type VisualRef,
} from '@/lib/visual';

const NONE = '__none__';

export function PaletteChips({ palette }: { palette: { hex: string; share: number }[] }) {
  if (!palette.length) return null;
  return (
    <div className="flex flex-wrap gap-1" title={palette.map((p) => `${p.hex} ${Math.round(p.share * 100)}%`).join('\n')}>
      {palette.slice(0, 6).map((p) => (
        <span
          key={p.hex}
          className="inline-block size-3 rounded-sm border border-black/20"
          style={{ background: p.hex }}
        />
      ))}
    </div>
  );
}

export default function VisualLibrary({
  jobId,
  refs,
  characters,
  outfits,
  onChanged,
  onError,
}: {
  jobId: string;
  refs: VisualRef[];
  characters: VisualCharacter[];
  outfits: VisualOutfit[];
  onChanged: () => void;
  onError: (msg: string) => void;
}) {
  const { t } = useI18n();
  const [filter, setFilter] = useState<string>('all');
  const [uploading, setUploading] = useState(false);
  const [cropOf, setCropOf] = useState<VisualRef | null>(null);
  const [editing, setEditing] = useState<VisualRef | null>(null);
  const [pickOpen, setPickOpen] = useState(false);
  const [faceOpen, setFaceOpen] = useState(false);
  const [garmentOpen, setGarmentOpen] = useState(false);
  const fileRef = useRef<HTMLInputElement | null>(null);

  // upload defaults apply to every file of one batch
  const [upCategory, setUpCategory] = useState<string>('page');
  const [upCharacter, setUpCharacter] = useState<string>(NONE);
  const [upOutfit, setUpOutfit] = useState<string>(NONE);
  const [upNotes, setUpNotes] = useState('');

  const charName = useCallback(
    (id?: string) => characters.find((c) => c.id === id)?.name || '',
    [characters],
  );
  const outfitName = useCallback(
    (id?: string) => outfits.find((o) => o.id === id)?.name || '',
    [outfits],
  );

  const shown = refs.filter((r) => filter === 'all' || r.category === filter);

  async function uploadFiles(files: FileList | null) {
    if (!files || !files.length) return;
    setUploading(true);
    try {
      for (const f of Array.from(files)) {
        await visualApi.uploadRef(jobId, f, {
          category: upCategory,
          characterId: upCharacter === NONE ? undefined : upCharacter,
          outfitId: upOutfit === NONE ? undefined : upOutfit,
          notes: upNotes || undefined,
        });
      }
      setUpNotes('');
      onChanged();
    } catch (e) {
      onError(String(e instanceof Error ? e.message : e));
    } finally {
      setUploading(false);
      if (fileRef.current) fileRef.current.value = '';
    }
  }

  async function removeRef(r: VisualRef) {
    if (!(await confirmAction(t('visual.deleteRefConfirm')))) return;
    try {
      await visualApi.deleteRef(jobId, r.id);
      onChanged();
    } catch (e) {
      onError(String(e instanceof Error ? e.message : e));
    }
  }

  async function recomputePalette(r: VisualRef) {
    try {
      await visualApi.paletteRef(jobId, r.id);
      onChanged();
    } catch (e) {
      onError(String(e instanceof Error ? e.message : e));
    }
  }

  return (
    <div className="flex flex-col gap-2 h-full min-h-0">
      <div className="flex flex-wrap items-center gap-1.5">
        {/* the workspace header already names this section — controls only */}
        <div className="ml-auto flex flex-wrap items-center gap-1">
          <Select value={filter} onValueChange={setFilter}>
            <SelectTrigger className="h-7 w-[130px] text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">{t('visual.filterAll')}</SelectItem>
              {REF_CATEGORIES.map((c) => (
                <SelectItem key={c} value={c}>
                  {t(`visual.cat.${c}`)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <div className="flex flex-wrap items-center gap-1">
            <Select value={upCategory} onValueChange={setUpCategory}>
              <SelectTrigger className="h-7 w-[120px] text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {REF_CATEGORIES.map((c) => (
                  <SelectItem key={c} value={c}>
                    {t(`visual.cat.${c}`)}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <Select value={upCharacter} onValueChange={setUpCharacter}>
              <SelectTrigger className="h-7 w-[110px] text-xs">
                <SelectValue placeholder={t('visual.character')} />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={NONE}>{t('visual.noCharacter')}</SelectItem>
                {characters.map((c) => (
                  <SelectItem key={c.id} value={c.id}>
                    {c.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <Input
              className="h-7 w-[140px] text-xs"
              placeholder={t('visual.notesPlaceholder')}
              value={upNotes}
              onChange={(e) => setUpNotes(e.target.value)}
            />
            <input
              ref={fileRef}
              type="file"
              accept="image/jpeg,image/png,image/webp,image/bmp"
              multiple
              className="hidden"
              onChange={(e) => void uploadFiles(e.target.files)}
            />
            <Button size="sm" variant="outline" disabled={uploading} onClick={() => fileRef.current?.click()}>
              <ImagePlus className="size-3.5" />
              {uploading ? t('visual.uploading') : t('visual.upload')}
            </Button>
            <Button size="sm" variant="outline" onClick={() => setPickOpen(true)}>
              <FolderOpen className="size-3.5" />
              {t('visual.pickFromPage')}
            </Button>
            <Button size="sm" variant="outline" onClick={() => setFaceOpen(true)}>
              <ScanFace className="size-3.5" />
              {t('visual.faceScan')}
            </Button>
            <Button size="sm" variant="outline" onClick={() => setGarmentOpen(true)}>
              <Shirt className="size-3.5" />
              {t('visual.garmentScan')}
            </Button>
          </div>
        </div>
      </div>
      <p className="text-[11px] text-muted-foreground">{t('visual.hint')}</p>

      <div className="flex-1 min-h-0 overflow-y-auto pr-1">
        {!shown.length ? (
          <div className="h-full grid place-items-center text-xs text-muted-foreground">
            {t('visual.empty')}
          </div>
        ) : (
          <div className="grid gap-2 [grid-template-columns:repeat(auto-fill,minmax(190px,1fr))]">
            {shown.map((r) => (
              <div key={r.id} className="rounded-lg border bg-card overflow-hidden">
                <div className="h-36 bg-neutral-100 dark:bg-neutral-900 grid place-items-center overflow-hidden">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={refImageUrl(jobId, r.id)}
                    alt={r.id}
                    className="max-h-36 object-contain"
                    loading="lazy"
                  />
                </div>
                <div className="p-2 space-y-1.5 text-xs">
                  <div className="flex items-center gap-1">
                    <span className="rounded bg-pink-500/10 text-pink-600 dark:text-pink-400 px-1.5 py-0.5 text-[10px]">
                      {t(`visual.cat.${r.category}`)}
                    </span>
                    {r.character_id && (
                      <span className="rounded bg-sky-500/10 text-sky-600 dark:text-sky-400 px-1.5 py-0.5 text-[10px]">
                        {charName(r.character_id)}
                      </span>
                    )}
                    {r.outfit_id && (
                      <span className="rounded bg-amber-500/10 text-amber-600 dark:text-amber-400 px-1.5 py-0.5 text-[10px]">
                        {outfitName(r.outfit_id)}
                      </span>
                    )}
                    {r.source_ref_id && (
                      <span className="text-[10px] text-muted-foreground" title={t('visual.croppedFrom')}>
                        {t('visual.cropBadge')}
                      </span>
                    )}
                  </div>
                  {r.notes && <p className="text-[11px] text-muted-foreground line-clamp-2">{r.notes}</p>}
                  <PaletteChips palette={r.palette} />
                  <div className="flex items-center gap-1 pt-0.5">
                    <Button size="sm" variant="ghost" className="h-6 px-1.5 text-[11px]" onClick={() => setCropOf(r)}>
                      <Crop className="size-3" />
                      {t('visual.crop')}
                    </Button>
                    <Button size="sm" variant="ghost" className="h-6 px-1.5 text-[11px]" onClick={() => setEditing(r)}>
                      {t('visual.edit')}
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      className="h-6 px-1.5 text-[11px]"
                      title={t('visual.recomputePalette')}
                      onClick={() => void recomputePalette(r)}
                    >
                      <Palette className="size-3" />
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      className="h-6 px-1.5 text-[11px] text-red-500 ml-auto"
                      onClick={() => void removeRef(r)}
                    >
                      <Trash2 className="size-3" />
                    </Button>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {cropOf && (
        <CropDialog
          jobId={jobId}
          source={cropOf}
          characters={characters}
          outfits={outfits}
          onClose={() => setCropOf(null)}
          onDone={() => {
            setCropOf(null);
            onChanged();
          }}
          onError={onError}
        />
      )}
      {editing && (
        <RefEditDialog
          jobId={jobId}
          refItem={editing}
          characters={characters}
          outfits={outfits}
          onClose={() => setEditing(null)}
          onDone={() => {
            setEditing(null);
            onChanged();
          }}
          onError={onError}
        />
      )}
      {pickOpen && (
        <PagePickerDialog
          jobId={jobId}
          characters={characters}
          onClose={() => setPickOpen(false)}
          onDone={() => {
            setPickOpen(false);
            onChanged();
          }}
          onError={onError}
        />
      )}
      {faceOpen && (
        <FaceScanDialog
          jobId={jobId}
          characters={characters}
          onClose={() => setFaceOpen(false)}
          onDone={() => {
            setFaceOpen(false);
            onChanged();
          }}
          onError={onError}
        />
      )}
      {garmentOpen && (
        <GarmentScanDialog
          jobId={jobId}
          characters={characters}
          outfits={outfits}
          onClose={() => setGarmentOpen(false)}
          onDone={() => {
            setGarmentOpen(false);
            onChanged();
          }}
          onError={onError}
        />
      )}
    </div>
  );
}

// ---- page picker: import references straight from the project tree -------
// Uploads stay the way to bring in FOREIGN images; anything that already
// lives in this project (accepted colorings, live backgrounds, translated
// previews, raw originals, pending generations) can be pulled in without
// downloading and re-uploading it first. The import is a COPY with
// provenance notes — the project tree itself is never touched.

function PagePickerDialog({
  jobId,
  characters,
  onClose,
  onDone,
  onError,
}: {
  jobId: string;
  characters: VisualCharacter[];
  onClose: () => void;
  onDone: () => void;
  onError: (msg: string) => void;
}) {
  const { t } = useI18n();
  const [rows, setRows] = useState<PageImageRow[] | null>(null);
  const [jobs, setJobs] = useState<ColorJob[] | null>(null);
  const [sel, setSel] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [accepting, setAccepting] = useState<string | null>(null);
  const [category, setCategory] = useState('page');
  const [characterId, setCharacterId] = useState(NONE);
  const [notes, setNotes] = useState('');

  const refresh = useCallback(() => {
    visualApi
      .pageImages(jobId)
      .then((r) => setRows(r.images))
      .catch((e) => onError(String(e instanceof Error ? e.message : e)));
    // coloring history powers the per-row use/restore actions below
    visualApi
      .colorJobs(jobId)
      .then((r) => setJobs(r.jobs))
      .catch(() => setJobs([]));
  }, [jobId, onError]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  // A colorout row maps back to (colorJobId, outputIndex) by its exact
  // generation file name; the accept endpoint indexes outputs by position.
  // The 'pre-' accept-backups are already filtered out server-side, so
  // every colorout row here is a real output unless its job was deleted.
  function outForRel(rel: string): { cjId: string; index: number; status: string } | null {
    if (!jobs) return null;
    const file = rel.slice(rel.lastIndexOf('/') + 1);
    for (const cj of jobs) {
      const i = cj.outputs.findIndex((o) => o.file === file);
      if (i >= 0) return { cjId: cj.id, index: i, status: cj.outputs[i].status };
    }
    return null;
  }

  async function useOutput(rel: string, m: { cjId: string; index: number }) {
    if (accepting) return;
    setAccepting(rel);
    try {
      // accept is BOTH "use this output" and "restore an accepted one":
      // it re-promotes the file to the live page background and backs up
      // the previous one, so re-accepting the live output re-applies it.
      await visualApi.acceptColorOutput(jobId, m.cjId, m.index);
      refresh();
    } catch (e) {
      onError(t('visual.opFailed') + String(e instanceof Error ? e.message : e));
    } finally {
      setAccepting(null);
    }
  }

  const srcLabel = (s: string) =>
    s === 'colorout'
      ? t('visual.srcColorout')
      : s === 'translated'
        ? t('visual.srcTranslated')
        : s === 'background'
          ? t('visual.srcBackground')
          : t('visual.srcOriginal');

  async function importSel() {
    if (!sel || busy) return;
    setBusy(true);
    try {
      await visualApi.refFromPage(jobId, {
        path: sel,
        category,
        characterId: characterId === NONE ? undefined : characterId,
        notes: notes || undefined,
      });
      onDone();
    } catch (e) {
      onError(String(e instanceof Error ? e.message : e));
      setBusy(false);
    }
  }

  return (
    <Dialog open onOpenChange={(o) => !o && onClose()}>
      <DialogContent className="sm:max-w-3xl">
        <DialogHeader>
          <DialogTitle>{t('visual.pickTitle')}</DialogTitle>
        </DialogHeader>
        <p className="text-[11px] text-muted-foreground">{t('visual.pickHint')}</p>
        <div className="flex flex-wrap items-center gap-2">
          <Select value={category} onValueChange={setCategory}>
            <SelectTrigger className="h-7 w-[130px] text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {REF_CATEGORIES.map((c) => (
                <SelectItem key={c} value={c}>
                  {t(`visual.cat.${c}`)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Select value={characterId} onValueChange={setCharacterId}>
            <SelectTrigger className="h-7 w-[130px] text-xs">
              <SelectValue placeholder={t('visual.character')} />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={NONE}>{t('visual.noCharacter')}</SelectItem>
              {characters.map((c) => (
                <SelectItem key={c.id} value={c.id}>
                  {c.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Input
            className="h-7 w-[180px] text-xs"
            placeholder={t('visual.notesPlaceholder')}
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
          />
        </div>
        <div className="max-h-[46vh] overflow-y-auto pr-1">
          {rows === null ? (
            <div className="h-24 grid place-items-center text-xs text-muted-foreground">{t('visual.pickLoading')}</div>
          ) : !rows.length ? (
            <div className="h-24 grid place-items-center text-xs text-muted-foreground">{t('visual.pickEmpty')}</div>
          ) : (
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-2">
              {rows.map((r) => {
                const m = r.source === 'colorout' ? outForRel(r.rel) : null;
                const live = m?.status === 'accepted';
                return (
                  <div key={r.rel}>
                    <button
                      type="button"
                      onClick={() => setSel(r.rel)}
                      className={`w-full text-left rounded border p-1.5 transition-colors ${
                        sel === r.rel ? 'border-primary bg-primary/5' : 'border-transparent hover:border-primary/40'
                      }`}
                    >
                      <img
                        src={pageImageUrl(jobId, r.rel)}
                        alt={r.label}
                        loading="lazy"
                        className="w-full h-28 object-contain rounded bg-muted"
                      />
                      <div className="mt-1 text-[10px] truncate">{r.label}</div>
                      <div className="text-[10px] text-muted-foreground">{srcLabel(r.source)}</div>
                    </button>
                    {m && (
                      <div className="flex items-center pt-1">
                        <Button
                          size="sm"
                          variant="ghost"
                          className="h-6 px-1.5"
                          disabled={accepting !== null}
                          title={live ? t('visual.restoreBg') : t('visual.useOutput')}
                          aria-label={live ? t('visual.restoreBg') : t('visual.useOutput')}
                          onClick={() => void useOutput(r.rel, m)}
                        >
                          {live ? <RotateCcw className="size-3" /> : <Check className="size-3" />}
                        </Button>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
        <div className="flex justify-end gap-2">
          <Button size="sm" variant="outline" onClick={onClose}>
            {t('common.close')}
          </Button>
          <Button size="sm" disabled={!sel || busy} onClick={() => void importSel()}>
            {busy ? t('visual.pickImporting') : t('visual.pickImport')}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}

// ---- crop dialog: rubber-band selection in source-image pixels ---------

// ---- face scan: engine face detection → character face references ------
// The engine's anime-face model (deepghs YOLOv8-n) proposes boxes; on the
// P1/P2 page audit it measured ~0 FP but misses profile faces, so boxes
// arrive pre-selected and stay click-removable. Suggestions only: nothing
// is written until the user clicks Create. Automatic identity matching is
// deliberately NOT offered here — manga face embeddings could not separate
// characters (measured; see docs/clothing-reference-plan.md §10).
const NEW_FACE = '__new__';

function FaceScanDialog({
  jobId,
  characters,
  onClose,
  onDone,
  onError,
}: {
  jobId: string;
  characters: VisualCharacter[];
  onClose: () => void;
  onDone: () => void;
  onError: (msg: string) => void;
}) {
  const { t } = useI18n();
  const [rows, setRows] = useState<PageImageRow[] | null>(null);
  const [sel, setSel] = useState<string | null>(null);
  const [faces, setFaces] = useState<FaceBox[] | null>(null);
  const [scanning, setScanning] = useState(false);
  const [dims, setDims] = useState<{ w: number; h: number } | null>(null);
  const [picked, setPicked] = useState<Set<number>>(new Set());
  const [target, setTarget] = useState(NEW_FACE);
  const [busy, setBusy] = useState(false);
  const imgRef = useRef<HTMLImageElement | null>(null);

  // The preview <img> keeps the SAME src across a scan, so its onLoad only
  // fires when the page selection CHANGES. Scanning therefore left dims null
  // (scan resets it), which killed both the face brackets and the create
  // action until the user switched pages and back. Read the element itself
  // instead of waiting for a load event that never comes.
  const syncDims = useCallback(() => {
    const el = imgRef.current;
    if (el && el.complete && el.naturalWidth > 0) {
      setDims({ w: el.naturalWidth, h: el.naturalHeight });
    }
  }, []);
  useEffect(() => {
    // rAF, not a direct call: measuring after paint keeps this out of the
    // render phase, and a brand-new src still falls through to onLoad.
    const id = requestAnimationFrame(syncDims);
    return () => cancelAnimationFrame(id);
  }, [sel, syncDims]);

  useEffect(() => {
    visualApi
      .pageImages(jobId)
      .then((r) => setRows(r.images))
      .catch((e) => onError(String(e instanceof Error ? e.message : e)));
  }, [jobId, onError]);

  async function scan() {
    if (!sel || scanning) return;
    setScanning(true);
    setFaces(null);
    setPicked(new Set());
    setDims(null);
    try {
      const r = await visualApi.scanFaces(jobId, sel);
      setFaces(r.faces);
      setPicked(new Set(r.faces.map((_, i) => i)));
      syncDims();
    } catch (e) {
      onError(String(e instanceof Error ? e.message : e));
    } finally {
      setScanning(false);
    }
  }

  async function create() {
    if (!sel || !faces || !dims || busy) return;
    const chosen = [...picked];
    if (!chosen.length) return;
    setBusy(true);
    try {
      let chId = target === NEW_FACE ? undefined : target;
      if (target === NEW_FACE) {
        const c = await visualApi.createCharacter(
          jobId,
          `${t('visual.faceNewName')} ${characters.length + 1}`,
        );
        chId = c.character.id;
      }
      for (const i of chosen) {
        const f = faces[i];
        const padX = Math.round(f.w * 0.15);
        const padY = Math.round(f.h * 0.15);
        const x = Math.max(0, f.x - padX);
        const y = Math.max(0, f.y - padY);
        const w = Math.min(dims.w - x, f.w + padX * 2);
        const h = Math.min(dims.h - y, f.h + padY * 2);
        await visualApi.refFromPage(jobId, {
          path: sel,
          category: 'character',
          characterId: chId,
          x,
          y,
          w,
          h,
          notes: t('visual.faceAutoNote'),
        });
      }
      onDone();
    } catch (e) {
      onError(String(e instanceof Error ? e.message : e));
      setBusy(false);
    }
  }

  return (
    <Dialog open onOpenChange={(o) => !o && onClose()}>
      <DialogContent className="sm:max-w-3xl">
        <DialogHeader>
          <DialogTitle>{t('visual.faceTitle')}</DialogTitle>
        </DialogHeader>
        <p className="text-[11px] text-muted-foreground">{t('visual.faceHint')}</p>
        <div className="max-h-[20vh] overflow-y-auto pr-1 min-w-0">
          {rows === null ? (
            <div className="h-16 grid place-items-center text-xs text-muted-foreground">{t('visual.pickLoading')}</div>
          ) : (
            <div className="grid grid-cols-4 sm:grid-cols-6 gap-1.5">
              {rows.map((r) => (
                <button
                  key={r.rel}
                  type="button"
                  onClick={() => setSel(r.rel)}
                  className={`min-w-0 text-left rounded border p-1 transition-colors ${
                    sel === r.rel ? 'border-primary bg-primary/5' : 'border-transparent hover:border-primary/40'
                  }`}
                >
                  <img
                    src={pageImageUrl(jobId, r.rel)}
                    alt={r.label}
                    loading="lazy"
                    className="w-full h-16 object-contain rounded bg-muted"
                  />
                  <div className="mt-0.5 text-[9px] truncate">{r.label}</div>
                </button>
              ))}
            </div>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Button size="sm" variant="outline" disabled={!sel || scanning} onClick={() => void scan()}>
            <ScanFace className="size-3.5" />
            {scanning ? t('visual.faceScanning') : t('visual.faceRun')}
          </Button>
          {faces && faces.length > 0 && (
            <span className="text-xs text-muted-foreground">
              {faces.length} {t('visual.faceFound')} · {t('visual.faceToggleHint')}
            </span>
          )}
        </div>
        {sel && (
          <div className="max-h-[40vh] overflow-y-auto grid place-items-center pr-1">
            <div className="relative inline-block">
              <img
                ref={imgRef}
                src={pageImageUrl(jobId, sel)}
                alt={sel}
                className="max-h-[40vh] max-w-full object-contain block rounded bg-muted"
                onLoad={(e) =>
                  setDims({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })
                }
              />
              {dims &&
                faces?.map((f, i) => {
                  const on = picked.has(i);
                  return (
                    <button
                      key={i}
                      type="button"
                      title={`${f.score.toFixed(2)}`}
                      onClick={() =>
                        setPicked((prev) => {
                          const n = new Set(prev);
                          if (n.has(i)) n.delete(i);
                          else n.add(i);
                          return n;
                        })
                      }
                      className={`absolute border-2 transition-colors ${
                        on ? 'border-sky-400 bg-sky-400/10' : 'border-red-400/80 bg-red-400/10'
                      }`}
                      style={{
                        left: `${(f.x / dims.w) * 100}%`,
                        top: `${(f.y / dims.h) * 100}%`,
                        width: `${(f.w / dims.w) * 100}%`,
                        height: `${(f.h / dims.h) * 100}%`,
                      }}
                    />
                  );
                })}
            </div>
          </div>
        )}
        <div className="flex flex-wrap items-center gap-2">
          <Select value={target} onValueChange={setTarget}>
            <SelectTrigger className="h-7 w-[160px] text-xs">
              <SelectValue placeholder={t('visual.faceTarget')} />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={NEW_FACE}>{t('visual.faceNewChar')}</SelectItem>
              {characters.map((c) => (
                <SelectItem key={c.id} value={c.id}>
                  {c.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <div className="ml-auto flex gap-2">
            <Button size="sm" variant="outline" onClick={onClose}>
              {t('common.close')}
            </Button>
            <Button
              size="sm"
              disabled={!faces || !picked.size || busy || !dims}
              onClick={() => void create()}
            >
              {busy ? t('visual.faceCreating') : t('visual.faceCreate')}
              {faces && picked.size > 0 && ` (${picked.size})`}
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}

const NEW_OUTFIT = '__new_outfit__';

// GD-tiny garments scan (docs/clothing-reference-plan.md): suggestions
// only. Each kept box becomes ONE garment slot on the target outfit
// (status inferred, never verified) + a crop reference linked to that slot.
function GarmentScanDialog({
  jobId,
  characters,
  outfits,
  onClose,
  onDone,
  onError,
}: {
  jobId: string;
  characters: VisualCharacter[];
  outfits: VisualOutfit[];
  onClose: () => void;
  onDone: () => void;
  onError: (msg: string) => void;
}) {
  const { t } = useI18n();
  const [rows, setRows] = useState<PageImageRow[] | null>(null);
  const [sel, setSel] = useState<string | null>(null);
  const [boxes, setBoxes] = useState<GarmentBox[] | null>(null);
  const [scanning, setScanning] = useState(false);
  const [dims, setDims] = useState<{ w: number; h: number } | null>(null);
  const [picked, setPicked] = useState<Set<number>>(new Set());
  const [characterId, setCharacterId] = useState<string>(characters[0]?.id || '');
  const [target, setTarget] = useState<string>(NEW_OUTFIT);
  const [busy, setBusy] = useState(false);
  const [applied, setApplied] = useState<GarmentApplyRow[] | null>(null);
  const charOutfits = outfits.filter((o) => o.character_id === characterId);
  const imgRef = useRef<HTMLImageElement | null>(null);

  // Same contract as FaceScanDialog: the preview <img> keeps its src across a
  // scan, so onLoad will not fire again — dims must be read off the element,
  // otherwise the garment brackets only appear after switching pages.
  const syncDims = useCallback(() => {
    const el = imgRef.current;
    if (el && el.complete && el.naturalWidth > 0) {
      setDims({ w: el.naturalWidth, h: el.naturalHeight });
    }
  }, []);
  useEffect(() => {
    const id = requestAnimationFrame(syncDims);
    return () => cancelAnimationFrame(id);
  }, [sel, syncDims]);

  useEffect(() => {
    visualApi
      .pageImages(jobId)
      .then((r) => setRows(r.images))
      .catch((e) => onError(String(e instanceof Error ? e.message : e)));
  }, [jobId, onError]);

  async function scan() {
    if (!sel || scanning) return;
    setScanning(true);
    setBoxes(null);
    setPicked(new Set());
    setDims(null);
    try {
      const r = await visualApi.scanGarments(jobId, sel);
      setBoxes(r.garments);
      setPicked(new Set(r.garments.map((_, i) => i)));
      syncDims();
    } catch (e) {
      onError(String(e instanceof Error ? e.message : e));
    } finally {
      setScanning(false);
    }
  }

  async function create() {
    if (!sel || !boxes || !dims || busy || !characterId) return;
    const chosen = [...picked];
    if (!chosen.length) return;
    setBusy(true);
    try {
      const r = await visualApi.applyGarmentScan(jobId, {
        path: sel,
        characterId,
        outfitId: target === NEW_OUTFIT ? undefined : target,
        name: target === NEW_OUTFIT ? `${t('visual.garmentNewOutfit')} ${outfits.length + 1}` : undefined,
        pageW: dims.w,
        pageH: dims.h,
        garments: chosen.map((i) => ({
          cls: boxes[i].cls,
          x: boxes[i].x,
          y: boxes[i].y,
          w: boxes[i].w,
          h: boxes[i].h,
        })),
      });
      setApplied(r.applied);
      onDone();
    } catch (e) {
      onError(String(e instanceof Error ? e.message : e));
      setBusy(false);
    }
  }

  return (
    <Dialog open onOpenChange={(o) => !o && onClose()}>
      <DialogContent className="sm:max-w-3xl">
        <DialogHeader>
          <DialogTitle>{t('visual.garmentTitle')}</DialogTitle>
        </DialogHeader>
        <p className="text-[11px] text-muted-foreground">{t('visual.garmentHint')}</p>
        <div className="max-h-[20vh] overflow-y-auto pr-1 min-w-0">
          {rows === null ? (
            <div className="h-16 grid place-items-center text-xs text-muted-foreground">{t('visual.pickLoading')}</div>
          ) : (
            <div className="grid grid-cols-4 sm:grid-cols-6 gap-1.5">
              {rows.map((r) => (
                <button
                  key={r.rel}
                  type="button"
                  onClick={() => setSel(r.rel)}
                  className={`min-w-0 text-left rounded border p-1 transition-colors ${
                    sel === r.rel ? 'border-primary bg-primary/5' : 'border-transparent hover:border-primary/40'
                  }`}
                >
                  <img
                    src={pageImageUrl(jobId, r.rel)}
                    alt={r.label}
                    loading="lazy"
                    className="w-full h-16 object-contain rounded bg-muted"
                  />
                  <div className="mt-0.5 text-[9px] truncate">{r.label}</div>
                </button>
              ))}
            </div>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Button size="sm" variant="outline" disabled={!sel || scanning} onClick={() => void scan()}>
            <Shirt className="size-3.5" />
            {scanning ? t('visual.garmentScanning') : t('visual.garmentRun')}
          </Button>
          {boxes && boxes.length > 0 && (
            <span className="text-xs text-muted-foreground">
              {boxes.length} {t('visual.garmentFound')} · {t('visual.garmentToggleHint')}
            </span>
          )}
        </div>
        {sel && (
          <div className="max-h-[40vh] overflow-y-auto grid place-items-center pr-1">
            <div className="relative inline-block">
              <img
                ref={imgRef}
                src={pageImageUrl(jobId, sel)}
                alt={sel}
                className="max-h-[40vh] max-w-full object-contain block rounded bg-muted"
                onLoad={(e) =>
                  setDims({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })
                }
              />
              {dims &&
                boxes?.map((b, i) => {
                  const on = picked.has(i);
                  return (
                    <button
                      key={i}
                      type="button"
                      title={`${b.cls} ${b.score.toFixed(2)}`}
                      onClick={() =>
                        setPicked((prev) => {
                          const n = new Set(prev);
                          if (n.has(i)) n.delete(i);
                          else n.add(i);
                          return n;
                        })
                      }
                      className={`absolute border-2 transition-colors ${
                        on ? 'border-emerald-400 bg-emerald-400/10' : 'border-red-400/80 bg-red-400/10'
                      }`}
                      style={{
                        left: `${(b.x / dims.w) * 100}%`,
                        top: `${(b.y / dims.h) * 100}%`,
                        width: `${(b.w / dims.w) * 100}%`,
                        height: `${(b.h / dims.h) * 100}%`,
                      }}
                    >
                      <span className="absolute -top-4 left-0 text-[9px] px-1 rounded bg-black/70 text-white whitespace-nowrap">
                        {b.cls}
                      </span>
                    </button>
                  );
                })}
            </div>
          </div>
        )}
        {applied && (
          <div className="rounded border p-2 space-y-1.5">
            <div className="text-[11px] font-medium">{t('visual.garmentAppliedTitle')}</div>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-1">
              {applied.map((a) => (
                <div key={a.refId} className="flex items-center gap-1.5 text-[10px]">
                  <span
                    className="size-3 shrink-0 rounded border"
                    style={a.color ? { background: a.color } : undefined}
                    title={a.color ?? t('visual.garmentColorUnknown')}
                  />
                  <span className="truncate">{a.cls}</span>
                  {a.reused && (
                    <span className="text-[9px] text-muted-foreground">
                      {t('visual.garmentReusedSlot')}
                    </span>
                  )}
                  <span className="ml-auto text-[9px] text-muted-foreground">
                    {a.colorStatus === 'colored'
                      ? t('visual.garmentColorColored')
                      : a.colorStatus === 'kept'
                        ? t('visual.garmentColorKept')
                        : a.colorStatus === 'inherited'
                          ? t('visual.garmentColorInherited')
                          : a.colorStatus === 'conflict'
                            ? t('visual.garmentColorConflict')
                            : a.colorStatus === 'agrees-verified'
                              ? t('visual.garmentColorAgrees')
                              : t('visual.garmentColorUnknown')}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
        <div className="flex flex-wrap items-center gap-2">
          <Select value={characterId} onValueChange={(v) => { setCharacterId(v); setTarget(NEW_OUTFIT); }}>
            <SelectTrigger className="h-7 w-[140px] text-xs">
              <SelectValue placeholder={t('visual.garmentChar')} />
            </SelectTrigger>
            <SelectContent>
              {characters.map((c) => (
                <SelectItem key={c.id} value={c.id}>
                  {c.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Select value={target} onValueChange={setTarget} disabled={!characterId}>
            <SelectTrigger className="h-7 w-[160px] text-xs">
              <SelectValue placeholder={t('visual.garmentTarget')} />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={NEW_OUTFIT}>{t('visual.garmentNewOutfit')}</SelectItem>
              {charOutfits.map((o) => (
                <SelectItem key={o.id} value={o.id}>
                  {o.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <div className="ml-auto flex gap-2">
            <Button size="sm" variant="outline" onClick={onClose}>
              {t('common.close')}
            </Button>
            <Button
              size="sm"
              disabled={!boxes || !picked.size || busy || !characterId || !dims}
              onClick={() => void create()}
            >
              {busy ? t('visual.garmentCreating') : t('visual.garmentCreate')}
              {boxes && picked.size > 0 && ` (${picked.size})`}
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}

function CropDialog({
  jobId,
  source,
  characters,
  outfits,
  onClose,
  onDone,
  onError,
}: {
  jobId: string;
  source: VisualRef;
  characters: VisualCharacter[];
  outfits: VisualOutfit[];
  onClose: () => void;
  onDone: () => void;
  onError: (msg: string) => void;
}) {
  const { t } = useI18n();
  const [box, setBox] = useState<{ x: number; y: number; w: number; h: number } | null>(null);
  const [busy, setBusy] = useState(false);
  const [category, setCategory] = useState('character');
  const [characterId, setCharacterId] = useState(source.character_id || NONE);
  // crop-to-garment: inherit the parent's outfit link and optionally pin
  // the crop to one garment slot of it (P0 clothing layer).
  const [outfitId, setOutfitId] = useState(source.outfit_id || NONE);
  const [garmentId, setGarmentId] = useState(NONE);
  const [notes, setNotes] = useState('');

  const garmentChoices =
    outfitId === NONE
      ? []
      : (outfits.find((o) => o.id === outfitId)?.garments ?? []).filter((g) => g.gid);
  const [natural, setNatural] = useState<{ w: number; h: number } | null>(null);
  const dragStart = useRef<{ x: number; y: number } | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);

  // pointer position -> source-image pixel coordinates
  function toImgPx(e: React.PointerEvent): { x: number; y: number } | null {
    const img = imgRef.current;
    if (!img || !natural) return null;
    const rect = img.getBoundingClientRect();
    const sx = natural.w / rect.width;
    const sy = natural.h / rect.height;
    return {
      x: Math.max(0, Math.min(natural.w, (e.clientX - rect.left) * sx)),
      y: Math.max(0, Math.min(natural.h, (e.clientY - rect.top) * sy)),
    };
  }

  async function commit() {
    if (!box || box.w < 8 || box.h < 8) return;
    setBusy(true);
    try {
      await visualApi.cropRef(jobId, source.id, {
        x: Math.round(box.x),
        y: Math.round(box.y),
        w: Math.round(box.w),
        h: Math.round(box.h),
        category,
        characterId: characterId === NONE ? undefined : characterId,
        outfitId: outfitId === NONE ? undefined : outfitId,
        garmentId: garmentId === NONE ? undefined : garmentId,
        notes: notes || undefined,
      });
      onDone();
    } catch (e) {
      onError(String(e instanceof Error ? e.message : e));
    } finally {
      setBusy(false);
    }
  }

  const scale = natural && imgRef.current ? imgRef.current.getBoundingClientRect().width / natural.w : 1;
  const boxStyle =
    box && natural
      ? {
          left: box.x * scale,
          top: box.y * scale,
          width: box.w * scale,
          height: box.h * scale,
        }
      : undefined;

  return (
    <Dialog open onOpenChange={(o) => !o && onClose()}>
      <DialogContent className="sm:max-w-3xl">
        <DialogHeader>
          <DialogTitle className="text-base">{t('visual.cropTitle')}</DialogTitle>
        </DialogHeader>
        <div className="grid md:grid-cols-[1fr_200px] gap-3">
          <div
            className="relative max-h-[60vh] overflow-hidden rounded border select-none touch-none"
            onPointerDown={(e) => {
              const p = toImgPx(e);
              if (!p) return;
              (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
              dragStart.current = p;
              setBox({ x: p.x, y: p.y, w: 0, h: 0 });
            }}
            onPointerMove={(e) => {
              if (!dragStart.current) return;
              const p = toImgPx(e);
              const s = dragStart.current;
              if (!p) return;
              setBox({
                x: Math.min(s.x, p.x),
                y: Math.min(s.y, p.y),
                w: Math.abs(p.x - s.x),
                h: Math.abs(p.y - s.y),
              });
            }}
            onPointerUp={() => {
              dragStart.current = null;
            }}
          >
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              ref={imgRef}
              src={refImageUrl(jobId, source.id)}
              alt={source.id}
              className="max-h-[60vh] w-auto mx-auto object-contain"
              onLoad={(e) =>
                setNatural({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })
              }
            />
            {box && boxStyle && (
              <div
                className="absolute border-2 border-pink-500 bg-pink-500/10 pointer-events-none"
                style={boxStyle}
              />
            )}
          </div>
          <div className="space-y-2 text-xs">
            <Label>{t('visual.cropCategory')}</Label>
            <Select value={category} onValueChange={setCategory}>
              <SelectTrigger className="h-7 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {REF_CATEGORIES.map((c) => (
                  <SelectItem key={c} value={c}>
                    {t(`visual.cat.${c}`)}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <Label>{t('visual.character')}</Label>
            <Select value={characterId} onValueChange={setCharacterId}>
              <SelectTrigger className="h-7 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={NONE}>{t('visual.noCharacter')}</SelectItem>
                {characters.map((c) => (
                  <SelectItem key={c.id} value={c.id}>
                    {c.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <Label>{t('visual.outfit')}</Label>
            <Select
              value={outfitId}
              onValueChange={(v) => {
                setOutfitId(v);
                setGarmentId(NONE);
              }}
            >
              <SelectTrigger className="h-7 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={NONE}>{t('visual.noOutfit')}</SelectItem>
                {outfits
                  .filter((o) => characterId === NONE || o.character_id === characterId)
                  .map((o) => (
                    <SelectItem key={o.id} value={o.id}>
                      {o.name}
                    </SelectItem>
                  ))}
              </SelectContent>
            </Select>
            {garmentChoices.length > 0 && (
              <>
                <Label>{t('cloth.category')}</Label>
                <Select value={garmentId} onValueChange={setGarmentId}>
                  <SelectTrigger className="h-7 text-xs">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value={NONE}>—</SelectItem>
                    {garmentChoices.map((g) => (
                      <SelectItem key={g.gid} value={g.gid!}>
                        {g.category ? t(`cloth.cat.${g.category}`) + ' · ' : ''}
                        {g.name || g.gid}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </>
            )}
            <Input
              className="h-7 text-xs"
              placeholder={t('visual.notesPlaceholder')}
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
            />
            <p className="text-[11px] text-muted-foreground">{t('visual.cropKeepHint')}</p>
            <div className="flex gap-1.5 pt-1">
              <Button size="sm" className="h-7 text-xs" disabled={busy || !box || box.w < 8 || box.h < 8} onClick={() => void commit()}>
                <Check className="size-3" />
                {t('visual.cropSave')}
              </Button>
              <Button size="sm" variant="ghost" className="h-7 text-xs" onClick={onClose}>
                <X className="size-3" />
                {t('common.cancel')}
              </Button>
            </div>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}

// ---- metadata edit --------------------------------------------------------

function RefEditDialog({
  jobId,
  refItem,
  characters,
  outfits,
  onClose,
  onDone,
  onError,
}: {
  jobId: string;
  refItem: VisualRef;
  characters: VisualCharacter[];
  outfits: VisualOutfit[];
  onClose: () => void;
  onDone: () => void;
  onError: (msg: string) => void;
}) {
  const { t } = useI18n();
  const [category, setCategory] = useState(refItem.category);
  const [characterId, setCharacterId] = useState(refItem.character_id || NONE);
  const [outfitId, setOutfitId] = useState(refItem.outfit_id || NONE);
  const [garmentId, setGarmentId] = useState(refItem.garment_id || NONE);
  const [notes, setNotes] = useState(refItem.notes);
  const [busy, setBusy] = useState(false);

  const garmentChoices =
    outfitId === NONE
      ? []
      : (outfits.find((o) => o.id === outfitId)?.garments ?? []).filter((g) => g.gid);

  async function save() {
    setBusy(true);
    try {
      await visualApi.updateRef(jobId, refItem.id, {
        category,
        characterId,
        outfitId,
        garmentId,
        notes,
      });
      onDone();
    } catch (e) {
      onError(String(e instanceof Error ? e.message : e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Dialog open onOpenChange={(o) => !o && onClose()}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle className="text-base">{t('visual.editTitle')}</DialogTitle>
        </DialogHeader>
        <div className="space-y-2 text-xs">
          {refItem.source_rect && (
            <p className="text-[11px] text-muted-foreground">
              {t('visual.croppedFrom')} #{refItem.source_ref_id} · x{refItem.source_rect.x} y{refItem.source_rect.y} {refItem.source_rect.w}×{refItem.source_rect.h}
            </p>
          )}
          <Label>{t('visual.cropCategory')}</Label>
          <Select value={category} onValueChange={(v) => setCategory(v as VisualRef['category'])}>
            <SelectTrigger className="h-7 text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {REF_CATEGORIES.map((c) => (
                <SelectItem key={c} value={c}>
                  {t(`visual.cat.${c}`)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Label>{t('visual.character')}</Label>
          <Select value={characterId} onValueChange={setCharacterId}>
            <SelectTrigger className="h-7 text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={NONE}>{t('visual.noCharacter')}</SelectItem>
              {characters.map((c) => (
                <SelectItem key={c.id} value={c.id}>
                  {c.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Label>{t('visual.outfit')}</Label>
          <Select
            value={outfitId}
            onValueChange={(v) => {
              setOutfitId(v);
              setGarmentId(NONE);
            }}
          >
            <SelectTrigger className="h-7 text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={NONE}>{t('visual.noOutfit')}</SelectItem>
              {outfits
                .filter((o) => characterId === NONE || o.character_id === characterId)
                .map((o) => (
                  <SelectItem key={o.id} value={o.id}>
                    {o.name}
                  </SelectItem>
                ))}
            </SelectContent>
          </Select>
          {garmentChoices.length > 0 && (
            <>
              <Label>{t('cloth.category')}</Label>
              <Select value={garmentId} onValueChange={setGarmentId}>
                <SelectTrigger className="h-7 text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value={NONE}>—</SelectItem>
                  {garmentChoices.map((g) => (
                    <SelectItem key={g.gid} value={g.gid!}>
                      {g.category ? t(`cloth.cat.${g.category}`) + ' · ' : ''}
                      {g.name || g.gid}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </>
          )}
          <Input className="h-7 text-xs" value={notes} onChange={(e) => setNotes(e.target.value)} placeholder={t('visual.notesPlaceholder')} />
          <div className="flex gap-1.5 pt-1">
            <Button size="sm" className="h-7 text-xs" disabled={busy} onClick={() => void save()}>
              <Check className="size-3" />
              {t('common.save')}
            </Button>
            <Button size="sm" variant="ghost" className="h-7 text-xs" onClick={onClose}>
              <X className="size-3" />
              {t('common.cancel')}
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}
