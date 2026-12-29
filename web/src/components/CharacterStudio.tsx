'use client';

// Character Color Profiles + Outfit Profiles editor (spec Part 4/5/14.2/
// 14.3). Attribute status is an EXPLICIT transition: inferred only
// becomes verified through this UI, never through a coloring run. A new
// proposal that conflicts with a verified color arrives from the server
// as a reviewable conflict — never silently written.

import { useMemo, useState } from 'react';
import { Check, ChevronDown, ChevronRight, Link2, Plus, Search, Sparkles, Trash2, TriangleAlert, X } from 'lucide-react';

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
  ATTR_STATUSES,
  GARMENT_ATTR_KEYS,
  GARMENT_CATEGORIES,
  refImageUrl,
  visualApi,
  type AttrStatus,
  type CharSuggestion,
  type Garment,
  type GarmentAttr,
  type GarmentCategory,
  type VisualCharacter,
  type VisualConflict,
  type VisualOutfit,
  type VisualRef,
} from '@/lib/visual';

import { PaletteChips } from './VisualLibrary';

const STD_ATTRS = ['hair', 'eyes', 'skin'] as const;

function hexValid(h: string): boolean {
  return /^#[0-9a-fA-F]{6}$/.test(h.trim());
}

export default function CharacterStudio({
  jobId,
  refs,
  characters,
  outfits,
  conflicts,
  canonicalLatest,
  onChanged,
  onError,
}: {
  jobId: string;
  refs: VisualRef[];
  characters: VisualCharacter[];
  outfits: VisualOutfit[];
  conflicts: VisualConflict[];
  canonicalLatest: Record<string, number>;
  onChanged: () => void;
  onError: (msg: string) => void;
}) {
  const { t } = useI18n();
  const [selected, setSelected] = useState<string | null>(characters[0]?.id ?? null);
  const [canonicalFor, setCanonicalFor] = useState<VisualCharacter | null>(null);
  const [assignFor, setAssignFor] = useState<VisualCharacter | null>(null);
  const [busy, setBusy] = useState(false);
  const [sugg, setSugg] = useState<{ suggestions: CharSuggestion[]; scannedPages: number; textBlocks: number } | null>(null);
  const [scanning, setScanning] = useState(false);

  const ch = characters.find((c) => c.id === selected) ?? null;
  const openConflicts = conflicts.filter((cf) => !cf.resolved);

  async function scanText() {
    setScanning(true);
    try {
      setSugg(await visualApi.suggestCharacters(jobId));
    } catch (e) {
      onError(t('studio.suggestErr') + String(e instanceof Error ? e.message : e));
    } finally {
      setScanning(false);
    }
  }

  async function createCharacter(name?: string) {
    setBusy(true);
    try {
      const { character } = await visualApi.createCharacter(jobId, name || t('visual.newCharName'));
      onChanged();
      setSelected(character.id);
    } catch (e) {
      onError(String(e instanceof Error ? e.message : e));
    } finally {
      setBusy(false);
    }
  }

  async function removeCharacter(c: VisualCharacter) {
    try {
      await visualApi.deleteCharacter(jobId, c.id);
      if (selected === c.id) setSelected(null);
      onChanged();
    } catch (e) {
      onError(String(e instanceof Error ? e.message : e));
    }
  }

  async function resolveConflict(cf: VisualConflict, choice: 'keep' | 'replace') {
    try {
      await visualApi.resolveConflict(jobId, cf.id, choice);
      onChanged();
    } catch (e) {
      onError(String(e instanceof Error ? e.message : e));
    }
  }

  return (
    <div className="flex flex-col gap-2 h-full min-h-0">
      <div className="flex items-center gap-1.5">
        {/* the workspace header already names this section — controls only */}
        <Button size="sm" variant="outline" className="ml-auto h-7 text-xs" disabled={scanning} onClick={() => void scanText()}>
          <Search className="size-3" />
          {scanning ? t('studio.suggestBusy') : t('visual.suggestScan')}
        </Button>
        <Button size="sm" variant="outline" className="h-7 text-xs" disabled={busy} onClick={() => void createCharacter()}>
          <Plus className="size-3" />
          {t('visual.newCharacter')}
        </Button>
      </div>

      {sugg && (
        <div className="rounded border border-pink-500/40 bg-pink-500/5 p-2 text-xs space-y-1.5">
          <div className="flex items-center gap-2">
            <span className="font-medium">{t('visual.suggestTitle')}</span>
            <span className="text-muted-foreground">
              {sugg.suggestions.length} · {sugg.scannedPages} {t('visual.suggestPagesUnit')} · {sugg.textBlocks} {t('visual.suggestBlocksUnit')}
            </span>
            <Button size="sm" variant="ghost" className="h-6 px-2 text-[11px] ml-auto" onClick={() => setSugg(null)}>
              <X className="size-3" />
            </Button>
          </div>
          <p className="text-[11px] text-muted-foreground">{t('visual.suggestHint')}</p>
          {!sugg.suggestions.length && <p className="text-[11px]">{t('visual.suggestEmpty')}</p>}
          <div className="grid sm:grid-cols-2 gap-1.5 max-h-44 overflow-y-auto pr-1">
            {sugg.suggestions.map((s) => (
              <div key={s.name} className="rounded border bg-background px-2 py-1.5">
                <div className="flex items-center gap-2">
                  <span className="font-medium">{s.name}</span>
                  <span className="text-[10px] text-muted-foreground">
                    ×{s.count} · {s.pages} {t('visual.suggestPagesUnit')}
                  </span>
                  {s.existingCharacterId ? (
                    <Button
                      size="sm"
                      variant="outline"
                      className="h-6 px-2 text-[11px] ml-auto"
                      onClick={() => setSelected(s.existingCharacterId as string)}
                    >
                      {t('visual.suggestExists')}
                    </Button>
                  ) : (
                    <Button
                      size="sm"
                      variant="outline"
                      className="h-6 px-2 text-[11px] ml-auto"
                      disabled={busy}
                      onClick={() => void createCharacter(s.name)}
                    >
                      {t('visual.suggestCreate')}
                    </Button>
                  )}
                </div>
                <div className="text-[10px] text-muted-foreground mt-0.5 break-all">{s.evidence}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {openConflicts.length > 0 && (
        <div className="rounded border border-amber-500/40 bg-amber-500/10 p-2 text-xs space-y-1.5">
          <div className="flex items-center gap-1.5 font-medium text-amber-700 dark:text-amber-400">
            <TriangleAlert className="size-3.5" />
            {t('visual.conflictsTitle')} ({openConflicts.length})
          </div>
          {openConflicts.map((cf) => {
            const who = characters.find((c) => c.id === cf.entity_id)?.name || cf.entity_id;
            const label =
              cf.key === 'hair'
                ? t('visual.attr.hair')
                : cf.key === 'eyes'
                  ? t('visual.attr.eyes')
                  : cf.key === 'skin'
                    ? t('visual.attr.skin')
                    : cf.key;
            return (
              <div key={cf.id} className="flex flex-wrap items-center gap-2">
                <span>
                  {who} · {label}
                </span>
                <span className="flex items-center gap-1">
                  <i className="inline-block size-3 rounded-sm border" style={{ background: cf.verified_hex }} />
                  {cf.verified_hex} <em className="text-muted-foreground">{t('visual.verified')}</em>
                </span>
                <span className="flex items-center gap-1">
                  <i className="inline-block size-3 rounded-sm border" style={{ background: cf.candidate_hex }} />
                  {cf.candidate_hex} <em className="text-muted-foreground">{t('visual.candidate')}</em>
                </span>
                <span className="flex gap-1 ml-auto">
                  <Button size="sm" variant="outline" className="h-6 px-2 text-[11px]" onClick={() => void resolveConflict(cf, 'keep')}>
                    {t('visual.keepVerified')}
                  </Button>
                  <Button size="sm" variant="outline" className="h-6 px-2 text-[11px]" onClick={() => void resolveConflict(cf, 'replace')}>
                    {t('visual.useCandidate')}
                  </Button>
                </span>
              </div>
            );
          })}
        </div>
      )}

      <div className="flex-1 min-h-0 grid md:grid-cols-[210px_1fr] gap-2 overflow-hidden">
        <div className="overflow-y-auto pr-0.5 space-y-1">
          {characters.map((c) => (
            <button
              key={c.id}
              className={`w-full text-left rounded border px-2 py-1.5 text-xs hover:bg-accent ${selected === c.id ? 'border-pink-500 bg-pink-500/5' : ''}`}
              onClick={() => setSelected(c.id)}
            >
              <div className="font-medium">{c.name}</div>
              <div className="text-[10px] text-muted-foreground">
                {outfits.filter((o) => o.character_id === c.id).length} {t('visual.outfits')}
                {canonicalLatest[c.id] ? ` · canon v${canonicalLatest[c.id]}` : ''}
              </div>
            </button>
          ))}
          {!characters.length && (
            <p className="text-[11px] text-muted-foreground p-1">{t('visual.noCharacters')}</p>
          )}
        </div>

        <div className="overflow-y-auto pr-1">
          {ch ? (
            <CharacterEditor
              key={ch.id}
              jobId={jobId}
              ch={ch}
              refs={refs}
              outfits={outfits.filter((o) => o.character_id === ch.id)}
              onChanged={onChanged}
              onError={onError}
              onRemove={() => void removeCharacter(ch)}
              onCanonical={() => setCanonicalFor(ch)}
              onAssign={() => setAssignFor(ch)}
            />
          ) : (
            <p className="text-xs text-muted-foreground p-2">{t('visual.selectCharacter')}</p>
          )}
        </div>
      </div>

      {canonicalFor && (
        <CanonicalDialog
          jobId={jobId}
          ch={canonicalFor}
          refs={refs}
          outfits={outfits.filter((o) => o.character_id === canonicalFor.id)}
          onClose={() => setCanonicalFor(null)}
          onDone={() => {
            setCanonicalFor(null);
            onChanged();
          }}
          onError={onError}
        />
      )}
      {assignFor && (
        <AssignRefsDialog
          jobId={jobId}
          ch={assignFor}
          refs={refs}
          characters={characters}
          onClose={() => setAssignFor(null)}
          onDone={() => {
            setAssignFor(null);
            onChanged();
          }}
          onError={onError}
        />
      )}
    </div>
  );
}

function CharacterEditor({
  jobId,
  ch,
  refs,
  outfits,
  onChanged,
  onError,
  onRemove,
  onCanonical,
  onAssign,
}: {
  jobId: string;
  ch: VisualCharacter;
  refs: VisualRef[];
  outfits: VisualOutfit[];
  onChanged: () => void;
  onError: (msg: string) => void;
  onRemove: () => void;
  onCanonical: () => void;
  onAssign: () => void;
}) {
  const { t } = useI18n();
  const [name, setName] = useState(ch.name);
  const [notes, setNotes] = useState(ch.notes);
  const [attrs, setAttrs] = useState<Record<string, { status: AttrStatus; hex: string }>>(() => {
    const out: Record<string, { status: AttrStatus; hex: string }> = {};
    for (const k of [...STD_ATTRS, ...Object.keys(ch.attributes)]) {
      const a = ch.attributes[k];
      out[k] = { status: a?.status ?? 'unknown', hex: a?.hex ?? '' };
    }
    return out;
  });
  const [newKey, setNewKey] = useState('');
  const [saving, setSaving] = useState(false);

  const keys = useMemo(() => Object.keys(attrs), [attrs]);
  const charRefs = refs.filter((r) => r.character_id === ch.id);

  function setAttr(key: string, patch: Partial<{ status: AttrStatus; hex: string }>) {
    setAttrs((prev) => ({ ...prev, [key]: { ...prev[key], ...patch } }));
  }

  async function save() {
    setSaving(true);
    try {
      const payload = Object.entries(attrs)
        .filter(([k]) => k.trim())
        .map(([k, v]) => ({
          key: k,
          status: v.status,
          hex: v.status !== 'unknown' ? v.hex : undefined,
        }));
      for (const row of payload) {
        if (row.status !== 'unknown' && (!row.hex || !hexValid(row.hex))) {
          onError(t('visual.needHex'));
          setSaving(false);
          return;
        }
      }
      await visualApi.updateCharacter(jobId, ch.id, { name, notes, attributes: payload });
      onChanged();
    } catch (e) {
      onError(String(e instanceof Error ? e.message : e));
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="space-y-3 text-xs">
      <div className="flex flex-wrap items-center gap-1.5">
        <Input className="h-7 w-40 text-xs" value={name} onChange={(e) => setName(e.target.value)} />
        <Input className="h-7 flex-1 min-w-40 text-xs" value={notes} onChange={(e) => setNotes(e.target.value)} placeholder={t('visual.charNotesPlaceholder')} />
        <Button size="sm" className="h-7 text-xs" disabled={saving} onClick={() => void save()}>
          <Check className="size-3" />
          {t('common.save')}
        </Button>
        <Button size="sm" variant="outline" className="h-7 text-xs" onClick={onAssign}>
          <Link2 className="size-3" />
          {t('visual.assignRefs')}
        </Button>
        <Button size="sm" variant="outline" className="h-7 text-xs" onClick={onCanonical}>
          <Sparkles className="size-3" />
          {t('visual.buildCanonical')}
        </Button>
        <Button size="sm" variant="ghost" className="h-7 text-xs text-red-500" onClick={onRemove}>
          <Trash2 className="size-3" />
        </Button>
      </div>

      <div className="space-y-1.5">
        <Label className="text-[11px] font-semibold">{t('visual.colorAttributes')}</Label>
        {keys.map((key) => {
          const a = attrs[key];
          const stored = ch.attributes[key];
          return (
            <div key={key} className="flex flex-wrap items-center gap-1.5">
              <span className="w-24 text-[11px]">
                {key === 'hair' ? t('visual.attr.hair') : key === 'eyes' ? t('visual.attr.eyes') : key === 'skin' ? t('visual.attr.skin') : key}
              </span>
              <Select value={a.status} onValueChange={(v) => setAttr(key, { status: v as AttrStatus })}>
                <SelectTrigger className="h-6 w-24 text-[11px]">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {ATTR_STATUSES.map((s) => (
                    <SelectItem key={s} value={s}>
                      {t(`visual.status.${s}`)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <input
                type="color"
                className="size-6 rounded border bg-transparent cursor-pointer"
                value={hexValid(a.hex) ? a.hex : '#888888'}
                onChange={(e) => setAttr(key, { hex: e.target.value.toUpperCase(), status: a.status === 'unknown' ? 'inferred' : a.status })}
              />
              <Input className="h-6 w-24 text-[11px] font-mono" value={a.hex} placeholder="#RRGGBB" onChange={(e) => setAttr(key, { hex: e.target.value.toUpperCase() })} />
              {stored?.status && stored.status !== 'unknown' && (
                <span className="text-[10px] text-muted-foreground">
                  {t(`visual.status.${stored.status}`)}
                  {stored.source_ref_id ? ` · #${stored.source_ref_id.slice(0, 10)}` : ''}
                </span>
              )}
              {!STD_ATTRS.includes(key as (typeof STD_ATTRS)[number]) && (
                <Button
                  size="sm"
                  variant="ghost"
                  className="h-6 px-1"
                  title={t('studio.attrDelete')}
                  aria-label={t('studio.attrDelete')}
                  onClick={() => setAttrs(({ [key]: _, ...rest }) => rest)}
                >
                  <X className="size-3" />
                </Button>
              )}
            </div>
          );
        })}
        <div className="flex items-center gap-1.5">
          <Input className="h-6 w-32 text-[11px]" placeholder={t('visual.customAttrKey')} value={newKey} onChange={(e) => setNewKey(e.target.value)} />
          <Button
            size="sm"
            variant="ghost"
            className="h-6 text-[11px]"
            disabled={!newKey.trim()}
            onClick={() => {
              const k = newKey.trim().toLowerCase().replace(/\s+/g, '_');
              setAttrs((prev) => ({ ...prev, [k]: { status: 'unknown', hex: '' } }));
              setNewKey('');
            }}
          >
            <Plus className="size-3" />
            {t('visual.addAttr')}
          </Button>
        </div>
        <p className="text-[10px] text-muted-foreground">{t('visual.statusHint')}</p>
      </div>

      {charRefs.length > 0 && (
        <div>
          <Label className="text-[11px] font-semibold">{t('visual.charRefs')}</Label>
          <div className="flex flex-wrap gap-1.5 mt-1">
            {charRefs.slice(0, 8).map((r) => (
              <div key={r.id} className="w-20 rounded border overflow-hidden">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={refImageUrl(jobId, r.id)} alt={r.id} className="h-20 w-20 object-cover" loading="lazy" />
                {r.palette.length > 0 && (
                  <div className="p-1">
                    <PaletteChips palette={r.palette} />
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      <OutfitList jobId={jobId} characterId={ch.id} outfits={outfits} refs={refs} onChanged={onChanged} onError={onError} />
    </div>
  );
}

function OutfitList({
  jobId,
  characterId,
  outfits,
  refs,
  onChanged,
  onError,
}: {
  jobId: string;
  characterId: string;
  outfits: VisualOutfit[];
  refs: VisualRef[];
  onChanged: () => void;
  onError: (msg: string) => void;
}) {
  const { t } = useI18n();

  async function addOutfit() {
    try {
      await visualApi.createOutfit(jobId, { characterId, name: t('visual.newOutfitName') });
      onChanged();
    } catch (e) {
      onError(String(e instanceof Error ? e.message : e));
    }
  }

  return (
    <div className="space-y-2">
      <div className="flex items-center gap-1.5">
        <Label className="text-[11px] font-semibold">{t('visual.outfits')}</Label>
        <Button size="sm" variant="ghost" className="h-6 text-[11px]" onClick={() => void addOutfit()}>
          <Plus className="size-3" />
          {t('visual.addOutfit')}
        </Button>
      </div>
      {outfits.map((o) => (
        <OutfitEditor key={o.id} jobId={jobId} outfit={o} refs={refs} onChanged={onChanged} onError={onError} />
      ))}
    </div>
  );
}

const GAR_NONE = '__none__';

function OutfitEditor({
  jobId,
  outfit,
  refs,
  onChanged,
  onError,
}: {
  jobId: string;
  outfit: VisualOutfit;
  refs: VisualRef[];
  onChanged: () => void;
  onError: (msg: string) => void;
}) {
  const { t } = useI18n();
  const [name, setName] = useState(outfit.name);
  const [sceneNotes, setSceneNotes] = useState(outfit.scene_notes);
  const [garments, setGarments] = useState<Garment[]>(outfit.garments);
  const [openAttrs, setOpenAttrs] = useState<Record<number, boolean>>({});
  const [saving, setSaving] = useState(false);
  const [confirming, setConfirming] = useState(false);
  // Pre-clothing-layer outfits were authored by hand — treat them as
  // confirmed. Only machine suggestions arrive as candidates needing
  // review, and confirming one is always an explicit click.
  const confirmed = (outfit.status ?? 'confirmed') === 'confirmed';

  function setGarment(i: number, patch: Partial<Garment>) {
    setGarments((prev) => prev.map((g, j) => (j === i ? { ...g, ...patch } : g)));
  }

  function setGAttr(i: number, key: string, patch: Partial<GarmentAttr>) {
    setGarments((prev) =>
      prev.map((g, j) => {
        if (j !== i) return g;
        const attrs = { ...(g.attrs ?? {}) };
        const base = attrs[key] ?? { status: 'unknown' as AttrStatus };
        attrs[key] = { ...base, ...patch };
        return { ...g, attrs };
      }),
    );
  }

  async function save() {
    for (const g of garments) {
      if (g.status !== 'unknown' && (!g.hex || !hexValid(g.hex))) {
        onError(t('visual.needHex'));
        return;
      }
    }
    // A blank attribute row is absence, never a value: unresolved slots
    // stay absent and the server keeps them unknown (never guessed).
    const cleaned = garments.map((g) => {
      const attrs: Record<string, GarmentAttr> = {};
      for (const [k, a] of Object.entries(g.attrs ?? {})) {
        const v = (a.value ?? '').trim();
        if (v) attrs[k] = { ...a, value: v };
      }
      return { ...g, attrs };
    });
    setSaving(true);
    try {
      await visualApi.updateOutfit(jobId, outfit.id, { name, sceneNotes, garments: cleaned });
      onChanged();
    } catch (e) {
      onError(String(e instanceof Error ? e.message : e));
    } finally {
      setSaving(false);
    }
  }

  async function confirmOutfit() {
    if (confirming) return;
    setConfirming(true);
    try {
      await visualApi.updateOutfit(jobId, outfit.id, { status: 'confirmed' });
      onChanged();
    } catch (e) {
      onError(String(e instanceof Error ? e.message : e));
    } finally {
      setConfirming(false);
    }
  }

  async function remove() {
    if (!(await confirmAction(t('studio.outfitDeleteConfirm')))) return;
    try {
      await visualApi.deleteOutfit(jobId, outfit.id);
      onChanged();
    } catch (e) {
      onError(String(e instanceof Error ? e.message : e));
    }
  }

  return (
    <div className="rounded border p-2 space-y-1.5">
      <div className="flex flex-wrap items-center gap-1.5">
        <Input className="h-6 w-36 text-[11px]" value={name} onChange={(e) => setName(e.target.value)} />
        <span
          className={
            confirmed
              ? 'rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] text-emerald-500'
              : 'rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] text-amber-500'
          }
        >
          {confirmed ? t('studio.confirmed') : t('cloth.candidate')}
        </span>
        {!confirmed && (
          <Button
            size="sm"
            variant="ghost"
            className="h-6 text-[11px]"
            disabled={confirming}
            title={t('studio.confirmAll')}
            onClick={() => void confirmOutfit()}
          >
            <Check className="size-3" />
            {confirming ? t('common.busy') : t('studio.confirmAll')}
          </Button>
        )}
        <Input className="h-6 flex-1 min-w-32 text-[11px]" value={sceneNotes} onChange={(e) => setSceneNotes(e.target.value)} placeholder={t('visual.sceneNotesPlaceholder')} />
        <Button size="sm" className="h-6 text-[11px]" disabled={saving} onClick={() => void save()}>
          <Check className="size-3" />
          {t('common.save')}
        </Button>
        <Button
          size="sm"
          variant="ghost"
          className="h-6 px-1 text-[11px] text-red-500"
          title={t('studio.outfitDeleteConfirm')}
          aria-label={t('studio.outfitDeleteConfirm')}
          onClick={() => void remove()}
        >
          <Trash2 className="size-3" />
        </Button>
      </div>
      {garments.map((g, i) => {
        const linked = g.gid ? refs.filter((r) => r.garment_id === g.gid) : [];
        const filledAttrs = Object.values(g.attrs ?? {}).filter((a) => (a.value ?? '').trim()).length;
        return (
          <div key={g.gid ?? i} className="space-y-1">
            <div className="flex flex-wrap items-center gap-1.5">
              <Select
                value={g.category ?? GAR_NONE}
                onValueChange={(v) => setGarment(i, { category: v === GAR_NONE ? undefined : (v as GarmentCategory) })}
              >
                <SelectTrigger className="h-6 w-28 text-[11px]">
                  <SelectValue placeholder={t('cloth.category')} />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value={GAR_NONE}>—</SelectItem>
                  {GARMENT_CATEGORIES.map((c) => (
                    <SelectItem key={c} value={c}>
                      {t(`cloth.cat.${c}`)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <Input className="h-6 w-28 text-[11px]" value={g.name} onChange={(e) => setGarment(i, { name: e.target.value })} placeholder={t('visual.garmentName')} />
              <Input
                className="h-6 w-28 text-[11px]"
                value={g.subtype ?? ''}
                onChange={(e) => setGarment(i, { subtype: e.target.value })}
                placeholder={t('cloth.subtype')}
              />
              <Select value={g.status} onValueChange={(v) => setGarment(i, { status: v as AttrStatus })}>
                <SelectTrigger className="h-6 w-24 text-[11px]">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {ATTR_STATUSES.map((s) => (
                    <SelectItem key={s} value={s}>
                      {t(`visual.status.${s}`)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <input
                type="color"
                className="size-6 rounded border bg-transparent cursor-pointer"
                value={hexValid(g.hex || '') ? g.hex! : '#888888'}
                onChange={(e) => setGarment(i, { hex: e.target.value.toUpperCase(), status: g.status === 'unknown' ? 'inferred' : g.status })}
              />
              <Input className="h-6 w-24 text-[11px] font-mono" value={g.hex || ''} placeholder="#RRGGBB" onChange={(e) => setGarment(i, { hex: e.target.value.toUpperCase() })} />
              <Button size="sm" variant="ghost" className="h-6 text-[10px]" onClick={() => setOpenAttrs((p) => ({ ...p, [i]: !p[i] }))}>
                {openAttrs[i] ? <ChevronDown className="size-3" /> : <ChevronRight className="size-3" />}
                {t('cloth.attrs')}
                {filledAttrs > 0 && ` (${filledAttrs})`}
              </Button>
              <Button
                size="sm"
                variant="ghost"
                className="h-6 px-1"
                title={t('studio.garmentDelete')}
                aria-label={t('studio.garmentDelete')}
                onClick={() => setGarments((prev) => prev.filter((_, j) => j !== i))}
              >
                <X className="size-3" />
              </Button>
            </div>
            {linked.length > 0 && (
              <div className="flex items-center gap-1 pl-1">
                <span className="text-[9px] text-muted-foreground">{t('cloth.linkedRefs')}</span>
                {linked.slice(0, 8).map((r) => (
                  <img
                    key={r.id}
                    src={refImageUrl(jobId, r.id)}
                    alt={r.id}
                    className="size-8 rounded border object-cover"
                    loading="lazy"
                    // eslint-disable-next-line @next/next/no-img-element
                  />
                ))}
              </div>
            )}
            {openAttrs[i] && (
              <div className="pl-2 space-y-1 border-l">
                {GARMENT_ATTR_KEYS.map((k) => {
                  const a = g.attrs?.[k];
                  return (
                    <div key={k} className="flex flex-wrap items-center gap-1.5">
                      <span className="w-36 text-[10px] text-muted-foreground">{t(`cloth.attr.${k}`)}</span>
                      <Input
                        className="h-6 w-40 text-[11px]"
                        value={a?.value ?? ''}
                        onChange={(e) => setGAttr(i, k, { value: e.target.value })}
                        placeholder="—"
                      />
                      <Select
                        value={(a?.status ?? 'unknown') as AttrStatus}
                        onValueChange={(v) => setGAttr(i, k, { status: v as AttrStatus })}
                      >
                        <SelectTrigger className="h-6 w-24 text-[11px]">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          {ATTR_STATUSES.map((s) => (
                            <SelectItem key={s} value={s}>
                              {t(`visual.status.${s}`)}
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>
                      {a?.confidence != null && (
                        <span className="text-[9px] text-muted-foreground">{Math.round(a.confidence * 100)}%</span>
                      )}
                    </div>
                  );
                })}
                <p className="text-[10px] text-muted-foreground">{t('cloth.attrNote')}</p>
              </div>
            )}
          </div>
        );
      })}
      <Button size="sm" variant="ghost" className="h-6 text-[11px]" onClick={() => setGarments((prev) => [...prev, { name: '', status: 'unknown', notes: '' }])}>
        <Plus className="size-3" />
        {t('visual.addGarment')}
      </Button>
      <p className="text-[10px] text-muted-foreground">{t('visual.outfitHint')}</p>
    </div>
  );
}

function CanonicalDialog({
  jobId,
  ch,
  refs,
  outfits,
  onClose,
  onDone,
  onError,
}: {
  jobId: string;
  ch: VisualCharacter;
  refs: VisualRef[];
  outfits: VisualOutfit[];
  onClose: () => void;
  onDone: () => void;
  onError: (msg: string) => void;
}) {
  const { t } = useI18n();
  const candidates = refs.filter((r) => r.category !== 'page' || r.character_id === ch.id);
  const [picked, setPicked] = useState<Set<string>>(
    () => new Set(refs.filter((r) => r.character_id === ch.id).slice(0, 6).map((r) => r.id)),
  );
  const [outfitId, setOutfitId] = useState<string>('__none__');
  const [busy, setBusy] = useState(false);

  async function build() {
    setBusy(true);
    try {
      await visualApi.buildCanonical(jobId, {
        characterId: ch.id,
        outfitId: outfitId === '__none__' ? undefined : outfitId,
        refIds: Array.from(picked),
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
      <DialogContent className="sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle className="text-base">
            {t('visual.canonicalTitle')} — {ch.name}
          </DialogTitle>
        </DialogHeader>
        <p className="text-[11px] text-muted-foreground">{t('visual.canonicalHint')}</p>
        <div className="grid grid-cols-[1fr_180px] gap-3">
          <div className="max-h-[45vh] overflow-y-auto pr-1 space-y-1">
            {candidates.map((r) => (
              <label key={r.id} className="flex items-center gap-2 text-xs rounded border p-1.5 cursor-pointer hover:bg-accent">
                <input
                  type="checkbox"
                  className="accent-pink-500"
                  checked={picked.has(r.id)}
                  onChange={(e) => {
                    setPicked((prev) => {
                      const next = new Set(prev);
                      if (e.target.checked) next.add(r.id);
                      else next.delete(r.id);
                      return next;
                    });
                  }}
                />
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={refImageUrl(jobId, r.id)} alt={r.id} className="h-12 w-12 object-cover rounded" loading="lazy" />
                <span className="min-w-0">
                  <span className="block">{t(`visual.cat.${r.category}`)}</span>
                  <span className="block text-[10px] text-muted-foreground truncate">{r.notes || r.id}</span>
                </span>
              </label>
            ))}
            {!candidates.length && <p className="text-[11px] text-muted-foreground">{t('visual.noCandidates')}</p>}
          </div>
          <div className="space-y-2 text-xs">
            <Label>{t('visual.outfit')}</Label>
            <Select value={outfitId} onValueChange={setOutfitId}>
              <SelectTrigger className="h-7 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="__none__">{t('visual.noOutfit')}</SelectItem>
                {outfits.map((o) => (
                  <SelectItem key={o.id} value={o.id}>
                    {o.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <p className="text-[10px] text-muted-foreground">{t('visual.canonicalMax')}</p>
            <Button
              size="sm"
              className="h-7 text-xs"
              disabled={busy || picked.size === 0 || picked.size > 6}
              title={picked.size >= 1 && picked.size <= 6 ? undefined : t('visual.canonicalCap')}
              onClick={() => void build()}
            >
              <Sparkles className="size-3" />
              {busy ? t('visual.building') : t('visual.buildCanonical')}
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}

// ---- assign references to this character (merge existing refs en masse) ----
// Ticking a reference links it to this profile; unticking one that currently
// belongs to it unlinks it. References owned by another character move over
// only when you tick them — nothing is reassigned behind your back.

function AssignRefsDialog({
  jobId,
  ch,
  refs,
  characters,
  onClose,
  onDone,
  onError,
}: {
  jobId: string;
  ch: VisualCharacter;
  refs: VisualRef[];
  characters: VisualCharacter[];
  onClose: () => void;
  onDone: () => void;
  onError: (msg: string) => void;
}) {
  const { t } = useI18n();
  const initial = useMemo(
    () => new Set(refs.filter((r) => r.character_id === ch.id).map((r) => r.id)),
    [refs, ch.id],
  );
  const [picked, setPicked] = useState<Set<string>>(() => new Set(initial));
  const [busy, setBusy] = useState(false);

  const ownerName = (id?: string) => characters.find((c) => c.id === id)?.name || '';

  async function submit() {
    setBusy(true);
    try {
      const add = [...picked].filter((id) => !initial.has(id));
      const remove = [...initial].filter((id) => !picked.has(id));
      if (add.length) await visualApi.assignRefs(jobId, { refIds: add, characterId: ch.id });
      if (remove.length) await visualApi.assignRefs(jobId, { refIds: remove });
      onDone();
    } catch (e) {
      onError(String(e instanceof Error ? e.message : e));
      setBusy(false);
    }
  }

  return (
    <Dialog open onOpenChange={(o) => !o && onClose()}>
      <DialogContent className="sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle>
            {t('visual.assignTitle')} — {ch.name}
          </DialogTitle>
        </DialogHeader>
        <p className="text-[11px] text-muted-foreground">{t('visual.assignHint')}</p>
        <div className="max-h-[50vh] overflow-y-auto pr-1 grid sm:grid-cols-2 gap-1.5">
          {refs.map((r) => (
            <label
              key={r.id}
              className={`flex items-center gap-2 rounded border p-1.5 text-xs cursor-pointer ${
                picked.has(r.id) ? 'border-pink-500 bg-pink-500/5' : ''
              }`}
            >
              <input
                type="checkbox"
                className="size-3.5 accent-pink-500"
                checked={picked.has(r.id)}
                onChange={() =>
                  setPicked((prev) => {
                    const next = new Set(prev);
                    if (next.has(r.id)) next.delete(r.id);
                    else next.add(r.id);
                    return next;
                  })
                }
              />
              <img
                src={refImageUrl(jobId, r.id)}
                alt={r.id}
                loading="lazy"
                className="size-10 object-contain rounded bg-muted"
              />
              <span className="min-w-0">
                <span className="block truncate">{r.notes || r.id}</span>
                <span className="block text-[10px] text-muted-foreground">
                  {ownerName(r.character_id) || t('visual.noCharacter')}
                </span>
              </span>
            </label>
          ))}
          {!refs.length && <p className="text-[11px] text-muted-foreground">{t('visual.empty')}</p>}
        </div>
        <div className="flex justify-end gap-2">
          <Button size="sm" variant="outline" onClick={onClose}>
            {t('common.close')}
          </Button>
          <Button size="sm" disabled={busy} onClick={() => void submit()}>
            {t('visual.assignSubmit')}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
