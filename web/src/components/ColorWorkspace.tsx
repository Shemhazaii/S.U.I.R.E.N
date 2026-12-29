'use client';

// Manga Coloring Workspace (spec Part 10/14.4): one page, the project's
// verified profiles, and the fixed FLUX.2-klein-base-9B + manga
// colorization LoRA run. Generations land in colorout/ as independent
// files — the page background only changes when the user presses
// Accept, and the previous background is backed up first.

import { useCallback, useEffect, useMemo, useState } from 'react';
import { AlertTriangle, Check, ImageIcon, RefreshCw, Sparkles, X } from 'lucide-react';

import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { ExperimentalNote } from '@/components/ui/experimental';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { useI18n } from '@/lib/i18n';
import { confirmAction } from '@/lib/native';
import {
  coloroutUrl,
  refImageUrl,
  visualApi,
  type ColorJob,
  type VisualCharacter,
  type VisualOutfit,
  type VisualRef,
} from '@/lib/visual';

const NONE = '__none__';

function fmtClock(s: number): string {
  const m = Math.floor(s / 60);
  return `${m}:${String(s % 60).padStart(2, '0')}`;
}

export default function ColorWorkspace({
  jobId,
  page,
  bgSrc,
  refs,
  characters,
  outfits,
  canonicalLatest,
  colorJobs,
  onApplied,
  onError,
}: {
  jobId: string;
  page: string;
  bgSrc: string;
  refs: VisualRef[];
  characters: VisualCharacter[];
  outfits: VisualOutfit[];
  canonicalLatest: Record<string, number>;
  colorJobs: ColorJob[];
  onApplied: () => void;
  onError: (msg: string) => void;
}) {
  const { t } = useI18n();
  const [charIds, setCharIds] = useState<string[]>([]);
  const [outfitByChar, setOutfitByChar] = useState<Record<string, string>>({});
  const [pickedRefs, setPickedRefs] = useState<Set<string>>(new Set());
  const [autoRefs, setAutoRefs] = useState(true);
  const [prompt, setPrompt] = useState('');
  const [loraWeight, setLoraWeight] = useState(1.0);
  const [steps, setSteps] = useState(20);
  // cfg 1, not 5: measured on this stack, cfg<=1 halves sampling because
  // sd.cpp skips the unconditional branch (71 s vs 134 s for one 640x896
  // page on an RTX 5060) and the render came out 2.3% RMSE from the cfg-5
  // render with no hue drift. The service default is 1.0 too — the slider
  // used to start at 5 and quietly double the wait.
  const [cfg, setCfg] = useState(1.0);
  const [seed, setSeed] = useState(0);
  const [colorLock, setColorLock] = useState(true);
  const [panels, setPanels] = useState(true);
  const [chainRef, setChainRef] = useState(true);
  const [busy, setBusy] = useState(false);
  // The colouring POST blocks for the whole generation (1-5 minutes), so the
  // workspace must show that work is happening: elapsed clock + an honest
  // estimate, or the user reads a frozen card as a dead app.
  const [startedAt, setStartedAt] = useState<number | null>(null);
  const [elapsedS, setElapsedS] = useState(0);
  const [lastError, setLastError] = useState<string | null>(null);
  const [lastJob, setLastJob] = useState<ColorJob | null>(null);
  const [compare, setCompare] = useState<string | null>(null); // output file being compared

  useEffect(() => {
    if (!busy || startedAt === null) return;
    const tick = () => setElapsedS(Math.floor((Date.now() - startedAt) / 1000));
    tick();
    const id = setInterval(tick, 1000);
    return () => clearInterval(id);
  }, [busy, startedAt]);

  const pageJobs = useMemo(
    () => colorJobs.filter((j) => j.page === String(page)),
    [colorJobs, page],
  );
  const job = lastJob ?? pageJobs[pageJobs.length - 1] ?? null;
  // The project may have moved on underneath us (another colouring run
  // finished this page): if our held job is no longer in the refreshed list,
  // say so instead of silently Accept/Reject against a stale background.
  const stale = lastJob !== null && colorJobs.length > 0 && !colorJobs.some((j) => j.id === lastJob.id);

  const outfitsFor = useCallback(
    (chId: string) => outfits.filter((o) => o.character_id === chId),
    [outfits],
  );

  // Reference auto-selection: the latest canonical board of every
  // selected character, falling back to that character's own references
  // (Part 7.2 — only characters actually in the task).
  useEffect(() => {
    if (!autoRefs) return;
    const next = new Set<string>();
    for (const cid of charIds) {
      const own = refs.filter((r) => r.character_id === cid);
      const canon = own.find((r) => r.notes.startsWith('canonical v'));
      if (canon) next.add(canon.id);
      else for (const r of own.slice(0, 3)) next.add(r.id);
    }
    setPickedRefs(next);
  }, [charIds, refs, autoRefs, canonicalLatest]);

  function toggleChar(id: string) {
    setCharIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  }

  function buildPromptFromSelection() {
    const lines: string[] = [
      'mngclranm',
      'Colorize the black-and-white manga page, following the character colors and outfit colors shown in the reference image.',
    ];
    for (const cid of charIds) {
      const c = characters.find((x) => x.id === cid);
      if (!c) continue;
      lines.push(`${c.name}:`);
      for (const key of ['hair', 'eyes', 'skin']) {
        const a = c.attributes[key];
        if (a?.hex && a.status !== 'unknown') lines.push(`- ${key}: ${a.hex}`);
      }
      const ofId = outfitByChar[cid];
      const o = ofId && ofId !== NONE ? outfits.find((x) => x.id === ofId) : undefined;
      if (o) {
        lines.push(`- outfit "${o.name}":`);
        for (const g of o.garments) if (g.hex && g.status !== 'unknown') lines.push(`- ${g.name}: ${g.hex}`);
      }
    }
    lines.push('Lighting, highlights and shadows may vary naturally, but the base colors above must not change.');
    if (colorLock) lines.push('Do not reinterpret or swap clothing, hair or accessory colors; keep the established palette.');
    lines.push('Preserve the original line art, composition and screen tones.');
    setPrompt(lines.join('\n'));
  }

  function fail(e: unknown) {
    const msg = String(e instanceof Error ? e.message : e);
    // Inline AND toast: the toast auto-dismisses, but the engine's own refusal
    // ("klein coloring needs at least 1200 MiB free…") has to stay on screen
    // long enough for the user to act on it.
    setLastError(msg);
    onError(msg);
  }

  async function generate() {
    if (pickedRefs.size === 0 || pickedRefs.size > 6) {
      fail(t('color.needRefs'));
      return;
    }
    setLastError(null);
    setBusy(true);
    setStartedAt(Date.now());
    try {
      const { colorJob } = await visualApi.createColorJob(jobId, {
        page: String(page),
        characterIds: charIds,
        outfitIds: Object.values(outfitByChar).filter((v) => v !== NONE),
        referenceIds: Array.from(pickedRefs),
        prompt: prompt || undefined,
        loraWeight,
        steps,
        cfg,
        seed,
        colorLock,
        panels,
        chainRef,
      });
      setLastJob(colorJob);
      onApplied();
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
      setStartedAt(null);
    }
  }

  async function act(kind: 'accept' | 'reject', outputIndex: number) {
    if (!job) return;
    // Accept replaces the page's live background (the previous one is copied
    // to colorout/pre-<page>-<ts>.png) and Reject marks an output unused —
    // both were one click away with no way back from the click itself.
    if (!(await confirmAction(kind === 'accept' ? t('color.acceptConfirm') : t('color.rejectConfirm')))) return;
    setBusy(true);
    try {
      if (kind === 'accept') {
        const { colorJob } = await visualApi.acceptColorOutput(jobId, job.id, outputIndex);
        setLastJob(colorJob);
        onApplied();
      } else {
        const { colorJob } = await visualApi.rejectColorOutput(jobId, job.id, outputIndex);
        setLastJob(colorJob);
      }
      setCompare(null);
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
    }
  }

  async function regenerate() {
    if (!job) return;
    setLastError(null);
    setBusy(true);
    setStartedAt(Date.now());
    try {
      const { colorJob } = await visualApi.regenerateColorJob(jobId, job.id, { seed, loraWeight, prompt: prompt || undefined, panels, chainRef });
      setLastJob(colorJob);
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
      setStartedAt(null);
    }
  }

  return (
    <div className="flex flex-col gap-2 h-full min-h-0">
      <div className="flex items-center gap-1.5">
        {/* title, page and the EXPERIMENTAL badge live in the workspace
            header; this row keeps only what the run card needs to read */}
        <span className="ml-auto text-[10px] text-muted-foreground">{t('color.model')}</span>
      </div>

      <div className="flex-1 min-h-0 grid lg:grid-cols-[1fr_330px] gap-2 overflow-hidden">
        {/* target + outputs */}
        <div className="flex flex-col gap-2 min-h-0 overflow-y-auto pr-1">
          {stale && (
            <div className="flex items-start gap-1.5 rounded border border-amber-500/40 bg-amber-500/10 p-2 text-[11px] text-amber-700 dark:text-amber-400">
              <AlertTriangle className="size-3.5 shrink-0 mt-0.5" />
              <span className="min-w-0 break-words">{t('color.staleJob')}</span>
            </div>
          )}
          {lastError && (
            <div
              role="alert"
              className="flex items-start gap-1.5 rounded border border-destructive/40 bg-destructive/10 p-2 text-[11px] text-destructive"
            >
              <AlertTriangle className="size-3.5 shrink-0 mt-0.5" />
              <span className="min-w-0 break-words">{lastError}</span>
            </div>
          )}
          {busy && (
            <div className="rounded border bg-accent/40 p-2 space-y-1">
              <div className="flex items-center gap-1.5 text-[11px]">
                <Sparkles className="size-3.5 animate-pulse" />
                <span className="font-medium">{t('color.running')}</span>
                <span className="ml-auto tabular-nums" aria-live="polite">
                  {fmtClock(elapsedS)}
                </span>
              </div>
              <p className="text-[10px] leading-snug text-muted-foreground">
                {panels ? t('color.etaPanels') : t('color.etaWhole')}
              </p>
            </div>
          )}
          <div className="rounded border bg-muted grid place-items-center p-1">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={compare ? coloroutUrl(jobId, compare) : bgSrc}
              alt={`p${page}`}
              className="max-h-[52vh] w-auto object-contain"
            />
          </div>
          {job && job.outputs.length > 0 && (
            <div className="space-y-1.5">
              <Label className="text-[11px] font-semibold">{t('color.outputs')}</Label>
              <div className="flex flex-wrap gap-2">
                {job.outputs.map((o, i) => (
                  <div key={o.file} className="w-36 rounded border overflow-hidden text-[10px]">
                    <div className="grid grid-cols-2">
                      <button className="relative" onClick={() => setCompare(compare === o.file ? null : o.file)} title={t('color.compare')}>
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img src={coloroutUrl(jobId, o.file)} alt={o.file} className="h-24 w-full object-cover" loading="lazy" />
                      </button>
                      <button className="relative" onClick={() => setCompare(null)} title={t('editor.original')}>
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img src={bgSrc} alt="asli" className="h-24 w-full object-cover" loading="lazy" />
                      </button>
                    </div>
                    <div className="p-1.5 space-y-1">
                      <div className="flex items-center gap-1 text-muted-foreground">
                        #{i + 1}
                        <span className={`rounded px-1 ${o.status === 'accepted' ? 'bg-emerald-500/15 text-emerald-600' : o.status === 'pending' ? 'bg-sky-500/15 text-sky-600' : 'bg-neutral-500/15'}`}>
                          {o.status === 'accepted'
                            ? t('color.st.accepted')
                            : o.status === 'pending'
                              ? t('color.st.pending')
                              : o.status === 'superseded'
                                ? t('color.st.superseded')
                                : t('color.st.rejected')}
                        </span>
                        <span>seed {o.seed}</span>
                        {o.elapsed_ms > 0 && (
                          <span title={t('color.genTime')}>{Math.round(o.elapsed_ms / 1000)} s</span>
                        )}
                      </div>
                      <div className="flex gap-1">
                        <Button
                          size="sm"
                          className="h-6 px-1.5 text-[11px]"
                          disabled={busy || o.status === 'accepted'}
                          title={t('color.acceptTitle')}
                          onClick={() => void act('accept', i)}
                        >
                          <Check className="size-3" />
                          {t('color.accept')}
                        </Button>
                        <Button
                          size="sm"
                          variant="outline"
                          className="h-6 px-1.5 text-[11px]"
                          disabled={busy}
                          title={t('color.rejectTitle')}
                          onClick={() => void act('reject', i)}
                        >
                          <X className="size-3" />
                          {t('color.reject')}
                        </Button>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
          {!job && (
            <p className="text-[11px] text-muted-foreground flex items-center gap-1.5">
              <ImageIcon className="size-3.5" />
              {t('color.empty')}
            </p>
          )}
        </div>

        {/* controls */}
        <div className="min-h-0 overflow-y-auto pr-0.5 space-y-2.5 text-xs">
          <div>
            <Label className="text-[11px] font-semibold">{t('color.characters')}</Label>
            <div className="flex flex-wrap gap-1 mt-1">
              {characters.map((c) => (
                <button
                  key={c.id}
                  className={`rounded-full border px-2 py-0.5 text-[11px] ${charIds.includes(c.id) ? 'border-pink-500 bg-pink-500/10 text-pink-600 dark:text-pink-400' : 'text-muted-foreground'}`}
                  onClick={() => toggleChar(c.id)}
                >
                  {c.name}
                  {canonicalLatest[c.id] ? ` · v${canonicalLatest[c.id]}` : ''}
                </button>
              ))}
              {!characters.length && <span className="text-[11px] text-muted-foreground">{t('visual.noCharacters')}</span>}
            </div>
          </div>

          {charIds.map((cid) => {
            const c = characters.find((x) => x.id === cid);
            const opts = outfitsFor(cid);
            if (!c || !opts.length) return null;
            return (
              <div key={cid} className="flex items-center gap-1.5">
                <span className="text-[11px] w-24 truncate">{c.name}</span>
                <Select
                  value={outfitByChar[cid] ?? NONE}
                  onValueChange={(v) => setOutfitByChar((prev) => ({ ...prev, [cid]: v }))}
                >
                  <SelectTrigger className="h-6 flex-1 text-[11px]">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value={NONE}>{t('color.autoOutfit')}</SelectItem>
                    {opts.map((o) => (
                      <SelectItem key={o.id} value={o.id}>
                        {o.name}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            );
          })}

          <div>
            <div className="flex items-center gap-1.5">
              <Label className="text-[11px] font-semibold">{t('color.refs')}</Label>
              <button className="text-[10px] text-muted-foreground underline" onClick={() => setAutoRefs(!autoRefs)}>
                {autoRefs ? t('color.autoOn') : t('color.autoOff')}
              </button>
              <span
                className={`ml-auto text-[10px] ${pickedRefs.size === 0 ? 'text-destructive' : pickedRefs.size >= 6 ? 'text-amber-600 dark:text-amber-400' : 'text-muted-foreground'}`}
                title={t('color.refCap')}
              >
                {pickedRefs.size}/6
              </span>
            </div>
            <div className="mt-1 max-h-64 overflow-y-auto space-y-1">
              {refs.map((r) => {
                const on = pickedRefs.has(r.id);
                return (
                <label key={r.id} className={`flex items-center gap-1.5 rounded border p-1 text-[10px] ${on || pickedRefs.size < 6 ? 'cursor-pointer hover:bg-accent' : 'opacity-50'}`}>
                  <input
                    type="checkbox"
                    className="accent-pink-500"
                    checked={on}
                    // the server refuses more than 6 references, so the cap is
                    // enforced here instead of failing the POST after the click
                    disabled={!on && pickedRefs.size >= 6}
                    onChange={(e) => {
                      setAutoRefs(false);
                      setPickedRefs((prev) => {
                        const next = new Set(prev);
                        if (e.target.checked) next.add(r.id);
                        else next.delete(r.id);
                        return next;
                      });
                    }}
                  />
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={refImageUrl(jobId, r.id)} alt={r.id} className="h-9 w-9 object-cover rounded" loading="lazy" />
                  <span className="min-w-0">
                    <span className="block">{r.notes.startsWith('canonical v') ? t('color.canonicalBadge') : t(`visual.cat.${r.category}`)}</span>
                    <span className="block text-[9px] text-muted-foreground truncate">{r.notes || r.id}</span>
                  </span>
                </label>
                );
              })}
              {refs.length === 0 && (
                <p className="text-[10px] leading-snug text-muted-foreground">{t('color.noRefs')}</p>
              )}
            </div>
          </div>

          <div>
            <div className="flex items-center gap-1.5">
              <Label className="text-[11px] font-semibold">{t('color.prompt')}</Label>
              <Button size="sm" variant="ghost" className="h-5 px-1 text-[10px]" onClick={buildPromptFromSelection}>
                {t('color.promptBuild')}
              </Button>
            </div>
            <textarea
              className="mt-1 w-full h-28 rounded border bg-transparent p-1.5 text-[10px] font-mono resize-y"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder={t('color.promptPlaceholder')}
            />
            <p className="text-[9px] text-muted-foreground mt-0.5">{t('color.triggerNote')}</p>
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            <label className="flex flex-col gap-0.5">
              <span className="text-[10px] text-muted-foreground" title={t('color.loraHint')}>LoRA {loraWeight.toFixed(2)}</span>
              <input type="range" min={0.8} max={1.0} step={0.05} value={loraWeight} onChange={(e) => setLoraWeight(Number(e.target.value))} className="accent-pink-500" aria-label="LoRA" />
            </label>
            <label className="flex flex-col gap-0.5">
              <span className="text-[10px] text-muted-foreground" title={t('color.stepsHint')}>Steps {steps}</span>
              <input type="range" min={8} max={40} value={steps} onChange={(e) => setSteps(Number(e.target.value))} className="accent-pink-500" aria-label="Steps" />
            </label>
            <label className="flex flex-col gap-0.5">
              <span className="text-[10px] text-muted-foreground" title={t('color.cfgHint')}>CFG {cfg.toFixed(1)}</span>
              <input type="range" min={1} max={15} step={0.5} value={cfg} onChange={(e) => setCfg(Number(e.target.value))} className="accent-pink-500" aria-label="CFG" />
            </label>
            <label className="flex items-center gap-1">
              <span className="text-[10px] text-muted-foreground" title={t('color.seedHint')}>{t('color.seed')}</span>
              <Input type="number" className="h-6 text-[11px]" value={seed} onChange={(e) => setSeed(Number(e.target.value) || 0)} />
            </label>
          </div>

          <div className="flex flex-wrap gap-2">
            <label className="flex items-center gap-1 text-[11px]">
              <input type="checkbox" className="accent-pink-500" checked={colorLock} onChange={(e) => setColorLock(e.target.checked)} />
              {t('color.lock')}
            </label>
            <label className="flex items-center gap-1 text-[11px]" title={t('color.panelsHint')}>
              <input type="checkbox" className="accent-pink-500" checked={panels} onChange={(e) => setPanels(e.target.checked)} />
              {t('color.panels')}
            </label>
            <label className="flex items-center gap-1 text-[11px]" title={t('color.chainHint')}>
              <input type="checkbox" className="accent-pink-500" checked={chainRef} onChange={(e) => setChainRef(e.target.checked)} disabled={!panels} />
              {t('color.chain')}
            </label>
          </div>
          <p className="text-[10px] leading-snug text-muted-foreground">
            {panels ? t('color.panelsCost') : t('color.wholeCost')}
          </p>
          <p className="text-[10px] leading-snug text-muted-foreground">{t('color.lockHint')}</p>

          <div className="flex gap-1.5 sticky bottom-0 bg-background/90 pt-1">
            <Button
              size="sm"
              className="flex-1 h-8 text-xs"
              disabled={busy || pickedRefs.size === 0}
              title={pickedRefs.size === 0 ? t('color.needRefs') : t('color.generateTitle')}
              onClick={() => void generate()}
            >
              <Sparkles className={`size-3.5 ${busy ? 'animate-pulse' : ''}`} />
              {busy ? `${t('color.running')} ${fmtClock(elapsedS)}` : t('color.generate')}
            </Button>
            {job && (
              <Button
                size="sm"
                variant="outline"
                className="h-8 text-xs"
                disabled={busy}
                title={t('color.regen')}
                aria-label={t('color.regen')}
                onClick={() => void regenerate()}
              >
                <RefreshCw className="size-3.5" />
              </Button>
            )}
          </div>
          <ExperimentalNote />
          <p className="text-[9px] leading-snug text-muted-foreground">{t('color.minutesHint')}</p>
        </div>
      </div>
    </div>
  );
}
