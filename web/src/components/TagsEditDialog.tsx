'use client';

// Manual tag curation per job: rename/remove/add tags, cycle the WD-style
// kind, and — when the library lane is configured — live-compare every tag
// against the POC vocabulary (exact / fuzzy / new) before saving. Saving
// re-pushes the curated list to the POC predicted-tag review queue.

import { useEffect, useMemo, useState } from 'react';
import { Loader2, Plus, X } from 'lucide-react';
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { Input } from '@/components/ui/input';
import { Button } from '@/components/ui/button';
import { useI18n } from '@/lib/i18n';
import {
  compareTags,
  editTags,
  type CompareRow,
  type JobRecord,
  type TagEntry,
  type TagsDoc,
  type VocabEntry,
} from '@/lib/jobs';

const KINDS = ['general', 'character', 'copyright'] as const;
const KIND_GLYPH: Record<string, string> = { general: '', character: '★', copyright: '©' };

// POC taxonomy kind -> WD-style kind for rows the user picks from autocomplete
function kindFromPoc(k?: string | null): (typeof KINDS)[number] {
  if (k === 'CHARACTER') return 'character';
  if (k === 'PARODY') return 'copyright';
  return 'general';
}

export function TagsEditDialog({
  job,
  doc,
  cfg,
  onSaved,
  onOpenChange,
}: {
  job: JobRecord;
  doc: TagsDoc;
  cfg: { libraryUrl?: string; libraryKey?: string };
  onSaved: (doc: NonNullable<TagsDoc>) => void;
  onOpenChange: (open: boolean) => void;
}) {
  const { t } = useI18n();
  const [rows, setRows] = useState<TagEntry[]>(doc?.tags ?? []);
  const [cmp, setCmp] = useState<CompareRow[] | null>(null);
  const [vocab, setVocab] = useState<VocabEntry[]>([]);
  const [connected, setConnected] = useState(false);
  const [comparing, setComparing] = useState(false);
  const [input, setInput] = useState('');
  const [kind, setKind] = useState<(typeof KINDS)[number]>('general');
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState('');
  const [saved, setSaved] = useState(false);

  const tagsJson = useMemo(() => JSON.stringify((doc?.tags ?? []).map((x) => x.tag)), [doc]);

  useEffect(() => {
    setRows(doc?.tags ?? []);
    setErr('');
    setSaved(false);
    const names = (doc?.tags ?? []).map((x) => x.tag);
    if (!cfg.libraryUrl) {
      setConnected(false);
      setCmp(null);
      return;
    }
    setComparing(true);
    compareTags(job, names, cfg)
      .then((r) => {
        setConnected(r.connected);
        setCmp(r.tags);
        setVocab(r.vocab);
      })
      .finally(() => setComparing(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job.jobId, tagsJson]);

  // Escape closes the dialog: Radix only does this when the webview delivers
  // the keydown, which the packaged WebKitGTK build sometimes doesn't — and
  // not at all while a save is in flight (Cancel/Save are disabled then too).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !busy) onOpenChange(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [busy, onOpenChange]);

  const cmpOf = (tag: string) => cmp?.find((c) => c.tag === tag);

  // inline autocomplete over the POC vocabulary (skip tags already added)
  const suggestions = useMemo(() => {
    const q = input.trim().toLowerCase();
    if (q.length < 2 || vocab.length === 0) return [];
    return vocab
      .filter(
        (v) =>
          v.name.toLowerCase().includes(q) &&
          !rows.some((r) => r.tag.toLowerCase() === v.name.toLowerCase()),
      )
      .slice(0, 8);
  }, [input, vocab, rows]);

  function addFromVocab(v: VocabEntry) {
    setRows((rs) => [...rs, { tag: v.name, kind: kindFromPoc(v.kind) }]);
    setInput('');
    if (connected) {
      compareTags(job, [...rows.map((r) => r.tag), v.name], cfg).then((r) =>
        setCmp(r.tags),
      );
    }
  }

  function cycleKind(i: number) {
    setRows((rs) =>
      rs.map((r, n) => {
        if (n !== i) return r;
        const at = KINDS.indexOf((r.kind ?? 'general') as (typeof KINDS)[number]);
        return { ...r, kind: KINDS[(at + 1) % KINDS.length] };
      }),
    );
  }

  function addTag() {
    const tag = input.trim().toLowerCase();
    if (!tag) return;
    const hit = vocab.find((v) => v.name.toLowerCase() === tag);
    if (!rows.some((r) => r.tag.toLowerCase() === tag)) {
      setRows((rs) => [...rs, { tag: hit?.name ?? tag, kind: hit ? kindFromPoc(hit.kind) : kind }]);
      if (connected) {
        // extend the compare view with the freshly added tag
        compareTags(job, [...rows.map((r) => r.tag), tag], cfg).then((r) => setCmp(r.tags));
      }
    }
    setInput('');
  }

  async function save() {
    setBusy(true);
    setErr('');
    setSaved(false);
    const r = await editTags(job, rows, cfg);
    if (!r.ok || !r.tags) {
      setBusy(false);
      // tags.failed already ends in ": " — the raw reason follows directly
      setErr(r.error ? `${t('tags.failed')}${r.error}` : t('jobs.tagSaveFail'));
      return;
    }
    // hold the "saved" confirmation on screen for a beat before closing
    setSaved(true);
    await new Promise((res) => setTimeout(res, 900));
    setBusy(false);
    onSaved(r.tags);
    onOpenChange(false);
  }

  return (
    <Dialog open onOpenChange={(o) => { if (!o && !busy) onOpenChange(false); }}>
      <DialogContent className="max-w-xl">
        <DialogHeader>
          <DialogTitle className="text-base">{t('jobs.tagEditTitle')}</DialogTitle>
        </DialogHeader>
        <p className="text-xs text-muted-foreground">
          {comparing
            ? t('jobs.tagging')
            : connected
              ? `${t('jobs.tagConnected')} — ${cmp?.length ?? 0} ${t('jobs.tagCompareNote')}`
              : t('jobs.tagDisconnected')}
        </p>
        <div className="flex flex-wrap gap-1.5 max-h-72 overflow-y-auto pr-1">
          {rows.map((r, i) => {
            const c = cmpOf(r.tag);
            const tip =
              c?.state === 'exact'
                ? `${t('jobs.tagInPoc')}${c.libraryKind ? ` · ${c.libraryKind}` : ''}`
                : c?.state === 'fuzzy'
                  ? `${t('jobs.tagSimilar')} ${c.libraryTag}`
                  : connected
                    ? t('jobs.tagNew')
                    : undefined;
            return (
              <span
                key={r.tag}
                title={tip}
                className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-xs ${
                  c?.state === 'exact'
                    ? 'border-emerald-500/60 text-emerald-500'
                    : c?.state === 'fuzzy'
                      ? 'border-amber-500/60 text-amber-500'
                      : 'text-foreground/80'
                }`}
              >
                <button
                  type="button"
                  onClick={() => cycleKind(i)}
                  title={t('jobs.tagKindCycle')}
                  className="cursor-pointer"
                >
                  {KIND_GLYPH[r.kind ?? 'general']} {r.tag}
                </button>
                {c?.state === 'exact' && <span>✓</span>}
                {c?.state === 'fuzzy' && <span>≈{c.libraryTag}</span>}
                <button
                  type="button"
                  onClick={() => setRows((rs) => rs.filter((_, n) => n !== i))}
                  title={t('jobs.tagRemove')}
                  className="text-muted-foreground hover:text-red-500"
                >
                  <X className="size-3" />
                </button>
              </span>
            );
          })}
          {rows.length === 0 && <p className="text-xs text-muted-foreground">{t('jobs.tagEmpty')}</p>}
        </div>
        <form
          className="relative flex gap-1.5"
          onSubmit={(e) => {
            e.preventDefault();
            addTag();
          }}
        >
          <Input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder={t('jobs.tagAddPlaceholder')}
            aria-label={t('tags.aria')}
            className="h-8 flex-1 text-xs"
          />
          {suggestions.length > 0 && (
            <ul className="absolute bottom-9 left-0 z-10 w-72 max-h-44 overflow-y-auto rounded-md border bg-background shadow-md">
              {suggestions.map((v) => (
                <li key={v.name}>
                  <button
                    type="button"
                    onMouseDown={(e) => {
                      e.preventDefault();
                      addFromVocab(v);
                    }}
                    className="flex w-full items-center justify-between px-2 py-1 text-xs hover:bg-accent"
                  >
                    <span>
                      {KIND_GLYPH[kindFromPoc(v.kind)]} {v.name}
                    </span>
                    {v.kind && <span className="text-[10px] text-muted-foreground">{v.kind}</span>}
                  </button>
                </li>
              ))}
            </ul>
          )}
          <Select value={kind} onValueChange={(v) => setKind(v as (typeof KINDS)[number])}>
            <SelectTrigger className="h-8 w-28 text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {KINDS.map((k) => (
                <SelectItem key={k} value={k}>
                  {k}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Button type="submit" size="sm" variant="secondary" className="h-8">
            <Plus className="size-3.5" />
            {t('jobs.tagAdd')}
          </Button>
        </form>
        {err && <p className="text-xs text-destructive">{err}</p>}
        {saved && <p className="text-xs text-emerald-500">{t('tags.saved')}</p>}
        {connected && <p className="text-[11px] text-muted-foreground">{t('jobs.tagResync')}</p>}
        <div className="flex justify-end gap-2">
          <Button size="sm" variant="ghost" onClick={() => onOpenChange(false)} disabled={busy}>
            {t('jobs.tagCancel')}
          </Button>
          <Button size="sm" onClick={save} disabled={busy}>
            {busy && <Loader2 className="size-3.5 animate-spin" />}
            {busy ? t('tags.saving') : t('jobs.tagSave')}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
