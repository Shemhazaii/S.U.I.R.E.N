#!/usr/bin/env node
// Duplicate-key detector for lib/i18n.tsx (TS1117 fires at build time, but the
// error line is only the second occurrence, which is hard to read as a diff).
import fs from 'fs';
const src = fs.readFileSync('src/lib/i18n.tsx', 'utf8').split('\n');
const idStart = src.findIndex((l) => l.trim() === 'id: {');
const enStart = src.findIndex((l) => l.trim() === 'en: {');
const KEYL = /^\s{4}(?:"([^"]+)"|'([^']+)')\s*:/;
function scan(from, to, label) {
  const seen = new Map();
  const dups = [];
  for (let i = from; i < to; i++) {
    const m = KEYL.exec(src[i]);
    if (!m) continue;
    const k = m[1] || m[2];
    if (seen.has(k)) dups.push([k, seen.get(k) + 1, i + 1]);
    else seen.set(k, i);
  }
  console.log(`${label}: ${seen.size} keys, ${dups.length} duplicates`);
  dups.forEach(([k, a, b]) => console.log(`  ${k}  first@${a}  dup@${b}`));
  return dups;
}
const a = scan(idStart, enStart, 'id');
const b = scan(enStart, src.length, 'en');
process.exit(a.length + b.length ? 1 : 0);
