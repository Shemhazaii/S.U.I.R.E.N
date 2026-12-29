#!/usr/bin/env node
// i18n key checker: every t('x.y') used under web/src must exist in BOTH the
// id and the en block of lib/i18n.tsx, and every key in STRINGS should be
// referenced somewhere. Run: node scripts/i18n_check.mjs
import fs from 'fs';
import path from 'path';

const root = path.resolve('src');
const i18n = fs.readFileSync('src/lib/i18n.tsx', 'utf8');

// key sets per locale block: STRINGS = { id: { ... }, en: { ... } }
const idStart = i18n.indexOf('\n  id: {');
const enStart = i18n.indexOf('\n  en: {');
if (idStart < 0 || enStart < 0) {
  console.error('could not parse i18n blocks');
  process.exit(2);
}
function keysIn(text) {
  const keys = new Set();
  for (const m of text.matchAll(/^\s{4}(?:'([^']+)'|"([^"]+)")\s*:/gm)) keys.add(m[1] || m[2]);
  return keys;
}
const id = keysIn(i18n.slice(idStart, enStart));
const en = keysIn(i18n.slice(enStart));
if (!id || !en) {
  console.error('could not parse i18n blocks');
  process.exit(2);
}

function walk(dir, out = []) {
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) walk(p, out);
    else if (/\.(ts|tsx)$/.test(e.name) && !p.endsWith('i18n.tsx')) out.push(p);
  }
  return out;
}

const used = new Map(); // key -> [files]
const dynamic = [];
for (const f of walk(root)) {
  const src = fs.readFileSync(f, 'utf8');
  for (const m of src.matchAll(/\bt\(\s*['"]([a-zA-Z0-9_.]+)['"]/g)) {
    if (!used.has(m[1])) used.set(m[1], []);
    used.get(m[1]).push(f);
  }
  for (const m of src.matchAll(/\bt\(\s*`([^`]*\$\{[^`]*)`/g)) dynamic.push([f, m[1]]);
  for (const m of src.matchAll(/\bt\(\s*([a-zA-Z_][\w.]*)\s*[\)\?]/g)) dynamic.push([f, `expr:${m[1]}`]);
}

const missingId = [...used.keys()].filter((k) => !id.has(k)).sort();
const missingEn = [...used.keys()].filter((k) => !en.has(k)).sort();
const unused = [...id.keys()].filter((k) => !used.has(k)).sort();

console.log(`id keys ${id.size} / en keys ${en.size} / used keys ${used.size}`);
console.log(`\nMISSING IN id (${missingId.length}):`);
missingId.forEach((k) => console.log('  ' + k + '  <- ' + [...new Set(used.get(k))].join(', ')));
console.log(`\nMISSING IN en (${missingEn.length}):`);
missingEn.forEach((k) => console.log('  ' + k + '  <- ' + [...new Set(used.get(k))].join(', ')));
console.log(`\nUNUSED KEYS (${unused.length}):`);
unused.forEach((k) => console.log('  ' + k));
console.log(`\nDYNAMIC KEY BUILDER SITES (${dynamic.length}) — verify by hand:`);
dynamic.forEach(([f, d]) => console.log('  ' + f + '  ' + d));
process.exit(missingId.length + missingEn.length ? 1 : 0);
