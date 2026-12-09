// Desktop (Tauri) production build: static export that talks to the Rust
// service directly. The browser-only Next route handlers (src/app/api) would
// fail static export, so they are stashed out of the tree for the build and
// always restored afterwards.
//
// After a successful build the export directory is republished as ./out.
// Next >=16 with a custom distDir (".next-desktop") writes the exported site
// directly into that directory, leaving ./out stale — Tauri's
// frontendDist=../web/out, so we must always sync it.
import { existsSync, renameSync, rmSync, cpSync } from 'node:fs';
import { spawnSync } from 'node:child_process';

const apiDir = 'src/app/api';
const stash = '.api-browser-only';

if (existsSync(stash)) {
  console.error(`${stash} exists from an interrupted build — restore it first`);
  process.exit(1);
}

renameSync(apiDir, stash);
try {
  const r = spawnSync('npx', ['next', 'build'], {
    stdio: 'inherit',
    // Windows: `npx` is an npx.cmd batch file — CreateProcess needs a shell
    // to resolve it, otherwise spawnSync ENOENTs and this script fails
    // instantly with no output.
    shell: process.platform === 'win32',
    env: {
      ...process.env,
      NEXT_PUBLIC_SERVICE_URL:
        process.env.NEXT_PUBLIC_SERVICE_URL || 'http://127.0.0.1:8083',
    },
  });
  process.exitCode = r.status ?? 1;
} finally {
  renameSync(stash, apiDir);
}

if (process.exitCode === 0) {
  const exportDir = '.next-desktop';
  if (!existsSync(`${exportDir}/index.html`)) {
    console.error(`build succeeded but ${exportDir}/index.html is missing`);
    process.exitCode = 1;
  } else {
    rmSync('out', { recursive: true, force: true });
    cpSync(exportDir, 'out', { recursive: true });
    console.log('desktop static export ready in ./out');
  }
}
