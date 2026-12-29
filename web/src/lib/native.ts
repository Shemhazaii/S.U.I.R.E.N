// Desktop-only helpers. All Tauri imports are dynamic so the browser build
// never touches them at runtime (the chunks are simply never requested).

/**
 * True inside a Tauri webview, false in a plain browser. Both globals are
 * checked: `__TAURI_INTERNALS__` is always injected, `__TAURI__` only when
 * globalTauri is enabled. Feature detection beats a build-time flag here
 * because the same static export also gets served to a browser tab.
 */
function inTauri(): boolean {
  if (typeof window === 'undefined') return false;
  return '__TAURI_INTERNALS__' in window || '__TAURI__' in window;
}

/** Native OS file dialog (GTK on Linux) instead of the WebKit file input. */
export async function pickNativeFile(): Promise<File | null> {
  const { open } = await import('@tauri-apps/plugin-dialog');
  const { convertFileSrc } = await import('@tauri-apps/api/core');
  const path = await open({
    multiple: false,
    title: 'Pilih file manga',
    filters: [
      { name: 'Manga (zip/cbz/gambar)', extensions: ['zip', 'cbz', 'png', 'jpg', 'jpeg', 'webp', 'bmp'] },
    ],
  });
  if (typeof path !== 'string') return null; // cancelled
  // Read the picked file through the asset protocol; the server sniffs type
  // from magic bytes so an opaque blob type is fine.
  const blob = await fetch(convertFileSrc(path)).then((r) => r.blob());
  const name = path.split(/[\\/]/).pop() || 'file';
  return new File([blob], name, { type: blob.type });
}

/** Native save dialog + write bytes (Tauri webviews have no download manager). */
export async function saveBinaryFile(url: string, suggestedName: string): Promise<boolean> {
  const { save } = await import('@tauri-apps/plugin-dialog');
  const { writeFile } = await import('@tauri-apps/plugin-fs');
  const path = await save({
    defaultPath: suggestedName,
    filters: [{ name: 'Archive', extensions: ['zip', 'cbz'] }],
  });
  if (!path) return false; // cancelled
  const res = await fetch(url);
  if (!res.ok) throw new Error(`download failed: HTTP ${res.status}`);
  const buf = await res.arrayBuffer();
  await writeFile(path, new Uint8Array(buf));
  return true;
}


/**
 * Modal yes/no that actually blocks the action.
 *
 * `window.confirm()` is NOT a blocking modal inside the Tauri webview: on
 * WebKitGTK the GTK dialog is presented asynchronously, so the code after the
 * guard kept running and the project was already deleted when the popup
 * finally appeared (user report 2026-12-29). Desktop builds therefore go
 * through the dialog plugin's async confirm and every call site awaits it.
 *
 * A pending confirm with the same message is shared, so a double click opens
 * one dialog instead of two (and cannot queue a second destructive action).
 */
const pendingConfirms = new Map<string, Promise<boolean>>();
export async function confirmAction(message: string): Promise<boolean> {
  const queued = pendingConfirms.get(message);
  if (queued) return queued;
  const p = (async () => {
    if (inTauri()) {
      const { confirm } = await import('@tauri-apps/plugin-dialog');
      return confirm(message, { kind: 'warning' });
    }
    return window.confirm(message);
  })();
  pendingConfirms.set(message, p);
  try {
    return await p;
  } finally {
    pendingConfirms.delete(message);
  }
}

/** Engine ONNX inference device: true = CUDA GPU for detect/OCR/inpaint. */
export async function getEngineGpu(): Promise<boolean> {
  const { invoke } = await import('@tauri-apps/api/core');
  return invoke<boolean>('get_engine_mode');
}

export async function setEngineGpu(gpu: boolean): Promise<void> {
  const { invoke } = await import('@tauri-apps/api/core');
  await invoke('set_engine_mode', { gpu });
}

/** Fires when the native menu bar's File → Open… item (Linux: titlebar Ctrl+O) is clicked. */
export async function onNativeOpen(cb: () => void): Promise<() => void> {
  const dom = () => cb();
  window.addEventListener('suiren:open-file', dom);
  const { listen } = await import('@tauri-apps/api/event');
  const unlisten = await listen('native:open-file', () => cb());
  return () => {
    window.removeEventListener('suiren:open-file', dom);
    unlisten();
  };
}

/** Fires when a file is dropped onto the window. WebKitGTK never fills
 *  dataTransfer.files for OS-level drags, so we use Tauri's own drag-drop
 *  events (dragDropEnabled must stay TRUE) and read the path via the asset
 *  protocol — same trick as pickNativeFile. */
export async function onNativeDrop(cb: (f: File) => void): Promise<() => void> {
  const { getCurrentWebview } = await import('@tauri-apps/api/webview');
  const { convertFileSrc } = await import('@tauri-apps/api/core');
  return getCurrentWebview().onDragDropEvent((e) => {
    const p = e.payload;
    if (p.type !== 'drop' || p.paths.length === 0) return;
    const path = p.paths[0];
    void fetch(convertFileSrc(path))
      .then((r) => r.blob())
      .then((blob) => {
        const name = path.split(/[\\/]/).pop() || 'file';
        cb(new File([blob], name, { type: blob.type }));
      })
      .catch(() => undefined);
  });
}

/** GGUF filename llama-server loads; "" = auto (heuristics order). */
export async function getLlamaModel(): Promise<string> {
  const { invoke } = await import('@tauri-apps/api/core');
  return invoke<string>('get_llama_model');
}

export async function setLlamaModel(filename: string): Promise<void> {
  const { invoke } = await import('@tauri-apps/api/core');
  await invoke('set_llama_model', { filename });
}