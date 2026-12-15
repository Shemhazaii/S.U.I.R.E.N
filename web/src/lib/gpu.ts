'use client';

// GPU runtime pack status/install — Tauri shell commands (desktop only).
// The CPU-only AppImage ships without the CUDA stack; the setup wizard can
// lazy-install ~1.1 GB into <app_data>/runtime-libs (CUDA math libs, ggml
// CUDA backend, ORT CUDA EP). The shell then opts the engine into CUDA EP.

export interface GpuRuntimeLive {
  status: 'idle' | 'downloading' | 'extracting' | 'done' | 'error' | string;
  downloaded?: number;
  total?: number;
  error?: string;
}

export interface GpuRuntimeStatus {
  installed: boolean;
  engineGpu: boolean;
  url: string;
  live: GpuRuntimeLive | null;
}

export async function getGpuRuntime(): Promise<GpuRuntimeStatus> {
  const { invoke } = await import('@tauri-apps/api/core');
  return invoke<GpuRuntimeStatus>('get_gpu_runtime');
}

export async function installGpuRuntime(): Promise<void> {
  const { invoke } = await import('@tauri-apps/api/core');
  await invoke('install_gpu_runtime');
}
