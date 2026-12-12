'use client';

import { useCallback, useEffect, useState } from 'react';
import { apiUrl } from './api';

export interface ModelInfo {
  id: string;
  label: string;
  filename: string;
  approxBytes: number;
  present: boolean;
  bytesOnDisk: number;
  estRamMb?: number;
  estVramMb?: number;
  isLlama?: boolean;
  download: { status: string; downloaded: number; total: number; error?: string } | null;
}

export interface SystemStats {
  ram: { totalMb: number; freeMb: number };
  gpus: { name: string; totalMb: number; freeMb: number }[];
}

/** live host RAM/VRAM picture for the settings memory-prediction bars */
export function useSystemStats() {
  const [stats, setStats] = useState<SystemStats | null>(null);
  useEffect(() => {
    let alive = true;
    const load = () =>
      fetch(apiUrl('/system/stats'))
        .then((r) => r.json())
        .then((d) => alive && d?.success && setStats(d))
        .catch(() => null);
    load();
    const timer = setInterval(load, 15000);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, []);
  return stats;
}

/** model catalog + live download state; expose a manual reload for callers */
export function useModels() {
  const [models, setModels] = useState<ModelInfo[] | null>(null);

  const reload = useCallback(async () => {
    try {
      const res = await fetch(apiUrl('/models'));
      const data = await res.json();
      setModels(Array.isArray(data?.models) ? data.models : []);
    } catch {
      setModels(null); // model API unreachable
    }
  }, []);

  useEffect(() => {
    reload();
  }, [reload]);

  return { models, reload };
}

export async function startModelDownload(id: string) {
  await fetch(apiUrl(`/models/${encodeURIComponent(id)}/download`), { method: 'POST' }).catch(() => null);
}
