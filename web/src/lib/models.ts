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
  download: { status: string; downloaded: number; total: number; error?: string } | null;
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
