import { invoke } from '@tauri-apps/api/core';
import type { Handoff, StudioTask } from '../../stores/studio';
import type { Winner } from './winners';

export interface Cache {
  id: string;
  path: string;
  pipeline: string;
  bytes: number;
  gguf: boolean;
  prepared: number;
  dependencies: string[];
}

interface Artifact {
  name?: string;
  id: string;
  path: string;
  task: StudioTask;
  model: string;
  backend: string;
  bytes: number;
  available: boolean;
}

export interface Report {
  models: Cache[];
  artifacts: Artifact[];
  skipped: number;
  cacheBytes: number;
  labBytes: number;
  linkedBytes: number;
  duplicateBytes: number;
  hardLinkAware: boolean;
  duplicates: { bytes: number; files: string[] }[];
}

export interface Entry {
  key: string;
  kind: 'Downloads' | 'Trained' | 'Pinned';
  name: string;
  detail: string;
  date: number;
  path?: string;
  bytes?: number;
  preset?: Handoff;
  cache?: Cache;
  winner?: Winner;
  missing?: boolean;
}

const requests = new Map<string, Promise<Report>>();
// Coalesce React remounts while a scan is running, without caching stale results.
export function scanStorage(storagePath: string, verify: boolean) {
  const key = JSON.stringify([storagePath, verify]);
  const current = requests.get(key);
  if (current) return current;
  const job = invoke<Report>('storage_report', { storagePath, verify }).finally(() => requests.delete(key));
  requests.set(key, job);
  return job;
}

export function formatBytes(bytes: number) {
  const unit = bytes < 1024 ? 0 : Math.min(Math.floor(Math.log2(bytes) / 10), 4);
  return (
    (bytes / 1024 ** unit).toLocaleString(undefined, { maximumFractionDigits: 1 }) +
    ' ' +
    ['B', 'KiB', 'MiB', 'GiB', 'TiB'][unit]
  );
}

const basename = (path: string) =>
  path
    .replace(/[\\/]\.weights[\\/]?$/, '')
    .split(/[\\/]/)
    .pop() || path;

export function libraryEntries(report: Report | null, winners: Winner[]): Entry[] {
  const list: Entry[] = [];
  for (const winner of winners) {
    const { preset, name, id, saved } = winner;
    list.push({
      key: 'pin:' + id,
      kind: 'Pinned',
      name,
      date: saved,
      preset,
      winner,
      detail: [
        preset.task,
        preset.backend,
        preset.runId,
        preset.config?.temperature != null && 'Temp ' + preset.config.temperature,
      ]
        .filter(Boolean)
        .join(' · '),
    });
  }
  for (const a of report?.artifacts ?? []) {
    const adapter = a.task === 'text-generation';
    list.push({
      key: 'run:' + a.id,
      kind: 'Trained',
      name: (a.name || basename(a.model)) + (adapter ? ' · Adapter' : ' · Classifier'),
      detail: [a.name && basename(a.model), a.task, a.backend, a.id].filter(Boolean).join(' · '),
      date: Number(a.id.split('-')[0]),
      path: a.path,
      bytes: a.bytes,
      missing: !a.available,
      preset: { model: a.model, task: a.task, runId: a.id, backend: a.backend },
    });
  }
  for (const m of report?.models ?? []) {
    const task =
      m.pipeline === 'text-classification' || m.pipeline === 'image-classification'
        ? m.pipeline
        : m.gguf || ['text-generation', 'unknown'].includes(m.pipeline)
          ? 'text-generation'
          : undefined;
    list.push({
      key: 'model:' + m.id,
      kind: 'Downloads',
      name: m.id,
      detail: [m.pipeline, m.gguf && 'GGUF'].filter(Boolean).join(' · '),
      date: m.prepared * 1000,
      path: m.path,
      bytes: m.bytes,
      cache: m,
      preset: task
        ? { model: m.path, modelId: m.id, task, backend: m.gguf ? 'gguf' : undefined }
        : undefined,
    });
  }
  return list;
}
