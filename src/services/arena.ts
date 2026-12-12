import { Channel, invoke, isTauri } from '@tauri-apps/api/core';
import { useAppStore } from '../stores/appStore';

export interface ArenaConfig {
  modelPath: string;
  keepWarm?: boolean;
  modelId?: string;
  runId?: string;
  adapterPath?: string;
  backend?: 'auto' | 'torch' | 'mlx' | 'gguf';
  task?: 'text-generation' | 'text-classification' | 'image-classification';
  prompts: string[];
  system?: string;
  history?: { role: 'assistant' | 'user'; content: string }[];
  temperature?: number;
  topP?: number;
  maxTokens?: number;
  seed?: number;
}

export interface ArenaRow {
  index: number;
  output: string;
  seconds: number;
  tokens?: number;
  error?: string;
}

/** Release a dormant chat model without interrupting any in-flight job. */
export async function releaseArena(): Promise<void> {
  if (isTauri()) await invoke('arena_release');
}

function cancelled() {
  return new DOMException('Generation stopped', 'AbortError');
}

/** Process one candidate per job, keeping weights resident across its prompts. */
export async function runArena(
  config: ArenaConfig,
  onRow?: (row: ArenaRow) => void,
  signal?: AbortSignal,
): Promise<ArenaRow[]> {
  if (signal?.aborted) throw cancelled();
  if (!isTauri()) throw new Error('Open the HuggingBox desktop app to run local models.');
  if (!config.prompts.length || config.prompts.length > 500) {
    throw new Error('Provide between 1 and 500 inputs per batch.');
  }
  const { settings, workspaceDrafts, systemInfo } = useAppStore.getState();
  const environmentId = config.modelId && (workspaceDrafts[config.modelId]?.environmentId || config.modelId);
  const jobId = crypto.randomUUID();
  const channel = new Channel<ArenaRow>();
  const seen = new Set<number>();
  channel.onmessage = row => {
    if (signal?.aborted || seen.has(row.index)) return;
    seen.add(row.index);
    onRow?.(row);
  };
  const stop = () => { void invoke('arena_cancel', { jobId }).catch(() => {}); };
  signal?.addEventListener('abort', stop, { once: true });
  try {
    const rows = await invoke<ArenaRow[]>('arena_run', {
      jobId,
      channel,
      config: {
        ...config, environmentId, envStoragePath: settings.envStoragePath,
        device: settings.preferredDevice, selectedGpuId: settings.selectedGpuId,
        gpuVramGb: systemInfo.gpuVram,
      },
    });
    // Channel messages can arrive after the command completes on slower WebViews.
    for (const row of rows) channel.onmessage(row);
    return rows;
  } catch (error) {
    if (signal?.aborted) throw cancelled();
    throw error instanceof Error ? error : new Error(String(error));
  } finally {
    signal?.removeEventListener('abort', stop);
  }
}
