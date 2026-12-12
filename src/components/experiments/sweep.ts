import { invoke } from '@tauri-apps/api/core';
import { create } from 'zustand';
import {
  parameters,
  type Config,
  type Manifest,
  type Run,
  type Detail,
  type plan,
} from './recipe';

type SweepState = {
  active: boolean;
  stopping: boolean;
  currentId?: string;
  sweepId?: string;
  projectId?: string;
  message: string;
};

// Remain mounted across workspace changes. Only metadata goes in the store.
// The queue is intentionally never restarted automatically at launch.
export const useSweep = create<SweepState>(() => ({
  active: false,
  stopping: false,
  message: '',
}));

export async function stopSweep() {
  if (!useSweep.getState().active) return;
  useSweep.setState({ stopping: true, message: 'Stopping sweep…' });
  const id = useSweep.getState().currentId;
  if (id) {
    try {
      await invoke('lab_cancel', { id });
    } catch (e) {
      if (useSweep.getState().currentId === id) {
        useSweep.setState({
          message: `Queue stopped. Check the active job in Lab. ${e}`,
        });
      }
    }
  }
}

export async function original(run: Run, manifest: Manifest) {
  const saved = await invoke<Config>('lab_training_config', { id: run.id });
  if (!saved.dataset || !saved.model_path)
    throw Error(
      'Model path or dataset missing. Open Lab to configure a new run.',
    );
  if (manifest.dataset_sha256 && crypto.subtle) {
    const hash = await crypto.subtle.digest(
      'SHA-256',
      new TextEncoder().encode(saved.dataset),
    );
    const digest = Array.from(new Uint8Array(hash), (b) =>
      b.toString(16).padStart(2, '0'),
    ).join('');
    if (manifest.dataset_sha256 !== digest)
      throw Error(
        'The saved dataset has changed. Start a new experiment in Lab.',
      );
  }
  return {
    ...parameters({
      ...saved,
      split_seed: manifest.split_seed ?? saved.split_seed,
    }),
    model_path: saved.model_path,
    dataset: saved.dataset,
    resume_id: saved.resume_id || undefined,
    expected_model_sha256: manifest.model?.sha256,
    expected_split_id: manifest.split_id,
    expected_dataset_sha256: manifest.dataset_sha256,
  };
}

async function finished(id: string) {
  // Avoid repeatedly reading full metrics or large result files while training.
  while ((await invoke<Run | null>('lab_active'))?.id === id) {
    await new Promise((resolve) => setTimeout(resolve, 1200));
  }
  const detail = await invoke<Detail>('lab_run_detail', {
    id,
    metricsOffset: Number.MAX_SAFE_INTEGER,
  });
  if (!detail.status || detail.status.status === 'running')
    throw Error('Check the run in Lab before restarting.');
  if (detail.status.status === 'failed')
    throw Error(
      detail.error?.message ?? 'Trial failed. See the Lab log for details.',
    );
  return detail.status;
}

export async function startSweep(
  run: Run,
  manifest: Manifest,
  grid: ReturnType<typeof plan>,
  projectId: string,
) {
  const { getState, setState } = useSweep;
  if (getState().active) return;
  setState({
    active: true,
    projectId,
    sweepId: undefined,
    stopping: false,
    message: 'Checking source data…',
  });
  const start = Date.now();

  let bytes = 0;
  let estimate = grid.estimate;
  let message = 'Sweep complete.';
  try {
    const id = crypto.randomUUID();
    setState({ sweepId: id });
    const config = await original(run, manifest);
    if (config.resume_id)
      throw Error(
        'Choose a fresh training run. Continued checkpoints cannot seed a sweep.',
      );
    for (const [index, trial] of grid.trials.entries()) {
      if (getState().stopping) break;
      if (
        Date.now() - start >= grid.maxMs ||
        bytes + estimate > grid.maxBytes
      ) {
        message = 'Queue stopped at the time or estimated storage limit.';
        break;
      }
      const name = [
        `Trial ${index + 1}`,
        `LR ${trial.learning_rate}`,
        trial.rank && `r${trial.rank}`,
        trial.batch_size && `batch ${trial.batch_size}`,
      ]
        .filter(Boolean)
        .join(' · ');
      setState({ message: `${index + 1} / ${grid.trials.length} · ${name}` });
      const currentId = await invoke<string>('lab_start', {
        config: {
          ...config,
          ...trial,
          name,
          action: 'train',
          project_id: projectId,
          sweep_id: id,
        },
      });
      setState({ currentId });
      if (getState().stopping) await stopSweep();
      const result = await finished(currentId);
      setState({ currentId: undefined });
      if (result.status !== 'completed') {
        message = `Trial ${result.status}. Remaining trials skipped.`;
        break;
      }
      if (!result.bytes) {
        message = 'Queue stopped because the trial size is unknown.';
        break;
      }
      bytes += result.bytes;
      estimate = Math.max(estimate, result.bytes);
    }
    if (getState().stopping) message = 'Sweep stopped.';
  } catch (error) {
    message = `Sweep stopped. ${error}`;
  } finally {
    setState({ active: false, stopping: false, currentId: undefined, message });
  }
}
