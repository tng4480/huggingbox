import { useStudio, type Handoff } from '../../stores/studio';

export type Winner = {
  id: string;
  name: string;
  saved: number;
  preset: Handoff;
};

function key() {
  return 'huggingbox:arena-winners:1:' + useStudio.getState().projectId;
}

export function readWinners(): Winner[] {
  const rows: Winner[] = JSON.parse(localStorage.getItem(key()) ?? '[]');
  if (!Array.isArray(rows) || rows.some((w) => !w?.id || !w.preset || typeof w.name !== 'string')) {
    throw new Error('Could not read this project’s pinned models.');
  }
  return rows;
}

export function pinWinner(input: Handoff, name?: string): void {
  const { model, modelId, runId, task, backend } = input;
  if (!model && !runId) throw new Error('Choose a local model before pinning it.');
  // Never duplicate datasets, prompts, or job history in localStorage.
  const config = Object.fromEntries(
    ['system', 'temperature', 'topP', 'maxTokens', 'seed']
      .map((k) => [k, input.config?.[k]])
      .filter(([, value]) => value !== undefined),
  );
  const preset: Handoff = { model, modelId, runId, task, backend, config };
  const title = name?.trim() || modelId || model?.split(/[\\/]/).pop() || 'Run ' + runId;
  const previous = readWinners().filter((w) => JSON.stringify(w.preset) !== JSON.stringify(preset));
  localStorage.setItem(
    key(),
    JSON.stringify([{ id: crypto.randomUUID(), name: title, saved: Date.now(), preset }, ...previous]),
  );
}

export function unpinWinner(id: string): Winner[] {
  const rows = readWinners().filter((w) => w.id !== id);
  localStorage.setItem(key(), JSON.stringify(rows));
  return rows;
}
