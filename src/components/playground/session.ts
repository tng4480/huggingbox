import type { Handoff, StudioTask } from '../../stores/studio';
import type { ArenaConfig, ArenaRow } from '../../services/arena';

export const presets = {
  Precise: { temperature: 0, topP: 1 },
  Balanced: { temperature: 0.7, topP: 0.9 },
  Creative: { temperature: 1, topP: 0.98 },
};

export type Candidate = Pick<ArenaConfig, 'modelPath' | 'modelId' | 'runId' | 'backend'> & { label: string };
export type Controls = { system: string; temperature: number; topP: number; maxTokens: number; seed: number };
export type Answer = { model: Candidate; result: ArenaRow };
export type Turn = { prompt: string; answers: Answer[]; settings: Controls };
export type Session = {
  task: StudioTask;
  mode: 'chat' | 'batch';
  models: Candidate[];
  settings: Controls;
  prompt: string;
  batch: string;
  turns: Turn[];
  generated: Turn[];
  contextual: boolean;
};

export const initial: Session = {
  task: 'text-generation',
  mode: 'chat',
  models: [],
  settings: {
    ...presets.Balanced,
    maxTokens: 256,
    seed: 42,
    system: '',
  },
  prompt: '',
  batch: '',
  turns: [],
  generated: [],
  contextual: true,
};

export const candidateKey = (c?: Candidate) => (c?.runId ? 'run:' + c.runId : c?.modelPath || '');
export function candidateFromHandoff(h: Handoff): Candidate {
  const backend = h.backend === 'torch' || h.backend === 'mlx' || h.backend === 'gguf' ? h.backend : 'auto';
  const name = h.modelId || h.model?.split(/[\\/]/).pop() || 'Local model';
  return {
    label: h.runId ? name + ' · ' + h.runId : name,
    modelPath: h.model || '',
    modelId: h.modelId,
    runId: h.runId,
    backend,
  };
}

// JSONL preserves multiline requests as one logical input in the batch editor.
export function batchInputs(text: string, imported = false) {
  return text.split(/\r?\n/).flatMap((raw, i): string[] => {
    const line = raw.trim();
    if (!line) return [];
    if (!imported && !line.startsWith('{')) return [line];
    let row;
    try {
      row = JSON.parse(line);
    } catch {
      throw new Error('Invalid JSON on line ' + (i + 1) + '. Enter plain prompts or JSONL.');
    }
    if (!row || typeof row !== 'object' || Array.isArray(row))
      throw new Error('Expected an object on line ' + (i + 1) + '.');
    const reserved = Object.entries(row).some(([field, entry]) => {
      const value = String(entry ?? '')
        .trim()
        .toLowerCase();
      return (
        (field.toLowerCase() === 'split' &&
          !['', 'train', 'training', 'dev', 'development'].includes(value)) ||
        (['locked', 'heldout', 'held_out', 'test'].includes(field.toLowerCase()) &&
          !['', 'false', '0', 'no'].includes(value))
      );
    });
    if (reserved) {
      if (imported) return [];
      throw new Error('Line ' + (i + 1) + ' is reserved for evaluation. Use training prompts only.');
    }
    const value = row.prompt ?? row.text ?? row.image;
    if (typeof value !== 'string' || !value.trim())
      throw new Error('Expected a prompt, text or image path on line ' + (i + 1) + '.');
    return [value];
  });
}

export function fromHandoff(item: Handoff, prev: Session): Session {
  if (!item.model && !item.runId && !item.prompt && !item.dataset && !item.config) return prev;
  const task = item.task ?? prev.task;
  const models =
    item.runId || item.model ? [candidateFromHandoff(item)] : task === prev.task ? prev.models : [];
  const settings = { ...prev.settings };
  const config = item.config || {};
  for (const key of ['temperature', 'topP', 'maxTokens', 'seed'] as const) {
    const val = config[key];
    if (typeof val === 'number' && Number.isFinite(val)) settings[key] = val;
  }
  if (typeof config.system === 'string') settings.system = config.system;
  let batch = '';
  if (item.dataset) {
    const prompts = batchInputs(item.dataset, true);
    if (!prompts.length || prompts.length > 500)
      throw new Error('Send 1–500 training prompts. Validation and test rows are excluded.');
    batch = prompts
      .map((prompt) =>
        /[\r\n]/.test(prompt) || prompt.trim().startsWith('{') || prompt !== prompt.trim()
          ? JSON.stringify({ prompt })
          : prompt,
      )
      .join('\n');
  }
  return {
    ...initial,
    models,
    settings,
    task,
    prompt: item.prompt || '',
    batch,
    mode: batch ? 'batch' : 'chat',
  };
}

export function historyFor(turns: Turn[], model: Candidate, position: number) {
  const recent: Turn[] = [];
  for (const turn of turns.slice(-12).reverse()) {
    const answer = turn.answers[position];
    if (
      !answer ||
      candidateKey(answer.model) !== candidateKey(model) ||
      answer.result.error ||
      !answer.result.output
    )
      break;
    recent.unshift(turn);
  }
  return recent.flatMap((turn) => [
    { role: 'user' as const, content: turn.prompt },
    { role: 'assistant' as const, content: turn.answers[position].result.output },
  ]);
}

// Batch prompts are independent. Never train on errors, omitted answers or chat turns without context.
export function teacherRows(turns: Turn[], task: StudioTask) {
  return turns.flatMap(({ prompt, answers }): Record<string, string>[] => {
    const result = answers[0]?.result;
    if (!result || result.error || !result.output.trim()) return [];
    if (task === 'text-generation') return [{ prompt, completion: result.output }];
    return [{ [task === 'image-classification' ? 'image' : 'text']: prompt, label: result.output.trim() }];
  });
}
