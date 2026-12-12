import { create } from 'zustand';
import { runArena, type ArenaConfig, type ArenaRow } from '../../services/arena';
import type { Handoff, StudioTask } from '../../stores/studio';
import {
  readExamples,
  validateCriteria,
  type Criteria,
  type Example,
  type Side,
  type Vote,
} from './scoring';

export type Candidate = Pick<ArenaConfig, 'modelPath' | 'modelId' | 'runId' | 'backend' | 'system'>;
export const sides: Side[] = ['a', 'b'];
export const empty: Candidate = { modelPath: '', backend: 'auto', system: '' };
export const sample = [
  'What is the capital of France?\tParis',
  'Which planet is closest to the Sun?\tMercury',
  'What is 7 × 8?\t56',
].join('\n');
export const label = (c: Candidate) =>
  c.runId
    ? 'Lab · ' + c.runId
    : c.modelId || c.modelPath.split(/[\\/]/).filter(Boolean).pop() || 'Local model';

export interface Setup extends Criteria {
  task: StudioTask;
  a: Candidate;
  b: Candidate;
  text: string;
  datasetId?: string;
  maxTokens: number;
  temperature: number;
  topP: number;
  seed: number;
  blind: boolean;
}
export interface Result {
  setup: Setup;
  rows: Example[];
  outputs: Partial<Record<Side, ArenaRow[]>>;
  date: string;
  votes: Record<number, Vote>;
  flipped: boolean[];
  revealed: boolean;
}
interface Session {
  draft: Setup;
  result?: Result;
  active?: AbortController;
  progress: number;
  error: string;
  review: boolean;
}
export const initial: Session = {
  draft: {
    task: 'text-generation',
    a: empty,
    b: empty,
    text: '',
    metric: 'preference',
    field: '',
    maxTokens: 128,
    temperature: 0,
    topP: 1,
    seed: 42,
    blind: true,
  },
  progress: 0,
  error: '',
  review: false,
};
export const useArena = create<Record<string, Session>>(() => ({}));
export function update(project: string, patch: Partial<Session>) {
  useArena.setState((state) => ({
    [project]: { ...(state[project] ?? initial), ...patch },
  }));
}

export function receive(current: Setup, msg: Handoff): Setup {
  const draft = { ...current };
  if (msg.task && msg.task !== draft.task) {
    Object.assign(draft, {
      task: msg.task,
      a: empty,
      b: empty,
      text: '',
      datasetId: undefined,
      metric: 'preference',
      blind: true,
    });
  }
  if (msg.dataset !== undefined || msg.prompt !== undefined) {
    draft.text = msg.dataset ?? JSON.stringify({ prompt: msg.prompt });
    draft.datasetId = msg.datasetId;
    try {
      const keyed = readExamples(draft.text).every((r) => r.expected !== undefined);
      draft.metric = keyed ? 'exact' : 'preference';
      draft.blind = !keyed;
    } catch {
      /* Editor surfaces parse errors without losing the pasted content. */
    }
  }
  if (msg.model || msg.runId) {
    for (const field of ['seed', 'temperature', 'maxTokens', 'topP'] as const) {
      const n = msg.config?.[field];
      if (typeof n === 'number' && Number.isFinite(n)) draft[field] = n;
    }
    const backend =
      msg.backend === 'torch' || msg.backend === 'mlx' || msg.backend === 'gguf' ? msg.backend : 'auto';
    const candidate: Candidate = {
      modelPath: msg.model ?? '',
      modelId: msg.modelId,
      backend,
      runId: msg.runId,
      system: typeof msg.config?.system === 'string' ? msg.config.system : '',
    };
    const first = !draft.a.modelPath && !draft.a.runId;
    if (msg.comparison) {
      const other = msg.comparison;
      draft.a = candidate;
      draft.b = {
        modelPath: other.model || '',
        modelId: other.modelId,
        runId: other.runId,
        system: candidate.system,
        backend:
          other.backend === 'torch' || other.backend === 'mlx' || other.backend === 'gguf'
            ? other.backend
            : 'auto',
      };
    } else if (msg.runId && msg.model && draft.task === 'text-generation') {
      draft.a = { ...candidate, runId: undefined };
      draft.b = candidate;
    } else draft[first ? 'a' : 'b'] = candidate;
  }
  return draft;
}
export function toHandoff(setup: Setup, side: Side): Handoff {
  const { modelPath, runId, modelId, backend, system } = setup[side];
  const { task, maxTokens, temperature, seed } = setup;
  return {
    model: modelPath,
    runId,
    modelId,
    backend,
    task,
    config: { system, temperature, maxTokens, seed, topP: setup.topP },
  };
}
export function problem(setup: Setup): string {
  let rows: Example[];
  try {
    rows = readExamples(setup.text);
  } catch (e) {
    return (e as Error).message;
  }
  const issue = validateCriteria(rows, setup);
  if (issue) return issue;
  if (sides.some((s) => !setup[s].runId && !setup[s].modelPath.trim()))
    return 'Choose both candidates. You can reuse a model with different instructions.';
  const { a, b } = setup;
  if (
    a.modelPath === b.modelPath &&
    a.runId === b.runId &&
    (setup.task !== 'text-generation' || a.system?.trim() === b.system?.trim())
  )
    return 'Change the model or the instructions for a meaningful comparison.';
  return '';
}

export async function compare(project: string, setup: Setup) {
  if (useArena.getState()[project]?.active) return;
  const issue = problem(setup);
  if (issue) {
    update(project, { error: issue });
    return;
  }
  const rows = readExamples(setup.text);
  const active = new AbortController();
  const outputs: Result['outputs'] = {};
  update(project, { progress: 0, error: '', active });
  try {
    for (const side of sides) {
      if (active.signal.aborted) return;
      const candidate = setup[side];
      const answers = await runArena(
        {
          ...candidate,
          task: setup.task,
          system: setup.task === 'text-generation' ? candidate.system : '',
          prompts: rows.map((r) => r.prompt),
          maxTokens: setup.maxTokens,
          temperature: setup.temperature,
          topP: setup.topP,
          seed: setup.seed,
        },
        (row) => {
          if (useArena.getState()[project]?.active === active)
            update(project, {
              progress: (side === 'a' ? 0 : rows.length) + row.index + 1,
            });
        },
        active.signal,
      );
      if (active.signal.aborted) return;
      const ordered = [...answers].sort((a, b) => a.index - b.index);
      if (ordered.length !== rows.length || ordered.some((r, i) => r.index !== i))
        throw Error('Missing responses. Run the comparison again.');
      outputs[side] = ordered;
    }
    const random = crypto.getRandomValues(new Uint8Array(rows.length));
    update(project, {
      result: {
        setup,
        outputs,
        rows,
        date: new Date().toISOString(),
        votes: {},
        flipped: Array.from(random, (x) => x < 128),
        revealed: !setup.blind,
      },
      review: true,
    });
  } catch (e) {
    update(project, {
      error: active.signal.aborted ? 'Comparison stopped.' : String(e),
    });
  } finally {
    update(project, { active: undefined });
  }
}
