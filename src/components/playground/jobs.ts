import { create } from 'zustand';
import type { runArena, ArenaRow } from '../../services/arena';
import { batchInputs, historyFor, initial, type Session, type Turn } from './session';

type Job = { controller: AbortController; done: number; total: number; model: string };
interface Workspace {
  session: Session;
  job?: Job;
  error?: string;
  note?: string;
}
const empty: Workspace = { session: initial };
export const usePlaygrounds = create<Record<string, Workspace>>(() => ({}));
export const getPlayground = (id: string) => usePlaygrounds.getState()[id] || empty;
export function updateWorkspace(id: string, patch: Partial<Workspace>) {
  usePlaygrounds.setState({ [id]: { ...getPlayground(id), ...patch } });
}
export function editSession(id: string, patch: Partial<Session>) {
  const state = getPlayground(id);
  if (state.job) return;
  updateWorkspace(id, { session: { ...state.session, ...patch }, error: undefined, note: undefined });
}
export async function generate(id: string, run: typeof runArena, warm = false) {
  const { session, job } = getPlayground(id);
  if (job) return;
  const { task, models, settings, turns, contextual } = session;
  const batch = session.mode === 'batch';
  let prompts: string[];
  try {
    prompts = batch ? batchInputs(session.batch) : [session.prompt.trim()];
  } catch (e) {
    updateWorkspace(id, { error: String(e) });
    return;
  }
  if (!models.length || !prompts[0]) return;
  if (prompts.length > 500 || (batch && new Set(prompts).size !== prompts.length)) {
    updateWorkspace(id, { error: 'Provide up to 500 distinct prompts, one per line.' });
    return;
  }
  const candidates = batch ? models.slice(0, 1) : models;
  const controller = new AbortController();
  const result: Turn[] = prompts.map((prompt) => ({ prompt, settings, answers: [] }));
  const total = prompts.length * candidates.length;
  const errors: string[] = [];
  let done = 0;
  const progress = (model: string) => ({ controller, done, total, model });
  updateWorkspace(id, { job: progress(candidates[0].label), error: undefined, note: undefined });
  try {
    for (const [idx, model] of candidates.entries()) {
      if (controller.signal.aborted) break;
      updateWorkspace(id, { job: progress(model.label) });
      const onRow = (row: ArenaRow) => {
        if (
          getPlayground(id).job?.controller !== controller ||
          !result[row.index] ||
          result[row.index].answers[idx]
        )
          return;
        result[row.index].answers[idx] = { model, result: row };
        done++;
        updateWorkspace(id, { job: progress(model.label) });
      };
      try {
        const { modelPath, modelId, runId, backend } = model;
        const history =
          !batch && contextual && task === 'text-generation' ? historyFor(turns, model, idx) : [];
        const keepWarm = warm && !batch && task === 'text-generation' && models.length === 1;
        await run(
          { modelPath, modelId, runId, backend, task, prompts, history, ...settings, keepWarm },
          onRow,
          controller.signal,
        );
      } catch (error) {
        if (controller.signal.aborted) break;
        if (batch) throw error;
        onRow({ index: 0, output: '', seconds: 0, error: String(error) });
      }
    }
  } catch (error) {
    errors.push(String(error));
  } finally {
    const completed = result.filter((t) => t.answers.length);
    const good = completed.some((t) => t.answers.some((a) => !a.result.error && a.result.output.trim()));
    let next = session;
    if (completed.length) {
      next = batch
        ? { ...session, generated: completed }
        : { ...session, turns: [...turns, ...completed], prompt: good ? '' : session.prompt };
    }
    const note = controller.signal.aborted ? 'Stopped. ' + completed.length + ' inputs returned.' : undefined;
    updateWorkspace(id, { job: undefined, session: next, error: errors.join(' '), note });
  }
}
