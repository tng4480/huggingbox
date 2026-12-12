import { useEffect, useMemo, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { open } from '@tauri-apps/plugin-dialog';
import { create } from 'zustand';
import { ArrowRight, FileUp, FolderOpen, SlidersHorizontal } from 'lucide-react';
import { openStudio, takeHandoff, useStudio } from '../../stores/studio';
import { useAppStore, type DownloadedModel } from '../../stores/appStore';
import { listDownloadedModels } from '../../services/modelStorage';
import './preferences.css';

const empty = {
  model: '',
  dataset: '',
  name: 'Preference adapter',
  steps: '20',
  rank: '8',
  beta: '0.1',
  learning_rate: '0.00005',
  max_length: '512',
  device: 'auto',
  runId: '',
  pending: false,
};
type Draft = typeof empty;
// Keep the raw pairs in memory only. Launched runs have their own compressed snapshot.
const useDrafts = create<Record<string, Draft>>(() => ({}));

type Run = { id: string; status: string; action: string; name?: string };
type Detail = {
  status: Run;
  error?: { message: string };
  log: string;
  manifest?: { model: { path: string }; settings: { steps: number } };
  metrics: { iteration: number; train_loss?: number; val_loss?: number }[];
  metricsOffset: number;
  result?: { tested: number; improved: number; best_step: number; mean_delta: number; message: string };
};
const native = '__TAURI_INTERNALS__' in window;
const sample = [
  ['Describe rain in one word.', 'Refreshing.', 'Rain is water that falls from the sky.'],
  ['Name a color. One word.', 'Teal.', 'One example of a color is teal.'],
  ['One word for a happy dog.', 'Playful.', 'A happy dog may look quite playful.'],
  ['Summarize winter in one word.', 'Frosty.', 'Winter is often frosty and cold.'],
  ['One word for sunrise.', 'Radiant.', 'A sunrise can be described as radiant.'],
  ['Name a fruit. One word.', 'Pear.', 'A pear is an example of a fruit.'],
]
  .map(([prompt, chosen, rejected]) => JSON.stringify({ prompt, chosen, rejected }))
  .join('\n');

function check(text: string) {
  const seen = new Set<string>();
  let error = '';
  for (const [index, line] of text.split(/\r?\n/).entries()) {
    if (!line.trim()) continue;
    try {
      const row = JSON.parse(line);
      if (!['prompt', 'chosen', 'rejected'].every((k) => typeof row?.[k] === 'string' && row[k].trim()))
        throw Error('Include a prompt, chosen answer and rejected answer.');
      const key = row.prompt.trim().replace(/\s+/g, ' ').toLowerCase();
      if (seen.has(key)) throw Error('Keep one pair per prompt.');
      if (row.chosen.trim() === row.rejected.trim()) throw Error('Remove identical answers.');
      seen.add(key);
    } catch (e) {
      error =
        'Line ' +
        (index + 1) +
        ' · ' +
        (e instanceof SyntaxError ? 'Check JSON formatting.' : (e as Error).message);
      break;
    }
  }
  const n = seen.size;
  const held = Math.max(1, Math.floor(n / 10));
  if (n > 10000) error = 'Use up to 10,000 pairs.';
  return { n, held, error, ready: !error && n >= 3 };
}

export default function PreferencesView() {
  const project = useStudio((s) => s.projectId);
  const draft = useDrafts((s) => s[project] ?? empty);
  function patch(values: Partial<Draft>) {
    useDrafts.setState((s) => ({ [project]: { ...(s[project] ?? empty), ...values } }));
  }
  const storagePath = useAppStore((s) => s.settings.modelStoragePath);
  const [models, setModels] = useState<DownloadedModel[]>([]);
  const [error, setError] = useState('');
  const [detail, setDetail] = useState<Detail>();
  const [metric, setMetric] = useState({ step: 0, train: 0, valid: 0 });
  const [runs, setRuns] = useState<Run[]>([]);
  const pairs = useMemo(() => check(draft.dataset), [draft.dataset]);
  const run = detail?.status.id === draft.runId ? detail : undefined;
  const running = run?.status.status === 'running';
  const busy = draft.pending || running;
  const result = run?.result;

  useEffect(() => {
    const message = takeHandoff('preferences');
    if (message)
      patch({
        ...(message.dataset !== undefined && { dataset: message.dataset }),
        ...(message.model && { model: message.model }),
        ...(message.runId && { runId: message.runId }),
      });
    if (!native) return;
    let live = true;
    listDownloadedModels(storagePath)
      .then((items) => {
        if (live) setModels(items);
      })
      .catch(() => {});
    invoke<Run[]>('lab_runs', { projectId: project, limit: 200 })
      .then((rows) => {
        if (!live) return;
        const prior = rows.filter((r) => r.action === 'preferences');
        setRuns(prior);
        if (prior.length && !useDrafts.getState()[project]?.runId) patch({ runId: prior[0].id });
      })
      .catch((e) => {
        if (live) setError(String(e));
      });
    return () => {
      live = false;
    };
  }, [project, storagePath]);

  useEffect(() => {
    if (!native || !draft.runId) return;
    let live = true;
    let offset = 0;
    let timer: ReturnType<typeof setTimeout>;
    setMetric({ step: 0, train: 0, valid: 0 });
    async function refresh() {
      try {
        const d = await invoke<Detail>('lab_run_detail', { id: draft.runId, metricsOffset: offset });
        if (!live) return;
        offset = d.metricsOffset;
        setDetail(d);
        setRuns((prev) => [d.status, ...prev.filter((r) => r.id !== d.status.id)]);
        setMetric((prev) =>
          d.metrics.reduce(
            (m, v) => ({
              step: v.iteration ?? m.step,
              train: v.train_loss ?? m.train,
              valid: v.val_loss ?? m.valid,
            }),
            prev,
          ),
        );
        if (d.status.status === 'running') timer = setTimeout(refresh, 1500);
      } catch (e) {
        if (live) {
          setDetail(undefined);
          setError(String(e));
        }
      }
    }
    void refresh();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [draft.runId, project]);

  async function choose(folder: boolean) {
    try {
      setError('');
      const path = await open({ directory: folder, multiple: false });
      if (typeof path !== 'string') return;
      patch(folder ? { model: path } : { dataset: await invoke<string>('lab_read_dataset', { path }) });
    } catch (e) {
      setError(String(e));
    }
  }

  async function start(setup = false) {
    setError('');
    patch({ pending: true });
    try {
      const shared = { backend: 'torch', task: 'text-generation', project_id: project };
      const { model, name, dataset, steps, rank, learning_rate, max_length, beta, device } = draft;
      const config = setup
        ? { ...shared, action: 'setup' }
        : {
            ...shared,
            action: 'preferences',
            model_path: model.trim(),
            dataset,
            name,
            steps: Number(steps),
            rank: Number(rank),
            learning_rate: Number(learning_rate),
            max_length: Number(max_length),
            beta: Number(beta),
            device,
            split_seed: 42,
          };
      const runId = await invoke<string>('lab_start', { config });
      patch({ runId });
    } catch (e) {
      setError(String(e));
    } finally {
      patch({ pending: false });
    }
  }

  async function restore() {
    setError('');
    patch({ pending: true });
    try {
      const config = await invoke<Record<string, unknown>>('lab_training_config', { id: draft.runId });
      if (config.action !== 'preferences') throw Error('Select a preference run.');
      patch({
        model: String(config.model_path),
        name: String(config.name || empty.name),
        dataset: String(config.dataset),
        steps: String(config.steps),
        rank: String(config.rank),
        learning_rate: String(config.learning_rate),
        max_length: String(config.max_length),
        beta: String(config.beta),
        device: String(config.device),
      });
    } catch (e) {
      setError(String(e));
    } finally {
      patch({ pending: false });
    }
  }

  function useAdapter(target: 'playground' | 'arena') {
    openStudio(target, {
      runId: draft.runId,
      model: run?.manifest?.model.path,
      task: 'text-generation',
      backend: 'torch',
    });
  }

  return (
    <section className="pref-view">
      <header>
        <div>
          <small>PYTORCH · DPO</small>
          <h1>Preference training</h1>
          <p>Teach a chat model which answer you prefer. Save the changes as a separate LoRA adapter.</p>
        </div>
        <button onClick={() => openStudio('arena')}>
          Review in Arena <ArrowRight />
        </button>
      </header>
      {!native && <p role="status">Preview mode · Open the desktop app to import files and train locally.</p>}
      {error && <p role="alert">{error}</p>}
      <div className="pref-grid">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void start();
          }}
        >
          <fieldset disabled={busy}>
            <h2>Base model</h2>
            {models.length > 0 && (
              <select
                aria-label="Prepared model"
                value={models.find((m) => m.storagePath === draft.model)?.storagePath ?? ''}
                onChange={(e) => patch({ model: e.target.value })}
              >
                <option value="">Select a downloaded model</option>
                {models.map((m) => (
                  <option key={m.id} value={m.storagePath}>
                    {m.id}
                  </option>
                ))}
              </select>
            )}
            <div className="pref-line">
              <input
                aria-label="Local model folder"
                value={draft.model}
                required
                placeholder="Local Transformers chat model folder"
                onChange={(e) => patch({ model: e.target.value })}
              />
              <button type="button" disabled={!native} onClick={() => void choose(true)}>
                <FolderOpen /> Browse
              </button>
            </div>
            <p>
              Use a small Safetensors model with a chat template. Training loads the full model in memory.
            </p>
            <div className="pref-line">
              <h2>Answer pairs</h2>
              <button type="button" disabled={!!draft.dataset} onClick={() => patch({ dataset: sample })}>
                Try sample
              </button>
              <button type="button" disabled={!native} onClick={() => void choose(false)}>
                <FileUp /> JSONL
              </button>
            </div>
            <textarea
              spellCheck={false}
              aria-label="Preference pairs in JSONL"
              value={draft.dataset}
              placeholder={
                '{"prompt":"One word for winter?","chosen":"Frosty","rejected":"Winter is frosty."}'
              }
              onChange={(e) => patch({ dataset: e.target.value })}
            />
            {pairs.error ? (
              <p role="alert">{pairs.error}</p>
            ) : (
              <p role="status">
                {pairs.ready
                  ? `${pairs.n - 2 * pairs.held} training · ${pairs.held} validation · ${pairs.held} test`
                  : 'Supply at least three unique prompts, one JSON object per line.'}
                {pairs.ready && pairs.held < 10 && ' Small test set. Treat the result as a pipeline check.'}
              </p>
            )}
            <p>
              Use a separate benchmark for final evaluation. Pairs you reviewed in Arena have already
              influenced your choices.
            </p>
            <div className="pref-fields">
              <label>
                Run name
                <input
                  value={draft.name}
                  required
                  maxLength={100}
                  onChange={(e) => patch({ name: e.target.value })}
                />
              </label>
              <label>
                Steps
                <input
                  type="number"
                  value={draft.steps}
                  min={1}
                  max={10000}
                  required
                  onChange={(e) => patch({ steps: e.target.value })}
                />
              </label>
            </div>
            <details>
              <summary>Training settings</summary>
              <div className="pref-fields">
                <label>
                  LoRA rank
                  <input
                    type="number"
                    min={1}
                    max={64}
                    value={draft.rank}
                    required
                    onChange={(e) => patch({ rank: e.target.value })}
                  />
                </label>
                <label>
                  Token limit per sequence
                  <input
                    type="number"
                    min={32}
                    max={2048}
                    value={draft.max_length}
                    required
                    onChange={(e) => patch({ max_length: e.target.value })}
                  />
                </label>
                <label>
                  Beta
                  <input
                    type="number"
                    min={0.01}
                    max={1}
                    step="any"
                    value={draft.beta}
                    required
                    onChange={(e) => patch({ beta: e.target.value })}
                  />
                </label>
                <label>
                  Learning rate
                  <input
                    type="number"
                    min={1e-7}
                    max={0.01}
                    step="any"
                    value={draft.learning_rate}
                    required
                    onChange={(e) => patch({ learning_rate: e.target.value })}
                  />
                </label>
                <label>
                  Device
                  <select value={draft.device} onChange={(e) => patch({ device: e.target.value })}>
                    <option value="auto">Auto · CUDA or CPU</option>
                    <option value="cpu">CPU</option>
                    <option value="mps">Apple MPS</option>
                  </select>
                </label>
              </div>
              <p>
                Each step uses one pair. The split stays fixed for the same data. Beta controls the strength
                of the reference-model constraint.
              </p>
            </details>
            <div className="pref-line">
              <button
                type="submit"
                className="pref-main"
                disabled={!native || !pairs.ready || !draft.model.trim()}
              >
                Train adapter <ArrowRight />
              </button>
              <button type="button" disabled={!native} onClick={() => void start(true)}>
                Prepare PyTorch
              </button>
            </div>
          </fieldset>
        </form>
        <aside>
          <h2>Run results</h2>
          {runs.length > 0 && (
            <select
              aria-label="Saved preference run"
              value={draft.runId}
              disabled={busy}
              onChange={(e) => patch({ runId: e.target.value })}
            >
              {runs.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.name || r.action} · {new Date(Number(r.id.split('-')[0])).toLocaleString()}
                </option>
              ))}
            </select>
          )}
          {!run && (
            <div className="pref-empty">
              <SlidersHorizontal />
              <h3>Start with two answers</h3>
              <p>
                In Arena, vote for one response to each prompt and send your votes here. You can also paste
                your own pairs.
              </p>
              <p>
                Direct preference optimization increases the relative likelihood of chosen answers. Validation
                loss selects the adapter to keep.
              </p>
            </div>
          )}
          {run && (
            <>
              <p role="status">
                {run.status.action === 'setup' ? 'PyTorch setup' : 'Preference training'} ·{' '}
                {run.status.status}
              </p>
              {metric.step > 0 && (
                <>
                  <progress
                    aria-label="Training steps"
                    max={run.manifest?.settings.steps || draft.steps}
                    value={metric.step}
                  />
                  <p>
                    Step {metric.step} · Loss {metric.train.toFixed(4)}{' '}
                    {metric.valid > 0 && '· Validation ' + metric.valid.toFixed(4)}
                  </p>
                </>
              )}
              {running && (
                <button
                  onClick={() =>
                    void invoke('lab_cancel', { id: draft.runId }).catch((e) => setError(String(e)))
                  }
                >
                  Stop run
                </button>
              )}
              {run.error && <p role="alert">{run.error.message}</p>}
              {result && run.status.action === 'preferences' && run.status.status === 'completed' && (
                <>
                  <h3>
                    {result.improved} of {result.tested} test pairs improved
                  </h3>
                  <p>{result.message}</p>
                  <p>
                    Best step {result.best_step} · Mean log odds change {result.mean_delta.toFixed(3)}
                  </p>
                  {result.tested < 10 && (
                    <p>Small test set. Check fresh prompts before drawing conclusions.</p>
                  )}
                  <div className="pref-line">
                    <button className="pref-main" onClick={() => useAdapter('playground')}>
                      Try adapter
                    </button>
                    <button onClick={() => useAdapter('arena')}>Compare in Arena</button>
                  </div>
                </>
              )}
              {!busy && run.status.action === 'preferences' && (
                <button disabled={draft.pending} onClick={() => void restore()}>
                  Replace draft with saved pairs and settings
                </button>
              )}
              <details>
                <summary>Runtime log</summary>
                <pre>{run.log}</pre>
              </details>
            </>
          )}
        </aside>
      </div>
    </section>
  );
}
