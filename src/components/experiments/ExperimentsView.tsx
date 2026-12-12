import { useEffect, useRef, useState } from 'react';
import { listen } from '@tauri-apps/api/event';
import { invoke } from '@tauri-apps/api/core';
import {
  FlaskConical,
  Upload,
  Plus,
  RefreshCw,
  Square,
  ArrowRight,
  Trophy,
} from 'lucide-react';
import { openStudio, takeHandoff, useStudio } from '../../stores/studio';

import {
  recommendation,
  validationLoss,
  parseRecipe,
  type Run,
} from './recipe';
import { outcome } from './proposals';
import { stopSweep, useSweep } from './sweep';
import RunPanel from './RunPanel';
import './experiments.css';

const pageSize = 50;
const aliasKey = 'huggingbox.experiments.names';
function aliases(): Record<string, string> {
  try {
    return JSON.parse(localStorage.getItem(aliasKey) || '{}') || {};
  } catch {
    return {};
  }
}

export default function ExperimentsView() {
  const projectId = useStudio((s) => s.projectId);
  const [runs, setRuns] = useState<Run[]>([]);
  const [pendingRecipe, setPendingRecipe] =
    useState<ReturnType<typeof parseRecipe>>();
  const [selected, setSelected] = useState('');
  const [search, setSearch] = useState('');
  const [filter, setFilter] = useState('');
  const [names, setNames] = useState(aliases);
  const [revision, setRevision] = useState(0);
  const [offset, setOffset] = useState(0);
  const [hasMore, setMore] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const file = useRef<HTMLInputElement>(null);
  const sweep = useSweep();
  useEffect(() => {
    const incoming = takeHandoff('experiments');
    if (incoming?.runId) setSelected(incoming.runId);
  }, []);
  useEffect(() => {
    setRuns([]);
    setPendingRecipe(undefined);
    setError('');
    setOffset(0);
    setSearch('');
    setFilter('');
    if (!('__TAURI_INTERNALS__' in window)) return;
    let live = true;
    const subscription = listen<Run>('lab-status', ({ payload: r }) => {
      if (!live || (r.projectId || 'default') !== projectId) return;
      // Use the event metadata directly. Avoid rescanning older history for
      // each trial as users page through a large project.
      setRuns((prior) =>
        prior.some((item) => item.id === r.id)
          ? prior.map((item) => (item.id === r.id ? r : item))
          : [r, ...prior],
      );
    });
    subscription.catch((e) => {
      if (live) setError(String(e));
    });
    return () => {
      live = false;
      void subscription.then((off) => off()).catch(() => {});
    };
  }, [projectId]);
  useEffect(() => {
    let live = true;
    async function load() {
      setLoading(true);
      try {
        const page =
          '__TAURI_INTERNALS__' in window
            ? await invoke<Run[]>('lab_runs', {
                projectId,
                offset,
                limit: pageSize + 1,
              })
            : [];
        if (!live) return;
        const visible = page.slice(0, pageSize);
        setRuns((prev) => {
          const rows = new Map((offset ? prev : []).map((r) => [r.id, r]));
          for (const run of visible) rows.set(run.id, run);
          return Array.from(rows.values());
        });
        setSelected((prev) => prev || visible[0]?.id || '');
        setMore(page.length > pageSize);
      } catch (e) {
        if (live) setError(String(e));
      } finally {
        if (live) setLoading(false);
      }
    }
    void load();
    return () => {
      live = false;
    };
  }, [offset, revision, projectId]);

  const name = (r: Run) =>
    names[r.id] || r.name || r.model || `${r.action} · ${r.id.split('-')[0]}`;
  const shown = runs.filter(
    (r) =>
      (!filter || (filter === 'sweep' ? r.sweepId : r.action === filter)) &&
      [name(r), r.id, r.model, r.task, r.backend, r.status]
        .join(' ')
        .toLowerCase()
        .includes(search.trim().toLowerCase()),
  );
  const run = shown.find((r) => r.id === selected) || shown[0];
  function rename(value: string) {
    const next = { ...names };
    if (value) next[run.id] = value;
    else delete next[run.id];
    try {
      localStorage.setItem(aliasKey, JSON.stringify(next));
      setNames(next);
    } catch {
      setError('Name could not be saved. Check available storage.');
    }
  }
  async function loadRecipe(input: File) {
    try {
      if (input.size > 65536)
        throw Error('Recipes must be smaller than 64 KiB.');
      const recipe = parseRecipe(await input.text());
      if (projectId === useStudio.getState().projectId) {
        setPendingRecipe(recipe);
        setError('');
      }
    } catch (e) {
      setPendingRecipe(undefined);
      setError(String(e));
    }
  }
  function applyRecipe() {
    if (!pendingRecipe) return;
    const { settings, model, dataset, split } = pendingRecipe;
    openStudio('lab', {
      model: '',
      dataset: '',
      task: settings.task,
      backend: settings.backend,
      tab: 'train',
      config: {
        ...settings,
        expected_model_sha256: model,
        expected_dataset_sha256: dataset,
        expected_split_id: split,
      },
    });
  }
  const recent =
    sweep.message && sweep.projectId === projectId && sweep.sweepId;
  const latest = recent || run?.sweepId || runs.find((r) => r.sweepId)?.sweepId;
  const cohort = latest ? runs.filter((r) => r.sweepId === latest) : [];
  const best = recommendation(cohort);
  return (
    <div className="exp-view">
      <div className="exp-body">
        <header className="exp-line">
          <div>
            <h1>Experiments</h1>
            <p>
              Compare training runs, repeat a recipe or test a range of
              settings.
            </p>
          </div>
          <div className="exp-line">
            <input
              type="file"
              accept=".json,application/json"
              hidden
              ref={file}
              aria-label="Training recipe"
              onChange={(e) => {
                const input = e.currentTarget.files?.[0];
                e.currentTarget.value = '';
                if (input) void loadRecipe(input);
              }}
            />
            <button onClick={() => file.current?.click()}>
              <Upload />
              Import recipe
            </button>
            <button
              className="exp-primary"
              onClick={() => openStudio('lab', { tab: 'train' })}
            >
              <Plus />
              Train in Lab
            </button>
          </div>
        </header>
        {pendingRecipe && (
          <section className="exp-card">
            <h2>Review imported recipe</h2>
            {pendingRecipe.requiresCheckpoint && (
              <p className="exp-warning">
                This recipe continued an earlier checkpoint. Re-select the
                matching checkpoint in Lab before training to reproduce the run.
              </p>
            )}
            <p>
              {pendingRecipe.settings.task} · {pendingRecipe.settings.backend} ·{' '}
              {pendingRecipe.settings.steps} steps · learning rate{' '}
              {pendingRecipe.settings.learning_rate}
            </p>
            <p>
              Loading these settings replaces this task’s Lab draft. Select
              matching local weights and data in Lab before training.
            </p>
            <div className="exp-line">
              <button onClick={applyRecipe}>
                <ArrowRight />
                Replace Lab draft
              </button>
              <button onClick={() => setPendingRecipe(undefined)}>
                Cancel
              </button>
            </div>
          </section>
        )}
        {error && (
          <div role="alert" className="exp-line">
            {error}
            <button
              onClick={() => {
                setError('');
                setRevision((n) => n + 1);
              }}
            >
              Dismiss & refresh
            </button>
          </div>
        )}
        {sweep.message && sweep.projectId === projectId && (
          <div className="exp-line exp-summary" role="status">
            {sweep.message}
            {sweep.active ? (
              <button
                disabled={sweep.stopping}
                onClick={() => void stopSweep()}
              >
                <Square />
                Stop sweep
              </button>
            ) : (
              <button onClick={() => useSweep.setState({ message: '' })}>
                Dismiss
              </button>
            )}
          </div>
        )}
        {sweep.active && sweep.projectId !== projectId && (
          <p className="exp-summary" role="status">
            A sweep is running in another project.
          </p>
        )}
        {best && !sweep.active && (
          <div className="exp-line exp-summary">
            <Trophy />
            Lowest validation loss among {cohort.length} loaded trials ·{' '}
            {validationLoss(best)?.toFixed(4)}
            <button
              onClick={() => {
                setFilter('');
                setSearch('');
                setSelected(best.id);
              }}
            >
              {name(best)}
              <ArrowRight />
            </button>
            <p>{outcome(cohort)}</p>
          </div>
        )}
        {loading && !runs.length ? (
          <p role="status">Loading project history…</p>
        ) : !runs.length ? (
          <section className="exp-empty exp-card">
            <FlaskConical />
            <h2>Start your first experiment</h2>
            <p>
              Train a small model in Lab. Its settings, validation results and
              checkpoint will appear here.
            </p>
            <div className="exp-line">
              <button onClick={() => openStudio('projects')}>
                <FlaskConical />
                Starter projects
              </button>
              <button onClick={() => openStudio('datasets')}>
                <ArrowRight />
                Prepare a dataset
              </button>
            </div>
          </section>
        ) : (
          <div className="exp-layout">
            <section className="exp-card exp-history">
              <div className="exp-line">
                <h2>Run history · {shown.length}</h2>
                <button
                  aria-label="Refresh project history"
                  onClick={() => {
                    setOffset(0);
                    setRevision((n) => n + 1);
                  }}
                  disabled={loading}
                >
                  <RefreshCw />
                </button>
              </div>
              <input
                type="search"
                aria-label="Search loaded runs"
                placeholder="Search loaded runs"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
              <select
                value={filter}
                aria-label="Filter runs"
                onChange={(e) => setFilter(e.target.value)}
              >
                <option value="">All activities</option>
                <option value="train">Training</option>
                <option value="sweep">Sweep trials</option>
                <option value="preferences">Preferences</option>
                <option value="evaluate">Evaluation</option>
                <option value="inspect">Inspection</option>
              </select>
              <div className="exp-list">
                {!shown.length && <p>No matches in loaded history.</p>}
                {shown.map((r) => (
                  <button
                    key={r.id}
                    aria-pressed={run?.id === r.id}
                    onClick={() => setSelected(r.id)}
                  >
                    <strong>{name(r)}</strong>
                    {Number.isFinite(validationLoss(r)) && (
                      <span>
                        Validation loss · {validationLoss(r)?.toFixed(4)}
                      </span>
                    )}
                    <span>
                      {r.action} · {r.backend} ·{' '}
                      <span className="exp-status" data-state={r.status}>
                        {r.status}
                      </span>
                    </span>
                    <span>
                      {new Date(Number(r.id.split('-')[0])).toLocaleString()}
                    </span>
                  </button>
                ))}
              </div>
              {hasMore && (
                <button
                  disabled={loading}
                  onClick={() => setOffset(runs.length)}
                >
                  Load older runs
                </button>
              )}
            </section>
            {run && (
              <RunPanel
                key={run.id}
                run={run}
                runs={runs}
                name={name}
                rename={rename}
                projectId={projectId}
              />
            )}
          </div>
        )}
      </div>
    </div>
  );
}
