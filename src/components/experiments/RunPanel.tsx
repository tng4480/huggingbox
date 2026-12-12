import { useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import {
  ArrowUpRight,
  Download,
  Copy,
  GitCompare,
  SlidersHorizontal,
  Cloud,
} from 'lucide-react';
import { openStudio, useStudio, type StudioTask } from '../../stores/studio';
import { exportText } from '../../services/exportFile';
import { confirmDialog } from '../../services/dialogs';
import { original } from './sweep';
import { recipe, type Detail, type Run, type Manifest } from './recipe';
import SweepPanel from './SweepPanel';

type Props = {
  run: Run;
  runs: Run[];
  name: (r: Run) => string;
  rename: (name: string) => void;
  projectId: string;
};

function useDetail(id: string, status?: string) {
  const [data, setData] = useState<Detail>();
  const [error, setError] = useState('');
  useEffect(() => {
    let live = true;
    setData(undefined);
    setError('');
    if (id)
      invoke<Detail>('lab_run_detail', {
        id,
        metricsOffset: Number.MAX_SAFE_INTEGER,
      })
        .then((d) => {
          if (live) setData(d);
        })
        .catch((e) => {
          if (live) setError(String(e));
        });
    return () => {
      live = false;
    };
  }, [id, status]);
  return { data, error };
}

function fields(manifest: Manifest) {
  const { model, dataset, split, settings } = recipe(manifest);
  const result: Record<string, string | number> = { ...settings };
  if (settings.task === 'text-generation') delete result.training_method;
  else {
    delete result.rank;
    delete result.layers;
  }
  if (settings.backend !== 'mlx') delete result.layers;
  if (model) result.model = model;
  if (dataset) result.dataset = dataset;
  if (split) result.split = split;
  return result;
}
function brief(value?: string | number) {
  if (typeof value === 'string' && value.length === 64)
    return <span title={value}>{value.slice(0, 10)}…</span>;
  return value ?? '—';
}

export default function RunPanel({
  run,
  runs,
  name,
  rename,
  projectId,
}: Props) {
  const [mode, setMode] = useState<'settings' | 'compare' | 'sweep'>(
    'settings',
  );
  const [other, setOther] = useState('');
  const { data, error } = useDetail(run.id, run.status);
  const { data: second, error: compareError } = useDetail(
    mode === 'compare' ? other : '',
  );
  const [actionError, setActionError] = useState('');
  const [busy, setBusy] = useState(false);
  const manifest = data?.manifest;
  const train = run.action === 'train' && !!manifest?.settings;
  const changedSplit =
    !!second &&
    (!manifest?.split_id || manifest.split_id !== second.manifest?.split_id);
  const task = (run.task || 'text-generation') as StudioTask;
  let a: ReturnType<typeof fields> = {};
  let b: ReturnType<typeof fields> = {};
  let invalid = '';
  try {
    if (train) a = fields(manifest!);
    if (second?.manifest?.settings) b = fields(second.manifest);
  } catch (e) {
    invalid = String(e);
  }
  async function act(fn: () => Promise<void>) {
    setBusy(true);
    setActionError('');
    try {
      await fn();
    } catch (e) {
      setActionError(String(e));
    } finally {
      setBusy(false);
    }
  }
  async function reproduce() {
    if (!manifest) return;
    const config = await original(run, manifest);
    if (
      !(await confirmDialog(
        'Replace the current Lab model, training settings and dataset draft with this run? Review them in Lab before training.',
        { okLabel: 'Load run' },
      ))
    )
      return;
    if (projectId !== useStudio.getState().projectId) return;
    openStudio('lab', {
      task,
      model: config.model_path,
      backend: config.backend,
      dataset: config.dataset,
      tab: 'train',
      config: { ...config, name: name(run) + ' copy' },
    });
  }
  return (
    <article className="exp-card">
      <div className="exp-line">
        <span className="exp-overline">
          {run.action} · {run.backend}
        </span>
        <span className="exp-status" data-state={run.status}>
          {run.status}
        </span>
      </div>
      <label>
        Run name
        <input
          maxLength={80}
          defaultValue={name(run)}
          onBlur={(e) => {
            const next = e.target.value.trim();
            if (next !== name(run)) rename(next);
            e.target.value = next || run.name || run.model || run.action;
          }}
          onKeyDown={(e) => {
            if (e.key === 'Enter') e.currentTarget.blur();
          }}
        />
      </label>
      <p>
        {run.model && run.model + ' · '}
        {task} · {new Date(Number(run.id.split('-')[0])).toLocaleString()}
      </p>
      {error && <p role="alert">{error}</p>}
      {!data && !error && <p role="status">Loading run…</p>}
      {data?.error?.message && <p role="alert">{data.error.message}</p>}
      {data?.result?.message && <p>{data.result.message}</p>}
      {data?.result?.scores && (
        <p className="exp-summary">
          {Object.entries(data.result.scores)
            .map(([k, v]) => `${k} ${(v * 100).toFixed(1)}%`)
            .join(' · ')}
        </p>
      )}
      {manifest && (
        <div className="exp-stats">
          <span>
            Validation loss
            <strong>
              {(manifest.full_val_loss ?? manifest.best_val_loss)?.toFixed(4) ??
                '—'}
            </strong>
          </span>
          <span>
            Best step<strong>{manifest.best_step ?? '—'}</strong>
          </span>
          <span>
            Training rows<strong>{manifest.split_counts?.train ?? '—'}</strong>
          </span>
          <span>
            Storage
            <strong>
              {run.bytes ? (run.bytes / 2 ** 20).toFixed(1) + ' MiB' : '—'}
            </strong>
          </span>
        </div>
      )}
      <div className="exp-line">
        <button
          onClick={() =>
            run.action === 'preferences'
              ? openStudio('preferences', { runId: run.id })
              : openStudio('lab', {
                  runId: run.id,
                  backend: run.backend,
                  task,
                  tab:
                    run.action === 'train' && run.status === 'completed'
                      ? 'compare'
                      : run.action === 'inspect'
                        ? 'inspect'
                        : 'train',
                })
          }
        >
          <ArrowUpRight />
          {run.action === 'preferences' ? 'Open preferences' : 'Open in Lab'}
        </button>
        {train && !invalid && (
          <>
            <button disabled={busy} onClick={() => void act(reproduce)}>
              <Copy />
              Recreate in Lab
            </button>
            <button
              disabled={busy}
              onClick={() =>
                void act(() =>
                  exportText(
                    'recipe-' + run.id + '.json',
                    JSON.stringify(recipe(manifest!), null, 2),
                  ),
                )
              }
            >
              <Download />
              Export recipe
            </button>
            {run.backend === 'torch' && task !== 'image-classification' && (
              <button onClick={() => openStudio('portable', { runId: run.id })}>
                <Cloud />
                Export GPU job
              </button>
            )}
          </>
        )}
      </div>
      {(actionError || invalid) && <p role="alert">{actionError || invalid}</p>}
      {train && !invalid && (
        <>
          <p>
            Recipes include settings and hashes. Data, paths, weights and Python
            overrides stay local.
          </p>
          <nav aria-label="Run details" className="exp-line exp-tabs">
            <button
              aria-pressed={mode === 'settings'}
              onClick={() => setMode('settings')}
            >
              Settings
            </button>
            <button
              aria-pressed={mode === 'compare'}
              onClick={() => setMode('compare')}
            >
              <GitCompare />
              Compare
            </button>
            {run.status === 'completed' && !manifest?.settings?.resume_id && (
              <button
                aria-pressed={mode === 'sweep'}
                onClick={() => setMode('sweep')}
              >
                <SlidersHorizontal />
                Advisor & sweep
              </button>
            )}
          </nav>
          {mode === 'sweep' ? (
            <SweepPanel run={run} manifest={manifest!} projectId={projectId} />
          ) : (
            <>
              {mode === 'compare' && (
                <>
                  <label>
                    Compare with
                    <select
                      value={other}
                      onChange={(e) => setOther(e.target.value)}
                    >
                      <option value="">Select another training run</option>
                      {runs
                        .filter(
                          (r) =>
                            r.action === 'train' &&
                            r.id !== run.id &&
                            r.status === 'completed',
                        )
                        .map((r) => (
                          <option key={r.id} value={r.id}>
                            {name(r)} ·{' '}
                            {new Date(
                              Number(r.id.split('-')[0]),
                            ).toLocaleString()}
                          </option>
                        ))}
                    </select>
                  </label>
                  {compareError && <p role="alert">{compareError}</p>}
                  {changedSplit && (
                    <p className="exp-warning">
                      Split IDs differ or are missing. Scores cannot be ranked
                      fairly.
                    </p>
                  )}
                </>
              )}
              <table>
                <thead>
                  <tr>
                    <th>Setting</th>
                    <th>Selected</th>
                    {second && <th>Comparison</th>}
                  </tr>
                </thead>
                <tbody>
                  {[...new Set([...Object.keys(a), ...Object.keys(b)])].map(
                    (key) => (
                      <tr
                        key={key}
                        className={
                          second && a[key] !== b[key] ? 'exp-changed' : ''
                        }
                      >
                        <th>
                          {key.replace(/_/g, ' ')}
                          {second && a[key] !== b[key] ? ' ≠' : ''}
                        </th>
                        <td>{brief(a[key])}</td>
                        {second && <td>{brief(b[key])}</td>}
                      </tr>
                    ),
                  )}
                  {second && (
                    <tr>
                      <th>Selection loss</th>
                      <td>{manifest?.best_val_loss?.toFixed(4) ?? '—'}</td>
                      <td>
                        {second.manifest?.best_val_loss?.toFixed(4) ?? '—'}
                      </td>
                    </tr>
                  )}
                  {second && (
                    <tr>
                      <th>Full validation loss</th>
                      <td>{manifest?.full_val_loss?.toFixed(4) ?? '—'}</td>
                      <td>
                        {second.manifest?.full_val_loss?.toFixed(4) ?? '—'}
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </>
          )}
        </>
      )}
    </article>
  );
}
