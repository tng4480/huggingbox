import { useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { open } from '@tauri-apps/plugin-dialog';
import { revealItemInDir } from '@tauri-apps/plugin-opener';
import { Download, FolderOpen, Server, Upload } from 'lucide-react';
import {
  openStudio,
  takeHandoff,
  useStudio,
  type Handoff,
} from '../../stores/studio';
import {
  parameters,
  type Config,
  type Detail,
  type Run,
} from '../experiments/recipe';
import { original } from '../experiments/sweep';
import Button from '../shared/Button';
import './portable.css';

type Report = {
  job_id: string;
  task: string;
  test_count: number;
  seconds: number;
  steps: number;
  base: number;
  trained: number;
  model_sha256: string;
  split_id: string;
  device: string;
};
type Receipt = { id: string; path: string };
const native = '__TAURI_INTERNALS__' in window;
const percent = (value: number) => (value * 100).toFixed(1) + '%';

function stored<T>(key: string): T[] {
  try {
    const items = JSON.parse(localStorage.getItem(key) || '[]');
    return Array.isArray(items) ? items.slice(0, 20) : [];
  } catch {
    return [];
  }
}

async function savedConfig(id: string, projectId: string) {
  const { status, manifest } = await invoke<Detail>('lab_run_detail', { id });
  if (
    !manifest?.model?.sha256 ||
    (status.projectId || 'default') !== projectId ||
    status.action !== 'train' ||
    status.status !== 'completed'
  ) {
    throw Error('Select a completed training run from this project.');
  }
  const saved = await original(status, manifest);
  return {
    ...saved,
    model_sha256: manifest.model.sha256,
    split_id: manifest.split_id,
  };
}

export default function PortableView() {
  const projectId = useStudio((s) => s.projectId);
  return <ProjectJobs key={projectId} projectId={projectId} />;
}

function ProjectJobs({ projectId }: { projectId: string }) {
  const key = 'hb-portable-v1-' + projectId;
  const [draft, setDraft] = useState<Handoff['config']>();
  const [selected, setSelected] = useState('');
  const [runs, setRuns] = useState<Run[]>([]);
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [receipt, setReceipt] = useState<Receipt>();
  const [reports, setReports] = useState(() => stored<Report>(key));
  const [ids, setIds] = useState(() => stored<string>(key + '-ids'));
  useEffect(() => {
    const incoming = takeHandoff('portable');
    if (incoming?.config) {
      setDraft(incoming.config);
      setSelected('draft');
    } else if (incoming?.runId) setSelected(incoming.runId);
    if (!native) return;
    let live = true;
    invoke<Run[]>('lab_runs', { projectId, limit: 500, offset: 0 })
      .then((rows) => {
        if (live)
          setRuns(
            rows.filter(
              (r) =>
                r.action === 'train' &&
                r.status === 'completed' &&
                r.backend === 'torch' &&
                (!r.task ||
                  ['text-generation', 'text-classification'].includes(r.task)),
            ),
          );
      })
      .catch((e) => {
        if (live) setError(String(e));
      });
    return () => {
      live = false;
    };
  }, [projectId]);

  async function transfer(mode: 'export' | 'import') {
    setError('');
    setBusy(true);
    try {
      if (mode === 'import') {
        const path = await open({
          title: 'Import a GPU worker report',
          filters: [{ name: 'Report', extensions: ['json'] }],
        });
        if (!path) return;
        const report = await invoke<Report>('portable_import', { path });
        const next = [
          report,
          ...reports.filter((r) => r.job_id !== report.job_id),
        ].slice(0, 20);
        setReports(next);
        localStorage.setItem(key, JSON.stringify(next));
      } else {
        if (!selected || !confirmed) return;
        const config =
          selected === 'draft'
            ? { ...draft, ...parameters(draft as Partial<Config>) }
            : await savedConfig(selected, projectId);
        const parent = await open({
          title: 'Choose a private destination',
          directory: true,
        });
        if (!parent) return;
        const saved = await invoke<Receipt>('portable_export', {
          parent,
          config,
        });
        setReceipt(saved);
        setConfirmed(false);
        const next = [saved.id, ...ids.filter((id) => id !== saved.id)].slice(
          0,
          20,
        );
        setIds(next);
        localStorage.setItem(key + '-ids', JSON.stringify(next));
      }
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="portable" aria-label="Portable GPU jobs">
      <div className="portable-inner">
        <div className="portable-kicker">
          <Server size={17} /> Offline transfer
        </div>
        <h1>GPU jobs</h1>
        <p>
          Train on a separate CUDA machine you control. HuggingBox writes local
          files and leaves the transfer to you.
        </p>
        {!native && (
          <p role="status">
            Open the desktop app to export a job or import a report.
          </p>
        )}
        {error && <p role="alert">{error}</p>}
        <div className="portable-grid">
          <section>
            <h2>1 · Package training</h2>
            <label htmlFor="portable-source">PyTorch text training</label>
            <select
              id="portable-source"
              disabled={busy}
              value={selected}
              onChange={(e) => {
                setSelected(e.target.value);
                setConfirmed(false);
                setReceipt(undefined);
                setError('');
              }}
            >
              <option value="">Select a saved run</option>
              {draft && (
                <option value="draft">
                  Current Lab draft · {String(draft.task)} ·{' '}
                  {String(draft.steps)} steps
                </option>
              )}
              {selected &&
                selected !== 'draft' &&
                !runs.some((r) => r.id === selected) && (
                  <option value={selected}>Run {selected}</option>
                )}
              {runs.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.name || r.model || r.task} ·{' '}
                  {new Date(Number(r.id.split('-')[0])).toLocaleString()}
                </option>
              ))}
            </select>
            <p>
              To start without a saved run, choose PyTorch in Lab and select
              Export GPU job. Each job starts with a base checkpoint.
            </p>
            <label className="portable-confirm">
              <input
                type="checkbox"
                checked={confirmed}
                disabled={!selected || busy}
                onChange={(e) => setConfirmed(e.target.checked)}
              />
              Include the complete dataset in plain text, including held-out
              examples.
            </label>
            <div className="portable-actions">
              <Button
                variant="primary"
                disabled={!native || !confirmed || !selected || busy}
                onClick={() => void transfer('export')}
                icon={<Upload size={16} />}
              >
                Export job
              </Button>
              <Button onClick={() => openStudio('lab', { tab: 'train' })}>
                Open Lab
              </Button>
            </div>
            {receipt && (
              <div role="status">
                <p>Saved to {receipt.path}</p>
                <Button
                  icon={<FolderOpen size={16} />}
                  onClick={() =>
                    void revealItemInDir(receipt.path).catch((e) =>
                      setError(String(e)),
                    )
                  }
                >
                  Show job
                </Button>
              </div>
            )}
          </section>
          <section>
            <h2>2 · Run on the host</h2>
            <p>
              Copy your folder to a trusted machine with CUDA PyTorch,
              Transformers and PEFT. The included README covers offline setup.
            </p>
            <code>
              python -m hf_auto_runner.portable --model "/path/to/checkpoint"
            </code>
            <p>
              Supply a local Transformers checkpoint. Saved runs verify its
              fingerprint. Weights and environments stay out of the transfer.
            </p>
            <h2>3 · Bring back scores</h2>
            <p>
              Copy only <strong>output/report.json</strong> back. Trained
              weights and raw examples stay on the host.
            </p>
            <Button
              variant="secondary"
              disabled={!native || busy}
              icon={<Download size={16} />}
              onClick={() => void transfer('import')}
            >
              Import report
            </Button>
          </section>
        </div>
        <h2>Imported reports</h2>
        <p>
          Latest 20 jobs in this project. A matching job ID links a report to an
          export. Scores are supplied by the worker and are unverified.
        </p>
        {!reports.length && (
          <p className="portable-empty">
            No reports yet. Each report compares the original and trained model
            on the same test set.
          </p>
        )}
        {reports.map((r) => (
          <article key={r.job_id}>
            <h3>
              {r.task === 'text-generation'
                ? 'Exact match'
                : 'Accuracy · fresh head baseline'}{' '}
              · {r.test_count} test examples
            </h3>
            <div className="portable-score">
              {percent(r.base)} → {percent(r.trained)}
            </div>
            <p>
              {ids.includes(r.job_id) ? 'Job ID matched' : 'Unknown export'} ·{' '}
              {r.device.toUpperCase()} · {r.steps} steps ·{' '}
              {r.seconds.toFixed(1)}s
            </p>
            {r.test_count < 20 && (
              <p>
                Small test set. Check the individual examples before drawing
                conclusions.
              </p>
            )}
            <details>
              <summary>Fingerprints</summary>
              <code>
                Job {r.job_id}
                <br />
                Base {r.model_sha256}
                <br />
                Split {r.split_id}
              </code>
            </details>
          </article>
        ))}
      </div>
    </section>
  );
}
