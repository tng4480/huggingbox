import { useEffect, useMemo, useState } from 'react';
import { create } from 'zustand';
import {
  ArrowRight,
  Database,
  Download,
  ScatterChart,
  FileUp,
  FlaskConical,
  GitCompare,
  History,
  Plus,
  Save,
  Trash2,
} from 'lucide-react';
import { exportText } from '../../services/exportFile';
import { openStudio, takeHandoff, useStudio } from '../../stores/studio';
import {
  analyse,
  MAX_ROWS,
  parseSource,
  sample,
  serialize,
  TASKS,
  type Dataset,
  type Task,
} from './dataset';
import {
  fingerprint,
  listVersions,
  readVersion,
  removeVersion,
  saveVersion,
  type Version,
} from './versions';
import ImportPanel, { type Staged } from './ImportPanel';
import ExamplesTable from './ExamplesTable';
import Overview from './Overview';
import './datasets.css';

type Draft = { data: Dataset; saved?: string };
const useDrafts = create<{ byProject: Record<string, Draft> }>(() => ({ byProject: {} }));

export default function DatasetsView() {
  const project = useStudio((s) => s.projectId);
  return <Workspace key={project} project={project} />;
}

function Workspace({ project }: { project: string }) {
  const draft = useDrafts((s) => s.byProject[project]);
  const data = draft?.data;
  const incoming = useStudio((s) => s.incoming.datasets);
  const [source, stage] = useState<Staged | null>(null);
  const [importing, setImporting] = useState(false);
  const [creating, setCreating] = useState(false);
  const [versions, setVersions] = useState<Version[]>([]);
  const [history, setHistory] = useState(false);
  const [pending, setPending] = useState<Version>();
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const [table, setTable] = useState(0);
  const [send, setSend] = useState<'arena' | 'lab'>();
  const [editing, setEditing] = useState(false);
  const [startTask, setStartTask] = useState<Task>('text-classification');
  const stats = useMemo(() => (data ? analyse(data.task, data.rows) : null), [data?.task, data?.rows]);

  useEffect(() => {
    let live = true;
    void listVersions(project)
      .then((rows) => {
        if (live) setVersions(rows);
      })
      .catch(() => {
        if (live) setError('Local versions are unavailable. Export JSONL to keep your work.');
      });
    return () => {
      live = false;
    };
  }, [project]);
  useEffect(() => {
    if (!incoming) return;
    const handoff = takeHandoff('datasets');
    if (!handoff?.dataset) return;
    try {
      const parsed = parseSource(handoff.dataset);
      stage({ ...parsed, task: handoff.task ?? parsed.task, name: 'Imported examples' });
      setImporting(true);
      setCreating(false);
    } catch (e) {
      setError(String(e));
    }
  }, [incoming]);

  function update(next: Dataset, saved?: string) {
    useDrafts.setState((s) => ({ byProject: { ...s.byProject, [project]: { data: next, saved } } }));
    setMessage('');
    setError('');
    setSend(undefined);
  }
  function replace(next: Dataset, saved?: string) {
    update(next, saved);
    setPending(undefined);
    setTable((n) => n + 1);
    setCreating(false);
    setHistory(false);
    setImporting(false);
    stage(null);
    setEditing(false);
  }
  async function run(action: () => Promise<void>) {
    setBusy(true);
    setError('');
    setMessage('');
    try {
      await action();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }
  function save() {
    if (!data) return;
    void run(async () => {
      const v = await saveVersion(project, data);
      update({ ...data, name: v.name }, v.hash);
      setVersions((all) => [v, ...all.filter((item) => item.hash !== v.hash)]);
      setMessage('Saved locally · ' + v.name + ' · ' + v.hash.slice(0, 10));
    });
  }
  function handoff(view: 'lab' | 'arena' | 'explore') {
    if (!data) return;
    void run(async () => {
      const { task, rows } = data;
      const text = serialize(
        task,
        view === 'arena' ? rows.map(({ input, target }) => ({ input, target })) : rows,
      );
      const { hash } = await fingerprint(text);
      if (useStudio.getState().projectId === project)
        openStudio(view, {
          task,
          dataset: text,
          datasetId: hash,
          tab: view === 'lab' ? 'train' : undefined,
        });
    });
  }
  const arenaIssue = !data
    ? ''
    : data.rows.length > 500
      ? 'Arena supports up to 500 rows.'
      : data.rows.some((row) => row.context?.length)
        ? 'Multi-turn examples require Lab.'
        : data.rows.some((row) => !row.input.trim())
          ? 'Fill missing inputs for Arena.'
          : '';
  const disabled = editing || busy;
  return (
    <div className="ds-root">
      <div className="ds-workspace">
        <header className="ds-row">
          <div>
            <h1>Dataset Studio</h1>
            <p>Prepare examples, check quality and save versions on this device.</p>
          </div>
          <div className="ds-row ds-end">
            {data && (
              <button
                disabled={disabled}
                aria-expanded={creating}
                onClick={() => {
                  setCreating(!creating);
                  setImporting(false);
                  stage(null);
                }}
              >
                <Plus />
                New
              </button>
            )}
            <button
              disabled={disabled}
              aria-expanded={history}
              onClick={() => {
                setHistory(!history);
                setPending(undefined);
              }}
            >
              <History />
              Versions · {versions.length}
            </button>
            <button
              disabled={disabled}
              aria-expanded={importing}
              className={!data ? 'ds-primary' : ''}
              onClick={() => {
                setImporting(!importing);
                setCreating(false);
                stage(null);
              }}
            >
              <FileUp />
              Import
            </button>
          </div>
        </header>
        {busy && <p role="status">Working…</p>}
        {message && <p role="status">{message}</p>}
        {error && <p role="alert">{error}</p>}
        {history && (
          <section className="ds-panel ds-history">
            <h2>Saved versions</h2>
            <p>
              Identical content shares one copy. Image versions keep paths only. Opening a version replaces
              the current draft.
            </p>
            {!versions.length && <p>No versions saved in this project.</p>}
            {versions.map((v) => (
              <div className="ds-row" key={v.hash}>
                <div>
                  <strong>{v.name}</strong>
                  <p>
                    {TASKS[v.task]} · {v.count.toLocaleString()} rows · {(v.bytes / 1024).toFixed(1)} KB ·{' '}
                    {new Date(v.saved).toLocaleString()} · {v.hash.slice(0, 10)}
                  </p>
                </div>
                {pending?.hash === v.hash ? (
                  <>
                    <button
                      disabled={disabled}
                      className="ds-end"
                      onClick={() =>
                        void run(async () => {
                          await removeVersion(v);
                          setVersions((all) => all.filter((item) => item.hash !== v.hash));
                          setPending(undefined);
                          if (data && draft.saved === v.hash) update(data);
                        })
                      }
                    >
                      Delete version
                    </button>
                    <button onClick={() => setPending(undefined)}>Keep</button>
                  </>
                ) : (
                  <>
                    <button
                      disabled={disabled}
                      className="ds-end"
                      onClick={() => void run(async () => replace(await readVersion(v), v.hash))}
                    >
                      Open version
                    </button>
                    <button
                      disabled={disabled}
                      aria-label={'Remove ' + v.name + ' ' + v.hash.slice(0, 10)}
                      onClick={() => setPending(v)}
                    >
                      <Trash2 />
                    </button>
                  </>
                )}
              </div>
            ))}
          </section>
        )}
        {importing && (
          <ImportPanel
            current={data}
            source={source}
            stage={stage}
            close={() => {
              setImporting(false);
              stage(null);
            }}
            commit={(next, append) => {
              if (busy) throw Error('Wait for the active save before importing.');
              if (editing) throw Error('Apply or cancel your row edit first.');
              if (append && data) next = { ...data, rows: [...data.rows, ...next.rows] };
              if (next.rows.length > MAX_ROWS) throw Error('Maximum 10,000 rows.');
              replace(next);
            }}
          />
        )}
        {creating && data && (
          <p>Starting a new dataset replaces this draft. Save a version first to keep it.</p>
        )}
        {(!data || creating) && !importing && (
          <div className="ds-start">
            <section className="ds-panel">
              <h2>
                <Database />
                Support requests
              </h2>
              <p>
                Try classifying customer messages by topic. Edit the examples and see how the split changes.
              </p>
              <div className="ds-sample">
                {sample.rows
                  .filter((_, i) => i % 10 === 0)
                  .map((r) => (
                    <div className="ds-row" key={r.target}>
                      {r.input}
                      <span className="ds-label ds-end">{r.target}</span>
                    </div>
                  ))}
              </div>
              <button disabled={disabled} onClick={() => replace(sample)}>
                Open 30 sample rows
                <ArrowRight />
              </button>
            </section>
            <section className="ds-panel">
              <h2>
                <Plus />
                Start from scratch
              </h2>
              <p>Add your own examples in a table. Save a version to keep it after closing the app.</p>
              <label>
                Task
                <select value={startTask} onChange={(e) => setStartTask(e.target.value as Task)}>
                  {Object.entries(TASKS).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v}
                    </option>
                  ))}
                </select>
              </label>
              <button
                disabled={disabled}
                onClick={() => replace({ name: 'Untitled dataset', task: startTask, rows: [] })}
              >
                Create dataset
                <ArrowRight />
              </button>
            </section>
          </div>
        )}
        {data && stats && (
          <>
            <section className="ds-panel">
              <div className="ds-row">
                <input
                  className="ds-name"
                  aria-label="Dataset name"
                  disabled={disabled}
                  maxLength={120}
                  value={data.name}
                  onChange={(e) => update({ ...data, name: e.target.value })}
                />
                <span>{TASKS[data.task]}</span>
                <button
                  className="ds-end"
                  disabled={disabled || !data.rows.length}
                  onClick={() =>
                    void run(() =>
                      exportText(
                        (data.name.replace(/[^a-z0-9_-]+/gi, '-').slice(0, 80) || 'dataset') + '.jsonl',
                        serialize(data.task, data.rows),
                      ),
                    )
                  }
                >
                  <Download />
                  JSONL
                </button>
                <button
                  disabled={disabled || !data.rows.length || !data.name.trim() || !!draft.saved}
                  onClick={save}
                >
                  <Save />
                  {draft.saved ? 'Saved' : 'Save version'}
                </button>
              </div>
              <div className="ds-row">
                <p>
                  {draft.saved
                    ? 'Version ' + draft.saved.slice(0, 10)
                    : 'Draft · Save a version before closing.'}{' '}
                  {editing && 'Apply the row to include it.'}
                </p>
                <div className="ds-row ds-end">
                  {data.task !== 'image-classification' &&
                    data.rows.length >= 3 &&
                    data.rows.length <= 256 && (
                      <button
                        disabled={disabled || data.rows.some((r) => !r.input.trim())}
                        onClick={() => handoff('explore')}
                      >
                        <ScatterChart />
                        Explore
                      </button>
                    )}
                  <button
                    disabled={disabled || !data.rows.length || !!arenaIssue}
                    onClick={() => setSend('arena')}
                  >
                    <GitCompare />
                    Arena
                  </button>
                  <button
                    className="ds-primary"
                    disabled={disabled || !!stats.problems.length}
                    onClick={() => setSend('lab')}
                  >
                    <FlaskConical />
                    Open in Lab
                  </button>
                </div>
              </div>
              {arenaIssue && <p>{arenaIssue}</p>}
              {send && (
                <div className="ds-row ds-notice">
                  <p>
                    {send === 'arena'
                      ? 'Arena receives every row, including any test examples. Use a separate exploration dataset.'
                      : 'This replaces the Lab draft for this task. Lab checks the data before training.'}
                  </p>
                  <button disabled={disabled} onClick={() => handoff(send)}>
                    Send {data.rows.length} rows
                    <ArrowRight />
                  </button>
                  <button onClick={() => setSend(undefined)}>Cancel</button>
                </div>
              )}
            </section>
            <div className="ds-grid">
              <ExamplesTable
                key={table}
                data={data}
                stats={stats}
                disabled={busy}
                onEditing={setEditing}
                update={(rows) => update({ ...data, rows })}
              />
              <Overview stats={stats} task={data.task} total={data.rows.length} />
            </div>
          </>
        )}
      </div>
    </div>
  );
}
