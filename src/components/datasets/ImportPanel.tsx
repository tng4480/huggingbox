import { useMemo, useRef, useState, useEffect } from 'react';
import { open } from '@tauri-apps/plugin-dialog';
import { invoke } from '@tauri-apps/api/core';
import { CloudDownload, FileUp, FolderOpen, Upload, X } from 'lucide-react';
import { hubFiles, hubText } from './hub';
import {
  mapSource,
  MAX_BYTES,
  MAX_ROWS,
  parseSource,
  TASKS,
  type Dataset,
  type Source,
  type Task,
} from './dataset';

export type Staged = Source & { name: string };
type Props = {
  source: Staged | null;
  stage: (source: Staged | null) => void;
  commit: (data: Dataset, append?: boolean) => void;
  current?: Dataset;
  close: () => void;
};

export default function ImportPanel({ source, stage, commit, current, close }: Props) {
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [hub, setHub] = useState(false);
  const [id, setId] = useState('');
  const [repo, setRepo] = useState<{ repo: string; files: string[] }>();
  const [file, setFile] = useState('');
  const picker = useRef<HTMLInputElement>(null);
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);
  const preview = useMemo(() => {
    if (!source) return;
    try {
      return { rows: mapSource({ ...source, records: source.records.slice(0, 3) }) };
    } catch (e) {
      return { error: String(e) };
    }
  }, [source]);

  async function run(action: (signal: AbortSignal) => Promise<void>) {
    setBusy(true);
    setError('');
    const request = new AbortController();
    controller.current = request;
    try {
      await action(request.signal);
    } catch (e) {
      if (!request.signal.aborted) setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }
  function load(name: string, text: string, signal: AbortSignal) {
    if (signal.aborted) return;
    stage({ ...parseSource(text, /\.csv$/i.test(name)), name: name.replace(/\.(csv|jsonl)$/i, '') });
  }
  function accept(append = false) {
    if (!source) return;
    try {
      commit({ name: source.name, task: source.task, rows: mapSource(source) }, append);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }
  const chat = source?.input === 'messages' && source.task === 'text-generation';
  return (
    <section className="ds-panel ds-import" aria-label="Import dataset">
      <div className="ds-row">
        <h2>{source ? 'Map columns' : 'Import examples'}</h2>
        <button className="ds-end" onClick={close} aria-label="Close import">
          <X />
        </button>
      </div>
      {!source && (
        <>
          <p>Use a UTF-8 file up to 8 MB and 10,000 rows. CSV files need a header row.</p>
          <input
            hidden
            ref={picker}
            type="file"
            accept=".csv,.jsonl"
            onChange={(e) => {
              const f = e.target.files?.[0];
              e.target.value = '';
              if (f)
                void run(async (signal) => {
                  if (f.size > MAX_BYTES) throw Error('Select a file of 8 MB or less.');
                  load(
                    f.name,
                    new TextDecoder('utf-8', { fatal: true }).decode(await f.arrayBuffer()),
                    signal,
                  );
                });
            }}
          />
          <div className="ds-row">
            <button disabled={busy} onClick={() => picker.current?.click()}>
              <FileUp />
              CSV or JSONL
            </button>
            <button
              disabled={busy}
              onClick={() =>
                void run(async (signal) => {
                  if (!('__TAURI_INTERNALS__' in window))
                    throw Error('Open the desktop app to import local image folders.');
                  const path = await open({
                    directory: true,
                    multiple: false,
                    title: 'Select a folder containing one subfolder per class',
                  });
                  if (typeof path === 'string')
                    load(
                      path.split(/[\\/]/).pop() || 'Images',
                      await invoke<string>('lab_import_image_folder', { path }),
                      signal,
                    );
                })
              }
            >
              <FolderOpen />
              Image folders
            </button>
            <button disabled={busy} aria-expanded={hub} onClick={() => setHub(!hub)}>
              <CloudDownload />
              Hugging Face
            </button>
          </div>
          {hub && (
            <>
              <p>
                Public CSV and JSONL files hosted directly on Hugging Face. Choose training files only. Only
                the dataset ID and selected file are requested.
              </p>
              <form
                className="ds-row"
                onSubmit={(e) => {
                  e.preventDefault();
                  void run(async (signal) => {
                    const result = await hubFiles(id, signal);
                    setRepo(result);
                    setFile(result.files.find((f) => /(^|\/)train[.-]/i.test(f)) ?? result.files[0]);
                  });
                }}
              >
                <input
                  aria-label="Dataset repository ID"
                  value={id}
                  disabled={busy}
                  placeholder="e.g. lhoestq/demo1"
                  onChange={(e) => {
                    setId(e.target.value);
                    setRepo(undefined);
                  }}
                />
                <button type="submit" disabled={busy || !id.trim()}>
                  List files
                </button>
                {repo && (
                  <>
                    <select
                      aria-label="Dataset file"
                      value={file}
                      disabled={busy}
                      onChange={(e) => setFile(e.target.value)}
                    >
                      {repo.files.map((f) => (
                        <option key={f}>{f}</option>
                      ))}
                    </select>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() =>
                        void run(async (signal) =>
                          load(repo.repo + '/' + file, await hubText(repo.repo, file, signal), signal),
                        )
                      }
                    >
                      Preview
                    </button>
                  </>
                )}
              </form>
            </>
          )}
          {busy && <p role="status">Reading source…</p>}
        </>
      )}
      {source && (
        <>
          {/(^|[\/_.-])(test|validation|holdout|eval)([\/_.-]|$)/i.test(source.name) && (
            <p role="alert">This looks like an evaluation file. Keep held-out examples out of training.</p>
          )}
          <p>
            {source.name} · {source.records.length.toLocaleString()} rows. Only mapped fields are imported.
          </p>
          <div className="ds-row">
            <label>
              Task
              <select
                value={source.task}
                onChange={(e) => {
                  stage({ ...source, task: e.target.value as Task });
                  setError('');
                }}
              >
                {Object.entries(TASKS).map(([k, v]) => (
                  <option key={k} value={k}>
                    {v}
                  </option>
                ))}
              </select>
            </label>
            {(['input', 'target'] as const).map((key) =>
              chat && key === 'target' ? null : (
                <label key={key}>
                  {key === 'input' ? 'Input column' : 'Target column'}
                  <select
                    value={source[key]}
                    onChange={(e) => {
                      stage({ ...source, [key]: e.target.value });
                      setError('');
                    }}
                  >
                    {key === 'target' && <option value="">Add labels manually</option>}
                    {source.keys.map((k) => (
                      <option key={k}>{k}</option>
                    ))}
                  </select>
                </label>
              ),
            )}
          </div>
          {preview?.error && <p role="alert">{preview.error}</p>}
          {preview?.rows && (
            <table>
              <thead>
                <tr>
                  <th>Input preview</th>
                  <th>Target</th>
                </tr>
              </thead>
              <tbody>
                {preview.rows.map((row, i) => (
                  <tr key={i}>
                    <td>{row.input.slice(0, 160)}</td>
                    <td>{row.target.slice(0, 80)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          <div className="ds-row">
            <button className="ds-primary" disabled={!preview?.rows} onClick={() => accept()}>
              <Upload />
              {current?.rows.length ? 'Replace current draft' : 'Import rows'}
            </button>
            {current?.task === source.task && !!current.rows.length && (
              <button
                disabled={!preview?.rows || current.rows.length + source.records.length > MAX_ROWS}
                onClick={() => accept(true)}
              >
                Append to draft
              </button>
            )}
            <button
              onClick={() => {
                stage(null);
                setError('');
              }}
            >
              Choose another file
            </button>
          </div>
        </>
      )}
      {error && <p role="alert">{error}</p>}
    </section>
  );
}
