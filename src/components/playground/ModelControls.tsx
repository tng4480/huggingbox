import { memo, useEffect, useState } from 'react';
import { invoke, isTauri } from '@tauri-apps/api/core';
import { open } from '@tauri-apps/plugin-dialog';
import { FileBox, FolderOpen, GitCompare, SlidersHorizontal } from 'lucide-react';
import { useAppStore } from '../../stores/appStore';
import { openStudio, useStudio, type StudioTask } from '../../stores/studio';
import { listDownloadedModels } from '../../services/modelStorage';
import { candidateKey, presets, type Candidate, type Session } from './session';

interface Run {
  id: string;
  name?: string;
  model?: string;
  status: string;
  action: string;
  task?: string;
  backend: string;
}
interface Props {
  session: Omit<Session, 'prompt' | 'batch'>;
  edit: (patch: Partial<Session>) => void;
  fail: (e: unknown) => void;
  busy: boolean;
  keepWarm: boolean;
  onKeepWarm: (enabled: boolean) => void;
}

function ModelControls({ session, edit, fail, busy, keepWarm, onKeepWarm }: Props) {
  const { models, task, settings, mode } = session;
  const batch = mode === 'batch';
  const [prepared, setPrepared] = useState<Candidate[]>([]);
  const [trained, setTrained] = useState<Candidate[]>([]);
  const [loading, setLoading] = useState(false);
  const [problem, setProblem] = useState('');
  const [revision, refresh] = useState(0);
  const projectId = useStudio((s) => s.projectId);
  const path = useAppStore((s) => s.settings.modelStoragePath);
  useEffect(() => {
    if (!isTauri()) return;
    let live = true;
    setLoading(true);
    setTrained([]);
    setPrepared([]);
    setProblem('');
    void Promise.allSettled([
      listDownloadedModels(path),
      invoke<Run[]>('lab_runs', { limit: 500, offset: 0, projectId }),
    ]).then(([downloads, runs]) => {
      if (!live) return;
      setPrepared(
        downloads.status === 'fulfilled'
          ? downloads.value
              .filter(
                (m) =>
                  !m.pipeline_tag ||
                  m.pipeline_tag === task ||
                  (task === 'text-generation' && m.id.toLowerCase().includes('gguf')),
              )
              .map((m) => ({ modelPath: m.storagePath, modelId: m.id, label: m.id }))
          : [],
      );
      setTrained(
        runs.status === 'fulfilled'
          ? runs.value
              .filter(
                (r) =>
                  ['train', 'preferences'].includes(r.action) &&
                  r.status === 'completed' &&
                  (r.task || 'text-generation') === task,
              )
              .map((r) => ({
                modelPath: '',
                runId: r.id,
                label: [
                  r.name || r.model || r.action,
                  r.backend,
                  new Date(Number(r.id.split('-')[0])).toLocaleString(),
                ].join(' · '),
              }))
          : [],
      );
      if (runs.status === 'rejected' || downloads.status === 'rejected')
        setProblem('Some local models could not be listed.');
      setLoading(false);
    });
    return () => {
      live = false;
    };
  }, [path, task, revision, projectId]);

  const options = [...trained, ...prepared];
  const local = models.filter((m) => !options.some((o) => candidateKey(m) === candidateKey(o)));
  const choose = (index: number, next?: Candidate) => {
    if (!next) {
      edit({ models: models.slice(0, index) });
      return;
    }
    if (candidateKey(models[1 - index]) === candidateKey(next)) {
      fail('Choose a different model to compare.');
      return;
    }
    const copy = [...models];
    copy[index] = next;
    edit({ models: copy });
  };
  async function pick(index: number, directory: boolean) {
    try {
      const selected = await open({
        directory,
        multiple: false,
        ...(directory ? {} : { filters: [{ name: 'GGUF', extensions: ['gguf'] }] }),
      });
      if (typeof selected === 'string') {
        const modelId = prepared.find(
          (m) =>
            selected === m.modelPath ||
            selected.startsWith(m.modelPath + '/') ||
            selected.startsWith(m.modelPath + '\\'),
        )?.modelId;
        choose(index, { modelPath: selected, modelId, label: selected.split(/[\\/]/).pop() || selected });
      }
    } catch (e) {
      fail(e);
    }
  }
  const activePreset =
    Object.entries(presets).find(
      ([, v]) => v.temperature === settings.temperature && v.topP === settings.topP,
    )?.[0] || 'Custom';
  return (
    <fieldset disabled={busy} className="pg-controls">
      <div className="pg-line">
        <h2>
          <SlidersHorizontal /> Configuration
        </h2>
        <button type="button" disabled={loading} onClick={() => refresh(revision + 1)}>
          Refresh
        </button>
      </div>
      <label>
        Task
        <select
          value={task}
          onChange={(e) =>
            edit({
              task: e.target.value as StudioTask,
              models: [],
              turns: [],
              generated: [],
              batch: '',
              prompt: '',
            })
          }
          disabled={!!session.generated.length || !!session.turns.length}
        >
          <option value="text-generation">Text generation</option>
          <option value="text-classification">Text classification</option>
          <option value="image-classification">Image classification</option>
        </select>
      </label>
      {(session.turns.length > 0 || session.generated.length > 0) && (
        <p>Start a new session to switch tasks.</p>
      )}
      {problem && <p role="alert">{problem}</p>}
      {(batch || !models[0] ? [0] : [0, 1]).map((index) => {
        const label = index ? 'Compare with' : batch ? 'Teacher model' : 'Model';
        return (
          <div key={index} className="pg-source">
            <label>
              {label}
              <select
                title={models[index]?.modelPath || models[index]?.label}
                value={candidateKey(models[index])}
                onChange={(e) =>
                  choose(
                    index,
                    [...options, ...local].find((m) => candidateKey(m) === e.target.value),
                  )
                }
              >
                <option value="">
                  {loading ? 'Reading library…' : index ? 'None' : 'Select a local model'}
                </option>
                {(
                  [
                    ['Trained in Lab', trained],
                    ['Library', prepared],
                    ['Selected', local],
                  ] as const
                ).map(
                  ([name, items]) =>
                    items.length > 0 && (
                      <optgroup key={name} label={name}>
                        {items.map((item) => (
                          <option
                            key={candidateKey(item)}
                            value={candidateKey(item)}
                            disabled={candidateKey(models[1 - index]) === candidateKey(item)}
                          >
                            {item.label}
                          </option>
                        ))}
                      </optgroup>
                    ),
                )}
              </select>
            </label>
            <div className="pg-line pg-tight">
              <button
                type="button"
                aria-label={label + ' from folder'}
                onClick={() => void pick(index, true)}
              >
                <FolderOpen />
                Folder
              </button>
              {task === 'text-generation' && (
                <button
                  type="button"
                  aria-label={label + ' from GGUF file'}
                  onClick={() => void pick(index, false)}
                >
                  <FileBox />
                  GGUF
                </button>
              )}
              {!index && (
                <button type="button" onClick={() => openStudio('browse')}>
                  Browse
                </button>
              )}
            </div>
          </div>
        );
      })}
      {models[1] && !batch && (
        <p>
          <GitCompare />
          Models run sequentially to conserve memory.
        </p>
      )}
      {!models.length && (
        <p>
          Use a prepared local model or a completed Lab run. For a new runtime,{' '}
          <button type="button" className="pg-link" onClick={() => openStudio('lab', { task })}>
            open Lab
          </button>
          .
        </p>
      )}
      {task === 'text-generation' && (
        <>
          <div className="pg-rule" />
          <label>
            Decoding preset
            <select
              value={activePreset}
              onChange={(e) =>
                edit({ settings: { ...settings, ...presets[e.target.value as keyof typeof presets] } })
              }
            >
              {Object.keys(presets).map((key) => (
                <option key={key}>{key}</option>
              ))}
              <option disabled>Custom</option>
            </select>
          </label>
          {(['temperature', 'topP'] as const).map((key) => (
            <label key={key}>
              <span className="pg-line">
                {key === 'temperature' ? 'Temperature' : 'Top P'} <output>{settings[key].toFixed(2)}</output>
              </span>
              <input
                type="range"
                aria-label={key === 'temperature' ? 'Temperature' : 'Top P'}
                min={key === 'temperature' ? 0 : 0.01}
                max={key === 'temperature' ? 2 : 1}
                step={0.01}
                value={settings[key]}
                disabled={key === 'topP' && settings.temperature === 0}
                onChange={(e) => edit({ settings: { ...settings, [key]: Number(e.target.value) } })}
              />
            </label>
          ))}
          <div className="pg-pair">
            {(['maxTokens', 'seed'] as const).map((key) => (
              <label key={key}>
                {key === 'seed' ? 'Seed' : 'Max tokens'}
                <input
                  type="number"
                  required
                  min={key === 'seed' ? 0 : 1}
                  max={key === 'seed' ? 2147483647 : 4096}
                  value={Number.isFinite(settings[key]) ? settings[key] : ''}
                  onChange={(e) => edit({ settings: { ...settings, [key]: e.target.valueAsNumber } })}
                />
              </label>
            ))}
          </div>
          <label>
            System prompt
            <textarea
              rows={3}
              value={settings.system}
              placeholder="Optional instructions"
              onChange={(e) => edit({ settings: { ...settings, system: e.target.value } })}
            />
          </label>
          {!batch && (
            <label className="pg-check">
              <input
                type="checkbox"
                checked={session.contextual}
                onChange={(e) => edit({ contextual: e.target.checked })}
              />
              Use up to 12 previous turns per model
            </label>
          )}
          {!batch && models.length === 1 && (
            <label className="pg-check">
              <input
                type="checkbox"
                checked={keepWarm}
                onChange={(e) => onKeepWarm(e.target.checked)}
              />
              Keep model in memory for 60 seconds after each reply
            </label>
          )}
        </>
      )}
    </fieldset>
  );
}

export default memo(ModelControls);
