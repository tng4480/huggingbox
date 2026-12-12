import { open } from '@tauri-apps/plugin-dialog';
import { FolderOpen, Copy } from 'lucide-react';
import type { DownloadedModel } from '../../stores/appStore';
import type { StudioTask } from '../../stores/studio';
import { type Candidate, empty } from './session';
import type { Side } from './scoring';
export type LabRun = {
  id: string;
  status: string;
  action: string;
  task?: string;
  backend: Candidate['backend'];
  name?: string;
};
interface Props {
  side: Side;
  task: StudioTask;
  models: DownloadedModel[];
  runs: LabRun[];
  candidate: Candidate;
  change: (patch: Candidate) => void;
  copy?: () => void;
  error: (msg: string) => void;
}
export default function CandidateCard({
  side,
  task,
  models,
  runs,
  candidate: c,
  change,
  copy,
  error,
}: Props) {
  const tag = side.toUpperCase();
  const downloaded = models.filter(
    (m) =>
      !m.pipeline_tag ||
      m.pipeline_tag === task ||
      (task === 'text-generation' && m.id.toLowerCase().includes('gguf')),
  );
  function modelForFile(path: string) {
    const normalized = path.replace(/\\/g, '/');
    return models.find((m) =>
      normalized.startsWith(
        m.storagePath.replace(/\\/g, '/').replace(/\/$/, '') + '/',
      ),
    )?.id;
  }
  const selectValue = c.runId
    ? 'run:' + c.runId
    : c.modelId
      ? 'model:' + c.modelId
      : '';
  const available = runs.filter(
    (r) =>
      ['train', 'preferences'].includes(r.action) &&
      r.status === 'completed' &&
      (r.task ?? 'text-generation') === task,
  );
  function select(value: string) {
    const model = models.find((m) => 'model:' + m.id === value);
    const run = available.find((r) => 'run:' + r.id === value);
    change({
      ...empty,
      system: c.system,
      modelPath: model?.storagePath ?? '',
      modelId: model?.id,
      runId: run?.id,
      backend: run?.backend ?? 'auto',
    });
  }
  async function browse(directory: boolean) {
    try {
      const result = await open({
        directory,
        multiple: false,
        filters: directory
          ? undefined
          : [{ name: 'GGUF', extensions: ['gguf'] }],
      });
      if (typeof result === 'string')
        change({
          ...empty,
          modelPath: result,
          modelId: directory ? undefined : modelForFile(result),
          system: c.system,
          backend: directory ? 'auto' : 'gguf',
        });
    } catch (e) {
      error(String(e));
    }
  }
  return (
    <section className={'ar-panel ar-' + side} aria-label={'Candidate ' + tag}>
      <div className="ar-bar">
        <h2>
          <span className="ar-tag">{tag}</span>
          {side === 'a' ? 'Baseline' : 'Challenger'}
        </h2>
        {copy && (
          <button type="button" className="ar-link" onClick={copy}>
            <Copy />
            Copy A model
          </button>
        )}
      </div>
      <label>
        Model or trained run
        <select value={selectValue} onChange={(e) => select(e.target.value)}>
          <option value="">Local folder or file</option>
          {c.runId && !available.some((r) => r.id === c.runId) && (
            <option value={selectValue}>Lab · {c.runId}</option>
          )}
          {c.modelId &&
            !c.runId &&
            !downloaded.some((m) => m.id === c.modelId) && (
              <option value={selectValue}>{c.modelId}</option>
            )}
          {!!downloaded.length && (
            <optgroup label="Downloaded">
              {downloaded.map((m) => (
                <option key={m.id} value={'model:' + m.id}>
                  {m.id}
                </option>
              ))}
            </optgroup>
          )}
          {!!available.length && (
            <optgroup label="Lab runs">
              {available.map((r) => (
                <option key={r.id} value={'run:' + r.id}>
                  {r.name || r.id} · {r.backend}
                </option>
              ))}
            </optgroup>
          )}
        </select>
      </label>
      {c.modelId && c.backend === 'gguf' && <p>{c.modelPath}</p>}
      {!c.modelId && !c.runId && (
        <div className="ar-line">
          <input
            aria-label={tag + ' local model path'}
            value={c.modelPath}
            onChange={(e) =>
              change({ ...c, modelPath: e.target.value, backend: 'auto' })
            }
            placeholder="Local checkpoint path"
          />
          <button
            type="button"
            onClick={() => void browse(true)}
            aria-label={'Browse ' + tag + ' folder'}
          >
            <FolderOpen />
            Folder
          </button>
          {task === 'text-generation' && (
            <button type="button" onClick={() => void browse(false)}>
              GGUF
            </button>
          )}
        </div>
      )}
      {task === 'text-generation' && (
        <label>
          System instructions
          <textarea
            rows={2}
            placeholder={
              side === 'a'
                ? 'Optional instructions'
                : 'Try a different instruction here'
            }
            value={c.system ?? ''}
            onChange={(e) => change({ ...c, system: e.target.value })}
          />
        </label>
      )}
    </section>
  );
}
