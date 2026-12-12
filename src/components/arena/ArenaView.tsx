import { useEffect, useMemo, useState } from 'react';
import { invoke, isTauri } from '@tauri-apps/api/core';
import { Play, Square, Database, EyeOff, ArrowRight, ArrowLeft, FlaskConical } from 'lucide-react';
import { useAppStore, type DownloadedModel } from '../../stores/appStore';
import { listDownloadedModels } from '../../services/modelStorage';
import { openStudio, takeHandoff, useStudio, type StudioTask } from '../../stores/studio';
import { metrics, readExamples, type Metric } from './scoring';
import {
  useArena,
  update,
  initial,
  compare,
  sample,
  receive,
  problem,
  sides,
  type Setup,
} from './session';
import CandidateCard, { type LabRun } from './CandidateCard';
import Review from './Review';
import History from './History';
import './arena.css';

export default function ArenaView() {
  const project = useStudio((s) => s.projectId);
  const { draft, progress, result, active, review, error } = useArena((s) => s[project] ?? initial);
  const storagePath = useAppStore((s) => s.settings.modelStoragePath);
  const [models, setModels] = useState<DownloadedModel[]>([]);
  const [runs, setRuns] = useState<LabRun[]>([]);
  const patch = (changes: Partial<Setup>) =>
    update(project, { draft: { ...draft, ...changes }, error: '' });
  const incoming = useStudio((s) => s.incoming.arena);
  useEffect(() => {
    const msg = takeHandoff('arena');
    if (msg) {
      const state = useArena.getState()[project] ?? initial;
      if (Object.keys(msg).length)
        update(project, {
          draft: receive(state.draft, msg),
          review: false,
          error: '',
        });
    }
  }, [project, incoming]);
  useEffect(() => {
    if (!isTauri()) return;
    let live = true;
    setRuns([]);
    const show = (e: unknown) => {
      if (live)
        update(project, {
          error: 'Could not load local choices. ' + String(e),
        });
    };
    void listDownloadedModels(storagePath)
      .then((m) => {
        if (live) setModels(m);
      })
      .catch(show);
    void invoke<LabRun[]>('lab_runs', {
      limit: 500,
      offset: 0,
      projectId: project,
    })
      .then((r) => {
        if (live) setRuns(r);
      })
      .catch(show);
    return () => {
      live = false;
    };
  }, [storagePath, project]);
  const issue = useMemo(() => problem(draft), [draft]);
  const count = useMemo(() => {
    try {
      return readExamples(draft.text).length;
    } catch {
      return 0;
    }
  }, [draft.text]);
  const generation = draft.task === 'text-generation';
  return (
    <div className="ar-view">
      <div className="ar-shell">
        <header className="ar-bar">
          <div>
            <h1>Model Arena</h1>
            <p>
              {review
                ? 'Compare responses on the same inputs.'
                : 'Compare local models, trained variants or two sets of instructions.'}
            </p>
          </div>
          {result && !active && (
            <button onClick={() => update(project, { review: !review, error: '' })}>
              {review ? (
                <>
                  <ArrowLeft />
                  Edit setup
                </>
              ) : (
                <>
                  Last results
                  <ArrowRight />
                </>
              )}
            </button>
          )}
        </header>
        {!active && <History key={project + (result?.date ?? '')} project={project} result={result} />}
        {error && (
          <p role="alert" className="ar-alert">
            {error}
          </p>
        )}
        {review && result ? (
          <Review key={project + result.date} project={project} result={result} />
        ) : (
          <>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (!active) void compare(project, draft);
              }}
            >
              <fieldset disabled={!!active}>
                <div className="ar-bar ar-tools">
                  <select
                    aria-label="Task"
                    value={draft.task}
                    onChange={(e) => patch(receive(draft, { task: e.target.value as StudioTask }))}
                  >
                    <option value="text-generation">Text generation</option>
                    <option value="text-classification">Text classification</option>
                    <option value="image-classification">Image classification</option>
                  </select>
                  <button type="button" className="ar-link" onClick={() => openStudio('browse')}>
                    Find models
                    <ArrowRight />
                  </button>
                </div>
                <div className="ar-pair">
                  {sides.map((side) => (
                    <CandidateCard
                      key={side}
                      side={side}
                      candidate={draft[side]}
                      task={draft.task}
                      models={models}
                      runs={runs}
                      change={(candidate) => patch({ [side]: candidate })}
                      error={(error) => update(project, { error })}
                      copy={
                        side === 'b'
                          ? () =>
                              patch({
                                b: { ...draft.a, system: draft.b.system },
                              })
                          : undefined
                      }
                    />
                  ))}
                </div>
                <div className="ar-inputs">
                  <section className="ar-panel">
                    <div className="ar-bar">
                      <h2>
                        Inputs <small>{count} / 500</small>
                      </h2>
                      <div className="ar-line">
                        {generation && !draft.text && (
                          <button
                            type="button"
                            className="ar-link"
                            onClick={() =>
                              patch({
                                text: sample,
                                metric: 'exact',
                                blind: false,
                                a: {
                                  ...draft.a,
                                  system: draft.a.system || 'Answer with the shortest possible answer.',
                                },
                                b: {
                                  ...draft.b,
                                  system: draft.b.system || 'Return just the name or number.',
                                },
                              })
                            }
                          >
                            <FlaskConical />
                            Try sample
                          </button>
                        )}
                        <button type="button" className="ar-link" onClick={() => openStudio('datasets')}>
                          <Database />
                          Datasets
                        </button>
                      </div>
                    </div>
                    <textarea
                      aria-label="Comparison inputs"
                      rows={5}
                      spellCheck={false}
                      value={draft.text}
                      placeholder={
                        draft.task === 'image-classification'
                          ? 'One absolute image path per line'
                          : 'One input per line or JSONL with prompt and expected answer'
                      }
                      onChange={(e) => patch({ text: e.target.value, datasetId: undefined })}
                    />
                    <p>
                      {draft.datasetId ? 'Dataset ' + draft.datasetId + ' · ' : ''}
                      Add references with a tab after each input or paste JSONL. Use development examples
                      and reserve test data for final evaluation.
                    </p>
                  </section>
                  <section className="ar-panel">
                    <h2>Review settings</h2>
                    <label>
                      Scoring method
                      <select
                        value={draft.metric}
                        onChange={(e) =>
                          patch({
                            metric: e.target.value as Metric,
                            field: '',
                            blind: e.target.value === 'preference' || draft.blind,
                          })
                        }
                      >
                        {Object.entries(metrics).map(([key, text]) => (
                          <option key={key} value={key}>
                            {text}
                          </option>
                        ))}
                      </select>
                    </label>
                    {draft.metric === 'rules' && (
                      <label>
                        Required fields · one path and type per line
                        <textarea
                          rows={3}
                          maxLength={2000}
                          placeholder={'city: string\nmonth: string'}
                          value={draft.field}
                          onChange={(e) => patch({ field: e.target.value })}
                        />
                        <span>
                          Use dots for nested fields. Types include string, number, integer, boolean,
                          array, object and null. Extra fields are allowed.
                        </span>
                      </label>
                    )}
                    {draft.metric === 'contains' && (
                      <label>
                        Required text · case insensitive
                        <input value={draft.field} onChange={(e) => patch({ field: e.target.value })} />
                      </label>
                    )}
                    {draft.metric === 'field' && (
                      <label>
                        Field path
                        <input
                          placeholder="address.city"
                          value={draft.field}
                          onChange={(e) => patch({ field: e.target.value })}
                        />
                      </label>
                    )}
                    <label className="ar-check">
                      <input
                        type="checkbox"
                        checked={draft.blind}
                        onChange={(e) => patch({ blind: e.target.checked })}
                      />
                      <EyeOff />
                      Hide model names and shuffle sides
                    </label>
                    {generation && (
                      <details>
                        <summary>Generation settings</summary>
                        <div className="ar-line">
                          <label>
                            Max tokens
                            <input
                              type="number"
                              required
                              min={1}
                              max={4096}
                              value={draft.maxTokens}
                              onChange={(e) => patch({ maxTokens: Number(e.target.value) })}
                            />
                          </label>
                          <label>
                            Temperature
                            <input
                              type="number"
                              required
                              min={0}
                              max={2}
                              step="any"
                              value={draft.temperature}
                              onChange={(e) => patch({ temperature: Number(e.target.value) })}
                            />
                          </label>
                          <label>
                            Top P
                            <input
                              type="number"
                              required
                              min={0.01}
                              max={1}
                              step="any"
                              value={draft.topP}
                              onChange={(e) => patch({ topP: Number(e.target.value) })}
                            />
                          </label>
                          <label>
                            Seed
                            <input
                              type="number"
                              required
                              min={0}
                              max={2147483647}
                              value={draft.seed}
                              onChange={(e) => patch({ seed: Number(e.target.value) })}
                            />
                          </label>
                        </div>
                      </details>
                    )}
                  </section>
                </div>
              </fieldset>
              <div className="ar-bar ar-footer">
                {active ? (
                  <>
                    <div role="status">
                      Running locally · {progress} of {count * 2} responses
                      <progress max={count * 2} value={progress} />
                    </div>
                    <button type="button" onClick={() => active.abort()}>
                      <Square />
                      Stop
                    </button>
                  </>
                ) : (
                  <>
                    <p>
                      {issue ||
                        'Runs one candidate at a time to limit memory use. ' +
                          (result ? 'Save or export your previous results first.' : '')}
                    </p>
                    <button className="ar-primary" type="submit" disabled={!!issue}>
                      <Play />
                      Run comparison
                    </button>
                  </>
                )}
              </div>
            </form>
          </>
        )}
      </div>
    </div>
  );
}
