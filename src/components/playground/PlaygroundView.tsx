import {Figure} from '../projects/Figures';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { open } from '@tauri-apps/plugin-dialog';
import {
  ArrowRight,

  Database,
  Download,
  ImagePlus,
  MessagesSquare,
  Send,
  Square,

} from 'lucide-react';
import { openStudio, takeHandoff, useStudio } from '../../stores/studio';
import { releaseArena, runArena } from '../../services/arena';
import { exportText } from '../../services/exportFile';
import { editSession, generate, getPlayground, updateWorkspace, usePlaygrounds } from './jobs';
import { candidateKey, fromHandoff, initial, teacherRows, type Session } from './session';
import ModelControls from './ModelControls';
import SessionBar, { hasContent } from './SessionBar';
import Transcript from './Transcript';
import './playground.css';

const starters = [
  ['Explain', 'Explain gradient descent with a simple numerical example.'],
  ['Extract', 'Extract the city and month as JSON from “Meet me in Paris in July”.'],
  ['Write', 'Write the opening paragraph of a mystery set in a lunar observatory.'],
];
const sample = [
  'precision',
  'recall',
  'accuracy',
  'F1 score',
  'overfitting',
  'regularisation',
  'validation loss',
  'class imbalance',
  'fine-tuning',
  'tokenisation',
  'embeddings',
  'distillation',
]
  .map((term) => 'Explain ' + term + ' in one sentence.')
  .join('\n');

export default function PlaygroundView() {
  const id = useStudio((s) => s.projectId);
  const incoming = useStudio((s) => s.incoming.playground);
  const workspace = usePlaygrounds((s) => s[id]);
  const session = workspace?.session || initial;
  const { job, error, note } = workspace || {};
  const busy = !!job;
  const [pending, setPending] = useState<{ id: string; value: Session }>();
  const [draftFocus, setDraftFocus] = useState(false);
  const composer = useRef<HTMLTextAreaElement>(null);
  const edit = useCallback((patch: Partial<Session>) => editSession(id, patch), [id]);
  const fail = useCallback(
    (e: unknown) => updateWorkspace(id, { error: String(e), note: undefined }),
    [id],
  );
  const { task, mode, prompt, batch, turns, generated, models, settings } = session;
  const { contextual } = session;
  const choices = useMemo(
    () => ({ task, mode, models, settings, contextual, turns, generated }),
    [task, mode, models, settings, contextual, turns, generated],
  );
  const bulk = mode === 'batch';
  const chat = task === 'text-generation';
  // This switch is local to the visible model. Saved sessions and exported
  // recipes must never turn residency on implicitly.
  const [keepWarm, setKeepWarm] = useState(false);
  const warmTarget = chat && !bulk && models.length === 1 ? candidateKey(models[0]) : '';
  useEffect(() => {
    setKeepWarm(false);
  }, [id, warmTarget]);
  useEffect(() => {
    if (!keepWarm) return;
    return () => {
      void releaseArena().catch(fail);
    };
  }, [keepWarm, fail, warmTarget]);
  const images = task === 'image-classification';
  const text = bulk ? batch : prompt;
  const rows = useMemo(() => teacherRows(generated, task), [generated, task]);
  const outputs = bulk ? generated : turns;
  const count = useMemo(
    () => (bulk ? batch.split(/\r?\n/).filter((line) => line.trim()).length : 1),
    [batch, bulk],
  );
  const disabled = busy || !text.trim() || !models.length || count > 500;

  useEffect(() => {
    if (!incoming) return;
    const item = takeHandoff('playground');
    if (!item) return;
    const prev = getPlayground(id).session;
    try {
      const value = fromHandoff(item, prev);
      if (value === prev) return;
      if (busy || hasContent(prev)) setPending({ id, value });
      else {
        setPending(undefined);
        editSession(id, value);
      }
    } catch (e) {
      updateWorkspace(id, { error: String(e) });
    }
  }, [incoming, id, busy]);
  useEffect(() => {
    if (draftFocus) {
      composer.current?.focus();
      setDraftFocus(false);
    }
  }, [draftFocus]);

  const setText = useCallback(
    (value: string) => {
      edit(bulk ? { batch: value } : { prompt: value });
    },
    [bulk, edit],
  );
  const reuse = useCallback(
    (value: string) => {
      setText(value);
      setDraftFocus(true);
    },
    [setText],
  );
  async function pickImages() {
    try {
      const chosen = await open({
        multiple: bulk,
        filters: [{ name: 'Images', extensions: ['jpg', 'png', 'webp', 'jpeg', 'bmp'] }],
      });
      if (chosen) setText(Array.isArray(chosen) ? chosen.join('\n') : chosen);
    } catch (e) {
      fail(e);
    }
  }
  function handoff() {
    const model = models[0];
    return {
      model: model?.modelPath,
      modelId: model?.modelId,
      runId: model?.runId,
      backend: model?.backend,
      task,
      config: { ...settings },
    };
  }
  const jsonl = () => rows.map((row) => JSON.stringify(row)).join('\n');

  return (
    <section className="pg-view" aria-label="Playground">
      <header className="pg-line pg-header">
        <h1>Playground</h1>
        <div className="pg-tabs" role="group" aria-label="Playground mode">
          <button
            type="button"
            aria-pressed={!bulk}
            onClick={() => edit({ mode: 'chat' })}
            disabled={busy}
          >
            <MessagesSquare />
            {chat ? 'Chat' : 'Single input'}
          </button>
          <button
            type="button"
            aria-pressed={bulk}
            onClick={() => edit({ mode: 'batch' })}
            disabled={busy}
          >
            <Database />
            Generate dataset
          </button>
        </div>
        <SessionBar key={id} id={id} busy={busy} />
      </header>
      {pending?.id === id && (
        <div className="pg-notice pg-line">
          <span>Open the incoming experiment? Save this session first to keep it.</span>
          <div className="pg-line">
            <button type="button" onClick={() => setPending(undefined)}>
              Keep current
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => {
                edit(pending.value);
                setPending(undefined);
              }}
            >
              Open incoming
            </button>
          </div>
        </div>
      )}
      {error && (
        <div role="alert" className="pg-notice pg-error pg-line">
          {error}
          <button type="button" onClick={() => updateWorkspace(id, { error: undefined })}>
            Dismiss
          </button>
        </div>
      )}
      {note && (
        <div role="status" className="pg-notice">
          {note}
        </div>
      )}
      <form
        className="pg-layout"
        onSubmit={(e) => {
          e.preventDefault();
          if (!disabled) void generate(id, runArena, keepWarm);
        }}
      >
        <div className="pg-center">
          <div className="pg-line pg-bar">
            <h2>
              {bulk
                ? 'Teacher outputs'
                : models.length > 1
                  ? 'Side by side'
                  : chat
                    ? 'Conversation'
                    : 'Predictions'}
            </h2>
            {!bulk && (
              <button
                type="button"
                disabled={busy}
                onClick={() =>
                  openStudio('arena', {
                    ...handoff(),
                    prompt: prompt || turns[turns.length - 1]?.prompt,
                    comparison: models[1] && {
                      model: models[1].modelPath,
                      modelId: models[1].modelId,
                      backend: models[1].backend,
                      runId: models[1].runId,
                    },
                  })
                }
              >
                Open in Arena <ArrowRight />
              </button>
            )}
            {bulk && (
              <span>
                {rows.length} usable / {generated.length} returned
              </span>
            )}
          </div>
          {outputs.length ? (
            <Transcript key={id + mode} turns={outputs} rerun={bulk ? undefined : reuse} fail={fail} />
          ) : (
            <div className="pg-empty">
              <Figure index={bulk?3:2}/>
              <h2>{bulk ? 'Create training examples' : chat ? 'Try a prompt' : 'Classify a sample'}</h2>
              <p>
                {bulk
                  ? 'Run independent inputs through a teacher model. Review the answers in Dataset Studio before training a smaller model in Lab.'
                  : 'Choose a local model or trained run. Add a second model to compare answers to the same input.'}
              </p>
              {chat && !busy && !text && (
                <div className="pg-examples">
                  {bulk ? (
                    <button type="button" onClick={() => reuse(sample)}>
                      Load 12 example prompts
                    </button>
                  ) : (
                    starters.map(([label, value]) => (
                      <button key={label} type="button" onClick={() => reuse(value)} title={value}>
                        {label}
                        <ArrowRight />
                      </button>
                    ))
                  )}
                </div>
              )}
            </div>
          )}
          {bulk && !!generated.length && (
            <div className="pg-line pg-bar pg-batch">
              <span>Last batch · {generated[0].answers[0].model.label}</span>
              <button
                type="button"
                disabled={!rows.length || busy}
                onClick={() => void exportText('teacher-examples.jsonl', jsonl()).catch(fail)}
              >
                <Download />
                JSONL
              </button>
              <button
                type="button"
                disabled={!rows.length || busy}
                onClick={() => openStudio('datasets', { dataset: jsonl(), task })}
              >
                Review in Dataset Studio
                <ArrowRight />
              </button>
            </div>
          )}
          {job && (
            <div role="status" className="pg-progress">
              <div className="pg-line">
                <span>Running {job.model}</span>
                <span>
                  {job.done} / {job.total}
                </span>
              </div>
              <progress value={job.done || undefined} max={job.total} aria-label="Inputs processed" />
            </div>
          )}
          <div className="pg-composer">
            <textarea
              rows={bulk ? 5 : 3}
              ref={composer}
              value={text}
              aria-label={bulk ? 'Teacher inputs' : images ? 'Image path' : 'Prompt'}
              placeholder={
                bulk
                  ? 'One ' +
                    (images ? 'absolute image path' : chat ? 'prompt' : 'text sample') +
                    ' per line or JSONL, up to 500…'
                  : images
                    ? 'Choose an image or paste an absolute path…'
                    : chat
                      ? 'Write a message…'
                      : 'Enter the text to classify…'
              }
              disabled={busy}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.nativeEvent.isComposing && (e.metaKey || e.ctrlKey)) {
                  e.preventDefault();
                  e.currentTarget.form?.requestSubmit();
                }
              }}
            />
            <div className="pg-line">
              {images && (
                <button type="button" disabled={busy} onClick={() => void pickImages()}>
                  <ImagePlus />
                  Choose {bulk ? 'images' : 'image'}
                </button>
              )}
              <span className={count > 500 ? 'pg-error' : ''}>
                {bulk ? count + ' / 500 inputs' : 'Ctrl / ⌘ + Enter'}
              </span>
              {job ? (
                <button type="button" className="pg-stop" onClick={() => job.controller.abort()}>
                  <Square />
                  Stop
                </button>
              ) : (
                <button type="submit" className="pg-primary" disabled={disabled}>
                  <Send />
                  {bulk ? 'Generate' : models.length > 1 ? 'Compare' : chat ? 'Send' : 'Classify'}
                </button>
              )}
            </div>
          </div>
        </div>
        <ModelControls
          key={id}
          session={choices}
          edit={edit}
          fail={fail}
          busy={busy}
          keepWarm={keepWarm}
          onKeepWarm={setKeepWarm}
        />
      </form>
    </section>
  );
}
