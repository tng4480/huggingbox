import { useMemo, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { ArrowLeft, ArrowRight, Trophy, Eye, Download, ScanSearch, Play } from 'lucide-react';
import { pinWinner } from '../my-models/winners';
import { openStudio } from '../../stores/studio';
import { exportText } from '../../services/exportFile';
import { preferences, metrics, summarize, type Side, type Vote } from './scoring';
import { type Result, label, toHandoff, update, sides } from './session';

export default function Review({ project, result: r }: { project: string; result: Result }) {
  const { setup, rows, outputs, votes, revealed } = r;
  const [at, setAt] = useState(0);
  const [filter, setFilter] = useState('all');
  const [status, setStatus] = useState('');
  const [eligible, setEligible] = useState(false);
  const [raw, setRaw] = useState(false);
  const summary = useMemo(() => summarize(rows, outputs, setup), [rows, outputs, setup]);
  const indices = summary.items
    .filter((row) => {
      if (filter === 'regression') return row.regression;
      if (filter === 'improvement') return row.improvement;
      if (filter === 'errors') return row.error;
      if (filter === 'unrated') return !votes[row.index] && !row.error;
      return true;
    })
    .map((row) => row.index);
  const position = Math.min(at, indices.length - 1);
  const index = indices[position];
  const order: Side[] = !revealed && r.flipped[index] ? ['b', 'a'] : sides;
  const count = (v: Vote) => Object.values(votes).filter((x) => x === v).length;
  const dpo = useMemo(() => (setup.task === 'text-generation' ? preferences(r) : ''), [r, setup.task]);
  function vote(v: Vote) {
    const next = { ...votes };
    if (next[index] === v) delete next[index];
    else next[index] = v;
    update(project, { result: { ...r, votes: next } });
  }
  function pin(side: Side) {
    try {
      pinWinner(toHandoff(setup, side), label(setup[side]) + ' · ' + side.toUpperCase());
      setStatus('Saved ' + side.toUpperCase() + ' in your model library.');
    } catch (e) {
      setStatus(String(e));
    }
  }
  async function inspect(side: Side) {
    try {
      const handoff = toHandoff(setup, side);
      if (handoff.runId) {
        const detail = await invoke<{
          manifest?: { model?: { path: string } };
        }>('lab_run_detail', { id: handoff.runId });
        handoff.model = detail.manifest?.model?.path;
      }
      if (!handoff.model) throw Error('The original checkpoint path is unavailable.');
      openStudio('lab', {
        ...handoff,
        tab: 'inspect',
        prompt: rows[index].prompt,
        backend: 'torch',
      });
    } catch (e) {
      setStatus(String(e));
    }
  }
  async function save(pairs = false) {
    try {
      const { text: _, ...settings } = setup;
      const data = {
        date: r.date,
        settings,
        summary,
        votes,
        examples: raw ? rows : undefined,
        answers: raw ? outputs : undefined,
      };
      await exportText(
        pairs ? 'preferences.jsonl' : 'arena.json',
        pairs ? dpo : JSON.stringify(data, null, 2),
      );
    } catch (e) {
      setStatus(String(e));
    }
  }
  return (
    <>
      <div className="ar-bar">
        <p role="status">
          {Object.keys(votes).length} of {rows.length} rated · {metrics[setup.metric]}{' '}
          {['rules', 'contains', 'field'].includes(setup.metric) && setup.field}
          {revealed && (
            <>
              {' '}
              · {summary.regressions} regressions · {summary.improvements} improvements · {count('tie')}{' '}
              ties
            </>
          )}
        </p>
        {!revealed && (
          <button
            onClick={() => {
              setFilter('all');
              setAt(0);
              update(project, { result: { ...r, revealed: true } });
            }}
          >
            <Eye />
            Reveal models
          </button>
        )}
      </div>
      {revealed ? (
        <div className="ar-pair">
          {sides.map((side) => {
            const stats = summary[side];
            return (
              <section key={side} className={'ar-panel ar-' + side}>
                <h2 title={setup[side].modelPath}>
                  <span className="ar-tag">{side.toUpperCase()}</span>
                  {label(setup[side])}
                </h2>
                <div className="ar-stats">
                  {!!stats.scored && (
                    <div>
                      <strong>
                        {stats.passed} / {stats.scored}
                      </strong>
                      passed
                    </div>
                  )}
                  <div>
                    <strong>{count(side)}</strong>votes
                  </div>
                  <div>
                    <strong>
                      {stats.medianSeconds === null ? '—' : stats.medianSeconds.toFixed(2) + ' s'}
                    </strong>
                    median latency
                  </div>
                  <div>
                    <strong>{stats.errors}</strong>errors
                  </div>
                </div>
                {setup[side].system && (
                  <details>
                    <summary>System instructions</summary>
                    <pre>{setup[side].system}</pre>
                  </details>
                )}
                <button disabled={stats.errors === rows.length} onClick={() => pin(side)}>
                  <Trophy />
                  Pin as winner
                </button>
              </section>
            );
          })}
        </div>
      ) : (
        <p>
          Review blind. Sides are shuffled for each input. Reveal the models to see scores and timing.
        </p>
      )}
      {revealed && (
        <p>
          Errors are excluded from scores and latency.{' '}
          {rows.length < 10 && 'Small sample. Treat this as a quick check.'}
        </p>
      )}
      {status && <p role="status">{status}</p>}
      <section className="ar-panel">
        <div className="ar-bar">
          <div className="ar-line">
            <h2>Input {index !== undefined && index + 1}</h2>
            <select
              aria-label="Review filter"
              value={filter}
              onChange={(e) => {
                setFilter(e.target.value);
                setAt(0);
              }}
            >
              <option value="all">All responses</option>
              <option value="unrated">Unrated pairs</option>
              {revealed && (
                <>
                  <option value="regression">Regressions</option>
                  <option value="improvement">Improvements</option>
                  <option value="errors">Errors</option>
                </>
              )}
            </select>
          </div>
          <div className="ar-line">
            <button
              aria-label="Previous example"
              disabled={position <= 0}
              onClick={() => setAt(position - 1)}
            >
              <ArrowLeft />
            </button>
            <span aria-live="polite">
              {position + 1} / {indices.length}
            </span>
            <button
              aria-label="Next example"
              disabled={position >= indices.length - 1}
              onClick={() => setAt(position + 1)}
            >
              <ArrowRight />
            </button>
          </div>
        </div>
        {index === undefined ? (
          <p>No examples match this filter.</p>
        ) : (
          <>
            <pre>{rows[index].prompt}</pre>
            {rows[index].expected !== undefined && <p>Reference · {rows[index].expected}</p>}
            {revealed &&
              setup.task === 'text-generation' &&
              rows[index].expected?.trim() &&
              sides.every((s) => outputs[s]?.[index]?.output.trim() && !outputs[s]?.[index]?.error) && (
                <button
                  onClick={() =>
                    openStudio('explore', {
                      tab: 'embedding',
                      dataset: [rows[index].expected, outputs.a![index].output, outputs.b![index].output]
                        .map((text) => JSON.stringify({ text }))
                        .join('\n'),
                      config: { query: rows[index].expected },
                    })
                  }
                >
                  Compare reference, A and B in Explore <ArrowRight />
                </button>
              )}
            <div className="ar-pair">
              {order.map((side, i) => {
                const answer = outputs[side]![index];
                const tag = revealed ? side.toUpperCase() : String(i + 1);
                return (
                  <div key={side} className={'ar-panel ' + (revealed ? 'ar-' + side : '')}>
                    <h2>
                      Response {tag}{' '}
                      {revealed && (
                        <small>
                          {summary.items[index][side]} · {answer.seconds.toFixed(2)} s
                        </small>
                      )}
                    </h2>
                    <pre>
                      {answer.error
                        ? revealed
                          ? answer.error
                          : 'Error. Reveal models to see details.'
                        : answer.output || '(Empty response)'}
                    </pre>
                    <div className="ar-line">
                      <button
                        aria-pressed={votes[index] === side}
                        disabled={summary.items[index].error}
                        onClick={() => vote(side)}
                      >
                        Prefer {tag}
                      </button>
                      {revealed && (
                        <>
                          <button
                            onClick={() =>
                              openStudio('playground', {
                                ...toHandoff(setup, side),
                                prompt: rows[index].prompt,
                              })
                            }
                          >
                            <Play />
                            Try
                          </button>
                          {setup.task === 'text-generation' &&
                            setup[side].backend !== 'mlx' &&
                            setup[side].backend !== 'gguf' && (
                              <button onClick={() => void inspect(side)}>
                                <ScanSearch />
                                Inspect
                              </button>
                            )}
                        </>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
            <button
              aria-pressed={votes[index] === 'tie'}
              disabled={summary.items[index].error}
              onClick={() => vote('tie')}
            >
              Tie
            </button>
          </>
        )}
      </section>
      {revealed && (
        <section className="ar-panel">
          <div className="ar-bar">
            <label className="ar-check">
              <input type="checkbox" checked={raw} onChange={(e) => setRaw(e.target.checked)} />
              Include examples and responses in report
            </label>
            <button onClick={() => void save()}>
              <Download />
              Export report
            </button>
          </div>
          <p>
            Reports include local paths, instructions, scores and votes. Save comparisons locally to keep
            them after closing the app.
          </p>
          {dpo && (
            <>
              <label className="ar-check">
                <input
                  type="checkbox"
                  checked={eligible}
                  onChange={(e) => setEligible(e.target.checked)}
                />
                These pairs are eligible for training and contain no held-out examples.
              </label>
              <div className="ar-line">
                <button disabled={!eligible} onClick={() => void save(true)}>
                  <Download />
                  Export preference pairs
                </button>
                <button
                  disabled={!eligible}
                  onClick={() =>
                    openStudio('preferences', {
                      dataset: dpo,
                      model: setup.a.modelPath,
                      task: 'text-generation',
                    })
                  }
                >
                  Open in DPO
                  <ArrowRight />
                </button>
              </div>
              <p>
                Preference pairs include the original prompts and both answers. Marked holdouts, ties,
                errors, empty and identical answers are omitted. System instructions are excluded.
              </p>
            </>
          )}
        </section>
      )}
    </>
  );
}
