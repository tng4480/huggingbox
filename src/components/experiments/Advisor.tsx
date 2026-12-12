import { useEffect, useRef, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { Lightbulb, Square } from 'lucide-react';
import { useAppStore, type DownloadedModel } from '../../stores/appStore';
import { listDownloadedModels } from '../../services/modelStorage';
import { runArena } from '../../services/arena';
import { type Manifest } from './recipe';
import {
  type Proposal,
  type LossMetric,
  type Evidence,
  evidence,
  localPrompt,
  parseProposal,
  suggest,
} from './proposals';

type Props = {
  id: string;
  manifest: Manifest;
  active: boolean;
  apply: (proposal: Proposal) => void;
  onBusy: (b: boolean) => void;
};

export default function Advisor({
  id,
  manifest,
  active,
  apply,
  onBusy,
}: Props) {
  const [stats, setStats] = useState<Evidence>();
  const [models, setModels] = useState<DownloadedModel[]>([]);
  const [opened, setOpened] = useState(false);
  const [loading, setLoading] = useState(true);
  const [choice, setChoice] = useState('');
  const [proposal, setProposal] = useState<Proposal>();
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const job = useRef<AbortController | null>(null);
  const storage = useAppStore((s) => s.settings.modelStoragePath);
  useEffect(() => {
    let live = true;
    void invoke<{ metrics: LossMetric[] }>('lab_run_detail', {
      id,
      metricsOffset: 0,
    })
      .then((d) => {
        if (live) setStats(evidence(manifest, d.metrics ?? []));
      })
      .catch((e) => {
        if (live) setError(String(e));
      });
    return () => {
      live = false;
      job.current?.abort();
      job.current = null;
    };
  }, [id, manifest]);
  useEffect(() => {
    let live = true;
    if (!opened) return;
    setLoading(true);
    void listDownloadedModels(storage)
      .then((rows) => {
        if (live)
          setModels(
            rows.filter(
              (m) => !m.pipeline_tag || m.pipeline_tag === 'text-generation',
            ),
          );
      })
      .catch((e) => {
        if (live) setError('Local model inventory unavailable. ' + String(e));
      })
      .finally(() => {
        if (live) setLoading(false);
      });
    return () => {
      live = false;
    };
  }, [storage, opened]);
  async function ask() {
    const model = models.find((m) => m.id === choice);
    if (!model || !stats || job.current) return;
    const controller = new AbortController();
    job.current = controller;
    setBusy(true);
    onBusy(true);
    setError('');
    setProposal(undefined);
    try {
      const [row] = await runArena(
        {
          modelId: model.id,
          modelPath: model.storagePath,
          prompts: [localPrompt(stats)],
          maxTokens: 180,
          temperature: 0,
          task: 'text-generation',
        },
        undefined,
        controller.signal,
      );
      if (controller.signal.aborted) return;
      if (!row || row.error) throw Error(row?.error || 'No proposal returned.');
      setProposal(parseProposal(row.output, stats.learningRate));
    } catch (e) {
      if (!controller.signal.aborted) setError(String(e));
    } finally {
      if (job.current === controller) {
        job.current = null;
        setBusy(false);
        onBusy(false);
      }
    }
  }
  const recommendation = proposal ?? (stats && suggest(stats));
  return (
    <div className="exp-advisor">
      <h3>
        <Lightbulb /> Experiment advisor
      </h3>
      {stats && (
        <>
          <p>
            {stats.train &&
              `Training loss ${stats.train.start.toFixed(3)} → ${stats.train.end.toFixed(3)} (first and last ${stats.train.width}). `}
            {stats.validation &&
              `Validation loss ${stats.validation.start.toFixed(3)} → ${stats.validation.end.toFixed(3)} (first and last ${stats.validation.width} checks).`}
          </p>
          {stats.validationRows !== undefined && stats.validationRows < 10 && (
            <p className="exp-warning">
              Only {stats.validationRows} validation examples. Treat this as an
              exploratory check.
            </p>
          )}
        </>
      )}
      {recommendation && (
        <>
          <strong>
            {proposal?.generatedSummary
              ? 'Model rates · rule-based summary'
              : proposal
                ? 'Local model proposal'
                : 'Rule-based proposal'}
          </strong>
          {proposal && !proposal.generatedSummary && (
            <p>
              Review the model’s interpretation before applying. The values
              below determine the experiment.
            </p>
          )}
          <p>{recommendation.hypothesis}</p>
          <p>
            Trial 1 uses {recommendation.rates[0]}. Alternatives{' '}
            {recommendation.rates
              .slice(1)
              .map(
                (rate) =>
                  rate +
                  ' (' +
                  Number((rate / recommendation.rates[0]).toPrecision(3)) +
                  '×)',
              )
              .join(', ')}
            .
          </p>
          <p>
            Applying resets rank and batch size to the source values and keeps
            your budgets.
          </p>
          <div className="exp-line">
            <button
              disabled={active || busy}
              onClick={() => apply(recommendation)}
            >
              Apply to grid
            </button>
            {proposal && (
              <button onClick={() => setProposal(undefined)}>Use rules</button>
            )}
          </div>
        </>
      )}
      <details
        onToggle={(e) => {
          if (e.currentTarget.open) setOpened(true);
        }}
      >
        <summary>Ask a local model</summary>
        <p>
          Only aggregate loss statistics, validation count and learning rate
          enter the prompt. Suggested rates are limited to ¼–4× the original and
          the supported range.
        </p>
        {loading ? (
          <p role="status">Loading local models…</p>
        ) : models.length ? (
          <div className="exp-line">
            <select
              disabled={busy}
              aria-label="Local advisor model"
              value={choice}
              onChange={(e) => {
                setChoice(e.target.value);
                setProposal(undefined);
              }}
            >
              <option value="">Choose a local language model</option>
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.id}
                </option>
              ))}
            </select>
            {busy ? (
              <button onClick={() => job.current?.abort()}>
                <Square />
                Stop proposal
              </button>
            ) : (
              <button
                disabled={active || !stats || !choice}
                onClick={() => void ask()}
              >
                Generate proposal
              </button>
            )}
          </div>
        ) : (
          <p>Download a language model in Browse first.</p>
        )}
      </details>
      {error && <p role="alert">{error}</p>}
    </div>
  );
}
