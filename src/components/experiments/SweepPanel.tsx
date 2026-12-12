import { useState } from 'react';
import { Play } from 'lucide-react';
import Advisor from './Advisor';
import { applyProposal } from './proposals';
import {
  plan,
  startingGrid,
  type Grid,
  type Run,
  type Manifest,
} from './recipe';
import { startSweep, useSweep } from './sweep';

type Props = { run: Run; manifest: Manifest; projectId: string };

export default function SweepPanel({ run, manifest, projectId }: Props) {
  const [grid, setGrid] = useState<Grid>(() =>
    startingGrid(manifest.settings ?? {}),
  );
  const [proposing, setProposing] = useState(false);
  const [applied, setApplied] = useState(false);
  const active = useSweep((s) => s.active);
  let budget: ReturnType<typeof plan> | undefined;
  let error = '';
  try {
    budget = plan(grid, run);
  } catch (e) {
    error = e instanceof Error ? e.message : String(e);
  }
  const field = (key: keyof Grid, label: string) => {
    const number = typeof grid[key] === 'number';
    return (
      <label>
        {label}
        <input
          type={number ? 'number' : 'text'}
          value={grid[key]}
          step={key === 'gib' ? 'any' : 1}
          onChange={(e) => {
            setApplied(false);
            setGrid({
              ...grid,
              [key]: number ? Number(e.target.value) : e.target.value,
            });
          }}
        />
      </label>
    );
  };
  return (
    <section className="exp-sweep">
      <Advisor
        id={run.id}
        manifest={manifest}
        active={active}
        onBusy={setProposing}
        apply={(proposal) => {
          setGrid((current) => applyProposal(current, manifest, proposal));
          setApplied(true);
        }}
      />
      <h3>Hyperparameter sweep</h3>
      {applied && (
        <p className="exp-summary" role="status">
          Proposal applied. Review trial order and budgets before starting.
        </p>
      )}

      <p>
        Separate choices with commas. Trials run sequentially with the same
        dataset and split.
      </p>
      <div className="exp-fields">
        {field('rates', 'Learning rates')}
        {run.task === 'text-generation' && field('ranks', 'LoRA ranks')}
        {run.backend !== 'mlx' && field('batches', 'Batch sizes')}
        {field('steps', 'Steps per trial')}
        {field('trials', 'Trial limit')}
        {field('minutes', 'Minutes')}
        {field('gib', 'Storage estimate limit (GiB)')}
      </div>
      {error && <p role="alert">{error}</p>}
      {budget && (
        <p className="exp-summary">
          {budget.trials.length} of {budget.combinations} combinations ·{' '}
          {budget.trials.length * grid.steps} steps · ~
          {((budget.trials.length * budget.estimate) / 2 ** 30).toFixed(2)} GiB
        </p>
      )}
      {budget && budget.trials.length < 2 && (
        <p className="exp-warning">
          Only one trial fits. A comparison needs at least two distinct settings
          within budget.
        </p>
      )}
      {budget && (
        <details>
          <summary>Preview trial order</summary>
          <table>
            <thead>
              <tr>
                <th>Trial</th>
                <th>Rate</th>
                <th>Rank</th>
                <th>Batch</th>
              </tr>
            </thead>
            <tbody>
              {budget.trials.map((trial, i) => (
                <tr key={i}>
                  <td>{i + 1}</td>
                  <td>{trial.learning_rate}</td>
                  <td>{trial.rank ?? '—'}</td>
                  <td>{trial.batch_size ?? 1}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
      <p>
        Budget checks happen before each trial. Running trials finish even if
        time or disk estimates are exceeded. Keep HuggingBox open.
      </p>
      <button
        className="exp-primary"
        disabled={active || proposing || !budget || run.status !== 'completed'}
        onClick={() =>
          budget && void startSweep(run, manifest, budget, projectId)
        }
      >
        <Play /> Start sweep
      </button>
    </section>
  );
}
