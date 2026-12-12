import type { useLabDraft } from "./useLabDraft";
import type { Run } from "./labTypes";
import { runLabel } from "./labTypes";

type Props = Pick<ReturnType<typeof useLabDraft>, "draft" | "update"> & {
  resumable: Run[];
};
export default function TrainingSettings({
  draft: d,
  update,
  resumable,
}: Props) {
  const classification = d.task !== "text-generation";
  const torch = classification || d.backend === "torch";
  function numeric(
    key:
      | "length"
      | "steps"
      | "rank"
      | "rate"
      | "batchSize"
      | "evalEvery"
      | "validationLimit"
      | "seed"
      | "splitSeed",
    label: string,
    min: number,
    max: number,
    step = 1,
  ) {
    return (
      <label>
        {label}
        <input
          type="number"
          required
          value={d[key]}
          min={min}
          max={max}
          step={step}
          onChange={(e) => update({ [key]: Number(e.target.value) })}
        />
      </label>
    );
  }
  return (
    <>
      <div className="lab-section-title">
        <h3>Training settings</h3>
        <div role="group" aria-label="Settings detail" className="lab-toggle">
          <button
            type="button"
            aria-pressed={!d.advanced}
            onClick={() => update({ advanced: false })}
          >
            Guided
          </button>
          <button
            type="button"
            aria-pressed={d.advanced}
            onClick={() => update({ advanced: true })}
          >
            Advanced
          </button>
        </div>
      </div>
      <div className="lab-fields">
        {numeric("steps", "Training steps", 1, 10000)}
        {d.task !== "image-classification" &&
          numeric("length", "Max tokens / example", 32, 2048)}
        {classification && (
          <label>
            Training method
            <select
              value={d.trainingMethod}
              onChange={(e) => update({ trainingMethod: e.target.value })}
            >
              <option value="head">Head only</option>
              <option value="full">Full fine-tuning</option>
            </select>
          </label>
        )}
      </div>
      {!d.advanced ? (
        <p className="lab-muted">
          {classification
            ? d.trainingMethod === "head"
              ? "Head only freezes the backbone to save compute."
              : "Full fine-tuning changes every weight and needs more memory."
            : "LoRA updates small adapters while preserving original weights."}{" "}
          Start with 10 steps to check the setup. Advanced settings remain
          active.
        </p>
      ) : (
        <>
          <div className="lab-fields">
            {!classification && numeric("rank", "LoRA rank", 1, 64)}
            {numeric("rate", "Learning rate", 1e-7, 0.01, 1e-7)}
            {torch && numeric("batchSize", "Batch size", 1, 32)}
            {torch && (
              <label>
                Device
                <select
                  value={d.device}
                  onChange={(e) => update({ device: e.target.value })}
                >
                  <option value="auto">Auto · CUDA or CPU</option>
                  <option value="cpu">CPU</option>
                  <option value="mps">MPS · Apple GPU</option>
                </select>
              </label>
            )}
            {numeric("evalEvery", "Steps per validation", 1, 10000)}
            {torch &&
              numeric("validationLimit", "Interim validation limit", 1, 10000)}
            {numeric("seed", "Training seed", 0, 2147483647)}
            {numeric("splitSeed", "Split seed", 0, 2147483647)}
          </div>
          <p className="lab-muted">
            Keep the split seed and dataset fixed to compare runs. Change the
            training seed to test repeatability.
          </p>
        </>
      )}
      {!classification && (d.advanced || d.resume) && (
        <>
          <label>
            Continue from a checkpoint
            <select
              value={d.resume}
              onChange={(e) => update({ resume: e.target.value })}
            >
              <option value="">Start fresh</option>
              {resumable.map((r) => (
                <option key={r.id} value={r.id}>
                  {runLabel(r)}
                </option>
              ))}
              {d.resume && !resumable.some((r) => r.id === d.resume) && (
                <option value={d.resume}>Checkpoint · {d.resume}</option>
              )}
            </select>
          </label>
          {d.resume && (
            <p className="lab-notice">
              Steps are additional. Keep the dataset, seeds and settings fixed.
              PyTorch can restore optimizer state for compatible runs. Older
              adapters and MLX restart the optimizer.
            </p>
          )}
        </>
      )}
      {Object.keys(d.checks).length > 0 && (
        <p className="lab-notice">
          Replay · verify model and data against the original run.{" "}
          <button type="button" onClick={() => update({ checks: {} })}>
            Remove replay checks
          </button>
        </p>
      )}
    </>
  );
}
