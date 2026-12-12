import { memo } from "react";
import type { Detail, Metric } from "./labTypes";

type Point = { step: number; loss: number };
function points(series: Metric[], key: "train_loss" | "val_loss"): Point[] {
  return series.flatMap((m, i) => {
    const value = m[key];
    return typeof value === "number" && Number.isFinite(value)
      ? [{ step: m.iteration ?? i + 1, loss: value }]
      : [];
  });
}

function duration(seconds: number) {
  if (seconds < 60) return Math.ceil(seconds) + "s";
  const minutes = Math.ceil(seconds / 60);
  return minutes < 60
    ? minutes + "m"
    : Math.floor(minutes / 60) + "h " + (minutes % 60) + "m";
}

function TrainingChart({ detail }: { detail: Detail }) {
  const { metrics, manifest, status } = detail;
  const training = points(metrics, "train_loss");
  const validation = points(metrics, "val_loss");
  const last = training[training.length - 1];
  const recent = validation[validation.length - 1];
  const latest = metrics
    .slice()
    .reverse()
    .find((m) => m.kind === "metric");
  const total = manifest?.settings?.steps;
  const running = status.status === "running";
  const phase =
    !last && running
      ? detail.log
          .split("\n")
          .reverse()
          .find((row) => row.startsWith("HB_LAB:") && row.includes('"phase"'))
      : undefined;
  let stage = "Preparing run…";
  if (phase)
    try {
      stage = JSON.parse(phase.slice(7)).message || stage;
    } catch {
      /* log may have a partial record */
    }
  if (!last) return running ? <p role="status">{stage}</p> : null;
  const steps = Math.max(1, last.step);
  const maximum = Math.max(
    0.01,
    ...training.map((p) => p.loss),
    ...validation.map((p) => p.loss),
  );
  const x = (step: number) => 44 + (step / steps) * 432;
  const y = (value: number) => 130 - (value / maximum) * 114;
  const best = validation.reduce<Point | undefined>(
    (a, b) => (!a || b.loss < a.loss ? b : a),
    undefined,
  );
  const trend = validation.slice(-3);
  const rising =
    trend.length === 3 &&
    trend[0].loss < trend[1].loss &&
    trend[1].loss < trend[2].loss;
  const trainStart = trend.length
    ? training.find((p) => p.step >= trend[0].step)
    : null;
  return (
    <section className="lab-training" aria-label="Training progress">
      <div className="lab-section-title">
        <h3>
          Step {last.step}
          {total ? " / " + total : ""}
        </h3>
        <span className="lab-muted">
          {typeof latest?.examples_per_second === "number" &&
            latest.examples_per_second.toFixed(1) + " examples/s "}
          {typeof latest?.tokens_per_second === "number" &&
            latest.tokens_per_second.toFixed(0) + " tokens/s "}
          {typeof latest?.current_memory === "number" &&
            latest.current_memory.toFixed(2) + " GB " + (latest.memory_source ?? "")}
          {typeof latest?.peak_memory === "number" &&
            latest.peak_memory.toFixed(2) + " GB peak " + (latest.memory_source ?? "")}
          {running &&
            typeof latest?.eta_seconds === "number" &&
            " · ~" + duration(latest.eta_seconds) + " left"}
        </span>
      </div>
      {total && (
        <progress aria-label="Training steps" max={total} value={last.step} />
      )}
      <div className="lab-score-grid">
        <div>
          <strong>{last.loss.toFixed(3)}</strong>
          <span>Training loss · solid</span>
        </div>
        <div>
          <strong>{recent?.loss.toFixed(3) ?? "—"}</strong>
          <span>Validation · dashed</span>
        </div>
        <div>
          <strong>{best?.loss.toFixed(3) ?? "—"}</strong>
          <span>
            {best ? "Lowest at step " + best.step : "Awaiting validation"}
          </span>
        </div>
      </div>
      <svg
        viewBox="0 0 500 156"
        role="img"
        aria-label={`Loss through step ${steps}. Training from ${training[0].loss.toFixed(3)} to ${last.loss.toFixed(3)}. ${recent ? "Validation from " + validation[0].loss.toFixed(3) + " to " + recent.loss.toFixed(3) : "No validation yet."}`}
      >
        {[0, 0.5, 1].map((p) => (
          <g key={p}>
            <line
              x1="44"
              x2="476"
              y1={y(maximum * p)}
              y2={y(maximum * p)}
              stroke="var(--border)"
            />
            <text x="38" y={y(maximum * p) + 4} textAnchor="end">
              {(maximum * p).toFixed(2)}
            </text>
          </g>
        ))}
        {[training, validation].map((line, i) => {
          const end = line[line.length - 1];
          const color = i ? "var(--success)" : "var(--accent-primary)";
          return end ? (
            <g key={i}>
              <polyline
                fill="none"
                stroke={color}
                strokeWidth="2"
                strokeDasharray={i ? "6 3" : undefined}
                points={line
                  .map((p) => x(p.step).toFixed(1) + "," + y(p.loss).toFixed(1))
                  .join(" ")}
              />
              <circle r="3" cx={x(end.step)} cy={y(end.loss)} fill={color} />
            </g>
          ) : null;
        })}
        <text x="44" y="149">
          0
        </text>
        <text x="260" y="149" textAnchor="middle">
          Step
        </text>
        <text x="476" y="149" textAnchor="end">
          {steps}
        </text>
      </svg>
      {rising && trainStart && trainStart.loss > last.loss && (
        <p className="lab-notice">
          Possible overfitting. Validation loss rose twice while training loss
          fell. Compare an earlier checkpoint before training longer.
        </p>
      )}
      {manifest?.continuation && (
        <p className="lab-muted">{manifest.continuation}</p>
      )}
      {manifest?.full_val_loss != null && (
        <p>
          Full validation loss · {manifest.full_val_loss.toFixed(3)}{" "}
          {manifest.device && " · " + manifest.device.toUpperCase()}
        </p>
      )}
      {manifest?.best_step != null && (
        <p className="lab-muted">
          Selected checkpoint · step {manifest.best_step}{" "}
          {manifest.selection_count &&
            " · " + manifest.selection_count + " validation examples per check"}
        </p>
      )}
    </section>
  );
}
export default memo(TrainingChart);
