import { useState } from "react";
import type { EvaluationRow, Result } from "./labTypes";
import { ScanSearch } from "lucide-react";
import Button from "../shared/Button";

function outcome(row: EvaluationRow) {
  const before = row.base.text.trim() === row.expected.trim();
  const after = row.adapter.text.trim() === row.expected.trim();
  return before
    ? after
      ? "Both correct"
      : "Regression"
    : after
      ? "Improved"
      : "Both missed";
}

type CellFilter = { variant: string; expected: string; predicted: string };
export default function EvaluationPanel({
  result,
  inspect,
}: {
  result: Result;
  inspect?: (text: string) => void;
}) {
  const [filter, setFilter] = useState("");
  const [cell, setCell] = useState<CellFilter | null>(null);
  const [limit, setLimit] = useState(12);
  const rows = result.rows ?? [];
  const classification = !!result.classification_metrics;
  if (!result.scores) return null;
  const counts: Record<string, number> = {
    Regression: 0,
    Improved: 0,
    "Both missed": 0,
    "Both correct": 0,
  };
  for (const row of rows) counts[outcome(row)]++;
  const visible = rows
    .map((row, index) => ({ row, index }))
    .filter(({ row }) => {
      if (cell)
        return (
          row.expected === cell.expected &&
          (cell.variant === "base" ? row.base : row.adapter).text ===
            cell.predicted
        );
      return !filter || outcome(row) === filter;
    });
  const labels: Record<string, string> = classification
    ? { base: "Before training", adapter: "Trained model" }
    : { base: "Original", adapter: "Adapter" };
  return (
    <section>
      <h3>
        {rows.length} held-out examples ·{" "}
        {classification ? "accuracy" : "exact match"}
      </h3>
      <div className="lab-score-grid">
        {["base", "adapter"].map((name) => (
          <div key={name}>
            <strong>{(result.scores![name] * 100).toFixed(1)}%</strong>
            <span>
              {labels[name]} · {Math.round(result.scores![name] * rows.length)}{" "}
              / {rows.length}
            </span>
          </div>
        ))}
      </div>
      {rows.length < 20 && (
        <p className="lab-notice">
          Small test set. A single example changes this score by{" "}
          {(100 / Math.max(1, rows.length)).toFixed(1)} percentage points. Use a
          larger set before choosing a model.
        </p>
      )}
      <p className="lab-muted">{result.metric}</p>
      {result.classification_metrics &&
        Object.entries(result.classification_metrics).map(([name, m]) => (
          <details key={name}>
            <summary>
              {labels[name]} · macro F1 {(m.macro_f1 * 100).toFixed(1)}%
            </summary>
            <div className="lens-grid">
              <table>
                <caption>Choose a count to filter examples by label.</caption>
                <thead>
                  <tr>
                    <th scope="col">Actual / predicted</th>
                    {m.labels.map((l) => (
                      <th key={l} scope="col">
                        {l}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {m.confusion_matrix.map((line, i) => (
                    <tr key={i}>
                      <th scope="row">{m.labels[i]}</th>
                      {line.map((n, j) => (
                        <td key={j}>
                          {n === 0 ? (
                            0
                          ) : (
                            <button
                              aria-label={`${n} examples of ${m.labels[i]} predicted as ${m.labels[j]}`}
                              onClick={() => {
                                setLimit(12);
                                setCell({
                                  variant: name,
                                  expected: m.labels[i],
                                  predicted: m.labels[j],
                                });
                                setFilter("");
                              }}
                            >
                              {n}
                            </button>
                          )}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        ))}
      <label>
        Review examples
        <select
          value={cell ? "cell" : filter}
          onChange={(e) => {
            setFilter(e.target.value);
            setCell(null);
            setLimit(12);
          }}
        >
          {cell && (
            <option value="cell">
              {labels[cell.variant]} · {cell.expected} → {cell.predicted}
            </option>
          )}
          <option value="">All outcomes ({rows.length})</option>
          {Object.entries(counts).map(([name, total]) => (
            <option key={name} value={name}>
              {name} ({total})
            </option>
          ))}
        </select>
      </label>
      {visible.slice(0, limit).map(({ row, index }) => (
        <article className="lab-example" key={index}>
          <h3>
            #{index + 1} · {outcome(row)}
          </h3>
          <p className="whitespace-pre-wrap">
            {row.prompt.map((m) => m.content).join("\n")}
          </p>
          <p>
            <b>Expected</b> {row.expected}
          </p>
          <div className="lab-fields">
            {(["base", "adapter"] as const).map((name) => (
              <div key={name}>
                <b>{labels[name]}</b>{" "}
                {row[name].seconds != null && (
                  <span className="lab-muted">
                    {row[name].seconds!.toFixed(2)}s
                  </span>
                )}
                <pre>{row[name].text || "(empty)"}</pre>
              </div>
            ))}
          </div>
          {inspect && !classification && (
            <Button
              icon={<ScanSearch size={18} strokeWidth={1.5} />}
              onClick={() =>
                inspect(row.prompt.map((m) => m.content).join("\n"))
              }
            >
              Inspect input
            </Button>
          )}
        </article>
      ))}
      {!visible.length && <p role="status">No examples match this filter.</p>}
      {visible.length > limit && (
        <Button onClick={() => setLimit(limit + 12)}>
          Show more ({visible.length - limit} left)
        </Button>
      )}
    </section>
  );
}
