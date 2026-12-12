import { useState } from "react";
import type { Cell, Result } from "./labTypes";
import Button from "../shared/Button";
export default function LensReadout({
  result,
  useLens,
}: {
  result: Result;
  useLens: (path: string) => void;
}) {
  const [kind, setKind] = useState("ordinary");
  const [cell, setCell] = useState<Cell | null>(null);
  const viewKind = result.views?.[kind]
    ? kind
    : Object.keys(result.views || {})[0] || kind;
  const cells = result.views?.[viewKind] || [];
  const index = (list: Cell[]) =>
    new Map(list.map((c) => [c.layer + "/" + c.position, c]));
  const grid = index(cells);
  const base = index(
    result.views?.[viewKind.replace(/ · adapter$/, " · base")] || [],
  );
  const changes = viewKind.endsWith(" · adapter")
    ? cells.filter(
        (c) =>
          base.get(c.layer + "/" + c.position)?.top[0]?.token !==
          c.top[0]?.token,
      ).length
    : null;
  const layers = [...new Set(cells.map((c) => c.layer))];
  return (
    <>
      {result.calibration_count != null && (
        <p className="lab-badge">
          Exploratory lens · {result.calibration_count} calibration prompts ·
          sampled layers
        </p>
      )}
      <p>{result.meaning}</p>
      <label>
        Readout
        <select
          value={viewKind}
          onChange={(e) => {
            setKind(e.target.value);
            setCell(null);
          }}
        >
          {Object.keys(result.views || {}).map((k) => (
            <option key={k}>{k}</option>
          ))}
        </select>
      </label>
      {changes != null && base.size > 0 && (
        <p className="lab-notice">
          The highest-scoring token differs from the original at {changes} of{" "}
          {cells.length} sampled positions. Select a cell to compare its
          readout.
        </p>
      )}
      <div className="lens-grid">
        <table>
          <caption>
            Select a layer and token to inspect its top five vocabulary scores.
          </caption>
          <thead>
            <tr>
              <th>Layer</th>
              {result.tokens?.map((t, i) => (
                <th key={i}>
                  {i}: {t}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {layers.map((layer) => (
              <tr key={layer}>
                <th>{layer}</th>
                {result.tokens?.map((_, position) => {
                  const c = grid.get(layer + "/" + position);
                  return (
                    <td key={position}>
                      <button
                        className={cell === c ? "selected" : ""}
                        aria-pressed={cell === c}
                        disabled={!c}
                        onClick={() => setCell(c || null)}
                        aria-label={`Layer ${layer}, token ${position}: ${c?.top[0]?.token}`}
                      >
                        {c?.top[0]?.token || "—"}
                      </button>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {cell && (
        <section aria-live="polite">
          <h3>
            Layer {cell.layer} · position {cell.position}
          </h3>
          {changes != null && (
            <p>
              Original leading token ·{" "}
              {JSON.stringify(
                base.get(cell.layer + "/" + cell.position)?.top[0]?.token,
              )}
            </p>
          )}
          <ol>
            {cell.top.map((v, i) => (
              <li key={i}>
                {JSON.stringify(v.token)}{" "}
                <span className="lab-muted">score {v.score.toFixed(3)}</span>
              </li>
            ))}
          </ol>
        </section>
      )}
      {result.lens_path && (
        <Button
          onClick={() => {
            useLens(result.lens_path!);
          }}
        >
          Use this fitted lens
        </Button>
      )}
    </>
  );
}
