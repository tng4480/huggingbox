import { ArrowUpRight, Focus } from "lucide-react";
import { openStudio } from "../../stores/studio";

export type Probe = {
  mode: "probe";
  model: string;
  prompt: string;
  layers: number;
  layer: number;
  scale: number;
  position: number;
  tokens: { id: number; label: string }[];
  distance: number;
  candidates: {
    id: number;
    token: string;
    original: number;
    changed: number;
  }[];
};
const percent = (n: number) =>
  (100 * n).toLocaleString(undefined, { maximumSignificantDigits: 4 }) + "%";

export default function ProbeResults({
  data,
  onPosition,
  canPick,
}: {
  data: Probe;
  onPosition: (position: number) => void;
  canPick: boolean;
}) {
  const [first] = data.candidates;
  const original = data.candidates.reduce((a, b) =>
    a.original > b.original ? a : b,
  );
  return (
    <section className="explore-panel" aria-label="Intervention results">
      <div className="ex-row">
        <h2>
          <Focus />
          Next-token change
        </h2>
        <button
          onClick={() =>
            openStudio("lab", {
              model: data.model,
              task: "text-generation",
              backend: "torch",
              tab: "inspect",
              prompt: data.prompt,
            })
          }
        >
          Lab lenses
          <ArrowUpRight />
        </button>
      </div>
      <p className="ex-meta" title={data.model}>
        {data.model.split(/[\\/]/).pop()} · Block {data.layer} of 0–
        {data.layers - 1} · Token {data.position} · {data.scale}×
      </p>
      <div className="ex-facts">
        <div>
          <span>Original top token</span>
          <strong>{JSON.stringify(original.token)}</strong>
        </div>
        <div>
          <span>Changed top token</span>
          <strong>{JSON.stringify(first.token)}</strong>
        </div>
        <div>
          <span>Total variation</span>
          <strong>{percent(data.distance)}</strong>
        </div>
      </div>
      <h3>Prompt tokens</h3>
      <div
        className="ex-tabs ex-tokens"
        role="group"
        aria-label="Choose a token for the next experiment"
      >
        {data.tokens.map((token, i) => (
          <button
            key={i}
            aria-pressed={data.position === i}
            disabled={!canPick}
            title={"Position " + i + " · ID " + token.id}
            onClick={() => onPosition(i)}
          >
            {i} · {JSON.stringify(token.label)}
          </button>
        ))}
      </div>
      <p>
        Highlighted token received the update.{" "}
        {canPick
          ? "Choose a token to set the next position, then rerun."
          : "Rerun with the edited prompt to select tokens."}
      </p>
      <h3>Next-token probabilities</h3>
      <table>
        <thead>
          <tr>
            <th>Token</th>
            <th>Original</th>
            <th>Modified</th>
            <th>Δ in pp</th>
          </tr>
        </thead>
        <tbody>
          {data.candidates.map((c) => (
            <tr key={c.id}>
              <td title={"ID " + c.id}>{JSON.stringify(c.token)}</td>
              <td>{percent(c.original)}</td>
              <td>{percent(c.changed)}</td>
              <td>
                {((c.changed - c.original) * 100).toLocaleString(undefined, {
                  signDisplay: "exceptZero",
                  maximumSignificantDigits: 3,
                })}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p>
        Top five from either pass, with changes in percentage points. Total
        variation measures how much probability moved across the whole
        vocabulary. These effects apply to this prompt and intervention only.
      </p>
    </section>
  );
}
