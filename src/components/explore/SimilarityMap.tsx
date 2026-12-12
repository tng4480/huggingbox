import { useMemo, useState } from "react";
import { ArrowUpRight, Download, ScatterChart } from "lucide-react";
import { openStudio } from "../../stores/studio";
import { exportText } from "../../services/exportFile";
import { analyze, project, type Similarities } from "./similarity";

type Props = {
  data: Similarities;
  onProbe: (text: string) => void;
  onError: (message: string) => void;
};

export default function SimilarityMap({ data, onProbe, onError }: Props) {
  const { matrix, documents, matches } = data;
  const [groups, setGroups] = useState(3);
  const [ordering, setOrdering] = useState(matches ? "query" : "near");
  const [selected, setSelected] = useState(
    matches ? matches.indexOf(Math.max(...matches)) : 0,
  );
  const [filter, setFilter] = useState(-1);
  const { points, explained } = useMemo(() => project(matrix), [matrix]);
  const {
    centers,
    groups: assignment,
    isolation,
  } = useMemo(() => analyze(matrix, groups), [matrix, groups]);
  const scores =
    ordering === "outlier"
      ? isolation
      : ordering === "query" && matches
        ? matches
        : matrix[selected];
  const ids = documents
    .map((_, i) => i)
    .filter((i) => filter === -1 || assignment[i] === filter)
    .sort((a, b) => scores[b] - scores[a] || a - b);
  const title = data.mode === "words" ? "Word overlap" : "Local embeddings";
  const label = (id: number) => "Group " + (assignment[id] + 1);
  // Space small, labeled samples to avoid obscuring neighboring markers.
  // Leader lines point to their actual projected coordinates.
  const positions = useMemo(() => {
    const placed: { x: number; y: number; actualX: number; actualY: number }[] =
      [];
    for (const point of points) {
      const actualX = 260 + point.x * 224,
        actualY = 115 - point.y * 92;
      let x = actualX,
        y = actualY;
      if (points.length <= 40) {
        for (let t = 0; t < 160; t++) {
          const dx = actualX + Math.cos(t * 2.4) * 10 * Math.sqrt(t);
          const dy = actualY + Math.sin(t * 2.4) * 10 * Math.sqrt(t);
          if (dx < 16 || dx > 504 || dy < 16 || dy > 214) continue;
          if (placed.every((p) => Math.hypot(dx - p.x, dy - p.y) >= 23)) {
            x = dx;
            y = dy;
            break;
          }
        }
      }
      placed.push({ x, y, actualX, actualY });
    }
    return placed;
  }, [points]);
  function choose(id: number) {
    setSelected(id);
    if (assignment[id] !== filter) setFilter(-1);
  }
  function download() {
    const payload = {
      method: data.mode,
      model: data.model.split(/[\\/]/).pop(),
      query: data.query,
      dimensions: data.dimensions,
      explained,
      rows: documents.map((text, id) => ({
        text,
        group: assignment[id] + 1,
        ...points[id],
        isolation: isolation[id],
        similarityToQuery: matches?.[id],
      })),
    };
    void exportText("exploration.json", JSON.stringify(payload, null, 2)).catch(
      (e) => onError(String(e)),
    );
  }
  return (
    <section className="explore-panel" aria-label="Similarity results">
      <div className="ex-row">
        <h2>
          <ScatterChart />
          {title}
        </h2>
        <button onClick={download}>
          <Download />
          Export
        </button>
      </div>
      <p className="ex-meta" title={data.model}>
        {documents.length} passages · {data.dimensions}{" "}
        {data.mode === "words" ? "terms" : "dimensions"} ·{" "}
        {data.model.split(/[\\/]/).pop()}
      </p>
      <div className="ex-map">
        <svg
          viewBox="0 0 520 230"
          role="group"
          aria-label="Passages by similarity. Use the ranked list below to select overlapping points."
        >
          <path d="M0 115H520 M260 0V230" className="ex-axis" />
          {positions.map(({ x, y, actualX, actualY }, i) =>
            x === actualX && y === actualY ? null : (
              <line
                key={i}
                className="ex-leader"
                x1={actualX}
                y1={actualY}
                x2={x}
                y2={y}
              />
            ),
          )}
          {positions.map(({ x, y }, i) => {
            return (
              <g
                key={i}
                className={"ex-point ex-g" + assignment[i]}
                transform={"translate(" + x + " " + y + ")"}
                role="button"
                tabIndex={0}
                aria-label={label(i) + " · " + documents[i]}
                aria-pressed={i === selected}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    choose(i);
                  }
                }}
                onClick={() => choose(i)}
                opacity={filter === -1 || assignment[i] === filter ? 1 : 0.25}
              >
                <title>{label(i) + " · " + documents[i]}</title>
                <circle r={i === selected ? 10 : 8} />
                {points.length <= 40 && (
                  <text y="3.6" textAnchor="middle">
                    {i + 1}
                  </text>
                )}
              </g>
            );
          })}
          <circle
            className="ex-ring"
            r={13}
            cx={positions[selected].x}
            cy={positions[selected].y}
          />
        </svg>
      </div>
      <div className="ex-row">
        <span className="ex-meta">
          2D PCA · {Math.round(explained * 100)}% of variance shown
        </span>
        <label className="ex-inline">
          Groups
          <select
            value={groups}
            onChange={(e) => {
              setGroups(Number(e.target.value));
              setFilter(-1);
            }}
          >
            {[2, 3, 4, 5, 6]
              .filter((n) => n <= documents.length)
              .map((n) => (
                <option key={n}>{n}</option>
              ))}
          </select>
        </label>
      </div>
      <div
        className="ex-tabs"
        aria-label="Filter passages by group"
        role="group"
      >
        <button onClick={() => setFilter(-1)} aria-pressed={filter === -1}>
          All
        </button>
        {centers.map((center, i) => (
          <button
            className={"ex-g" + i}
            key={center}
            aria-pressed={filter === i}
            onClick={() => {
              setSelected(center);
              setFilter(i);
            }}
            title={documents[center]}
          >
            <i />G{i + 1} · {assignment.filter((g) => g === i).length}
          </button>
        ))}
      </div>
      <div className="ex-picked">
        <p>
          <strong>
            #{selected + 1} · {label(selected)}
          </strong>{" "}
          {documents[selected]}
        </p>
        <div className="ex-actions">
          <button onClick={() => onProbe(documents[selected])}>
            Probe tokens
            <ArrowUpRight />
          </button>
          <button
            onClick={() =>
              openStudio("playground", { prompt: documents[selected] })
            }
          >
            Playground
            <ArrowUpRight />
          </button>
        </div>
      </div>
      <div className="ex-row">
        <h3>{ids.length} passages</h3>
        <select
          aria-label="Rank passages"
          value={ordering}
          onChange={(e) => setOrdering(e.target.value)}
        >
          <option value="near">Similarity to #{selected + 1}</option>
          {matches && <option value="query">Similarity to query</option>}
          <option value="outlier">Most isolated</option>
        </select>
      </div>
      <p>
        {ordering === "outlier"
          ? "Isolation is one minus cosine similarity to the nearest other passage."
          : ordering === "query"
            ? "Cosine similarity to “" + data.query + "”"
            : "Cosine similarity in the full space. Select any row to change the reference."}
      </p>
      <div className="ex-list" role="group" aria-label="Passage ranking">
        {ids.map((id) => (
          <button
            key={id}
            onClick={() => choose(id)}
            aria-pressed={id === selected}
            className={"ex-g" + assignment[id]}
          >
            <span>
              <i />G{assignment[id] + 1} · #{id + 1}
            </span>
            <span>{documents[id]}</span>
            <b>{scores[id].toFixed(3)}</b>
          </button>
        ))}
      </div>
      <details>
        <summary>How to read the map</summary>
        <p>
          {data.mode === "words"
            ? "TF-IDF emphasizes shared distinctive words. It cannot infer meaning from synonyms."
            : "Passages are represented by the mean of unpadded final token states. A text embedding encoder usually works best."}{" "}
          The map estimates two principal components. Lines connect displaced
          labels to their projected positions. Points can overlap or appear
          close after projection. Groups use k-medoids with full cosine
          distances. Identical passages may reduce the group count.
        </p>
      </details>
    </section>
  );
}
