import { useEffect, useState } from "react";
import { create } from "zustand";
import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import {
  ArrowUpRight,
  CircleStop,
  FileUp,
  FolderOpen,
  Layers3,
  Play,
  ScatterChart,
  SlidersHorizontal,
} from "lucide-react";
import { useAppStore, type DownloadedModel } from "../../stores/appStore";
import { openStudio, takeHandoff, useStudio } from "../../stores/studio";
import { listDownloadedModels } from "../../services/modelStorage";
import { parsePassages, wordMap, type Similarities } from "./similarity";
import ProbeResults, { type Probe } from "./ProbeResults";
import SimilarityMap from "./SimilarityMap";
import "./explore.css";

const sample = [
  "Solar panels store energy in home batteries",
  "Battery storage helps balance solar power",
  "Home batteries can store wind energy",
  "Wind power and solar panels reduce emissions",
  "Fresh sourdough bread needs an active starter",
  "A whole wheat starter makes tangy bread",
  "Baking sourdough bread with rye flour",
  "A sourdough starter feeds on flour and water",
  "Salt water shapes coastal rock formations",
  "Ocean waves carve coastal cliffs",
  "Storm waves erode the rock along cliffs",
  "Ocean waves fill tidal pools along coastal cliffs",
];
type Run = { id: string; action: string; status: string; projectId?: string };
type Detail = {
  status: Run;
  result?: Probe | Similarities;
  error?: { message: string };
};
type Draft = {
  mode: "words" | "embedding" | "probe";
  model: string;
  text: string;
  query: string;
  prompt: string;
  layer: string;
  position: string;
  scale: number;
  map: Similarities | null;
  mapVersion: number;
  probe: Probe | null;
  pending: string;
  error: string;
  starting: boolean;
};
const initial: Draft = {
  mode: "words",
  model: "",
  text: sample.join("\n"),
  query: "",
  map: wordMap(sample, ""),
  mapVersion: 0,
  prompt: "The currency of Japan is",
  layer: "",
  position: "",
  scale: 0,
  probe: null,
  pending: "",
  error: "",
  starting: false,
};
// Results are durable Lab runs. Keep only a transient workspace per project in memory.
const useDrafts = create<Record<string, Draft>>(() => ({}));
function patch(project: string, values: Partial<Draft>) {
  useDrafts.setState((state) => ({
    [project]: {
      ...(state[project] ?? initial),
      ...values,
      ...(values.map
        ? { mapVersion: (state[project]?.mapVersion ?? 0) + 1 }
        : {}),
    },
  }));
}

function linesFromFile(text: string) {
  const lines = text
    .trim()
    .split(/\r?\n/)
    .filter((s) => s.trim());
  if (lines.length > 256)
    throw Error("Select a subset of up to 256 passages before importing.");
  return lines
    .map((line, i) => {
      if (!line.trim().startsWith("{")) return line;
      const row = JSON.parse(line);
      const passage =
        row.text ??
        row.prompt ??
        row.messages?.find((v: { role: string }) => v.role === "user")?.content;
      if (typeof passage !== "string")
        throw Error("Missing text or prompt on line " + (i + 1));
      return passage.replace(/\r?\n/g, " ");
    })
    .join("\n");
}

async function buildLocalMap(rows: string[], query: string) {
  // Avoid worker startup for short snippets. Larger imports must leave the UI responsive.
  if (rows.length < 64 && rows.reduce((sum, s) => sum + s.length, 0) < 32_000)
    return wordMap(rows, query);
  if (typeof Worker === "undefined") return wordMap(rows, query);
  let worker: Worker;
  try {
    worker = new Worker(new URL("./lexical.worker.ts", import.meta.url), {
      type: "module",
    });
  } catch {
    return wordMap(rows, query);
  }
  try {
    return await new Promise<Similarities>((resolve, reject) => {
      worker.onmessage = ({ data }) =>
        data.result ? resolve(data.result) : reject(Error(data.error));
      worker.onerror = () =>
        reject(Error("Unable to build this map. Try a smaller sample."));
      worker.postMessage({ rows, query });
    });
  } finally {
    worker.terminate();
  }
}

export default function ExploreView() {
  const project = useStudio((s) => s.projectId);
  const incomingExplore = useStudio((s) => s.incoming.explore);
  const state = useDrafts((s) => s[project] ?? initial);
  const {
    mode,
    model,
    text,
    query,
    prompt,
    layer,
    position,
    scale,
    map,
    probe,
    pending,
    error,
    starting,
  } = state;
  const [models, setModels] = useState<DownloadedModel[]>([]);
  const [history, setHistory] = useState<Run[]>([]);
  const storage = useAppStore((s) => s.settings.modelStoragePath);
  const native = "__TAURI_INTERNALS__" in window;
  const busy = Boolean(pending || starting);
  const set = (values: Partial<Draft>) => patch(project, values);
  const fail = (e: unknown) => set({ error: String(e) });
  const modeProbe = mode === "probe";
  const modeWords = mode === "words";
  const inputChanged =
    map &&
    (mode !== map.mode ||
      text.trim() !== map.documents.join("\n") ||
      query.trim() !== map.query ||
      (!modeWords && model !== map.model));

  useEffect(() => {
    const incoming = takeHandoff("explore");
    if (!incoming) return;
    const next: Partial<Draft> = { error: "" };
    if (incoming.model) {
      next.model = incoming.model;
      next.mode = "embedding";
    }
    if (incoming.prompt) {
      next.mode = "probe";
      next.prompt = incoming.prompt;
      next.position = "";
      next.layer = "";
    }
    if (incoming.dataset) {
      try {
        next.text = linesFromFile(incoming.dataset);
        next.mode = incoming.model || incoming.tab === "embedding" ? "embedding" : "words";
        next.query = typeof incoming.config?.query === "string" ? incoming.config.query : "";
        next.map = null;
      } catch (e) {
        next.error = String(e);
      }
    }
    if (incoming.runId && incoming.tab === "explore")
      next.pending = incoming.runId;
    patch(project, next);
  }, [project, incomingExplore]);

  useEffect(() => {
    if (!native) return;
    let live = true;
    void listDownloadedModels(storage)
      .then((rows) => {
        if (live) setModels(rows);
      })
      .catch((e) => {
        if (live) patch(project, { error: String(e) });
      });
    return () => {
      live = false;
    };
  }, [storage, project, native]);

  useEffect(() => {
    if (!native || busy) return;
    let live = true;
    void invoke<Run[]>("lab_runs", { projectId: project, limit: 100 })
      .then((rows) => {
        if (!live) return;
        const own = rows.filter((row) => row.action === "explore");
        setHistory(own.filter((row) => row.status === "completed"));
        const active = own.find((row) => row.status === "running");
        if (active) patch(project, { pending: active.id });
      })
      .catch((e) => {
        if (live) patch(project, { error: String(e) });
      });
    return () => {
      live = false;
    };
  }, [project, busy, native]);

  useEffect(() => {
    if (!pending) return;
    let live = true;
    let timer: number | undefined;
    async function check() {
      try {
        const {
          status,
          result,
          error: err,
        } = await invoke<Detail>("lab_run_detail", { id: pending });
        if (!live) return;
        if (
          status.action !== "explore" ||
          (status.projectId ?? "default") !== project
        )
          throw Error("Select an exploration from this project.");
        if (status.status === "running") {
          timer = window.setTimeout(check, 1200);
          return;
        }
        if (status.status !== "completed" || !result)
          throw Error(err?.message || "Exploration " + status.status);
        if (result.mode === "probe") {
          patch(project, {
            pending: "",
            error: "",
            mode: "probe",
            model: result.model,
            prompt: result.prompt,
            scale: result.scale,
            layer: String(result.layer),
            position: String(result.position),
            probe: result,
          });
        } else {
          patch(project, {
            pending: "",
            error: "",
            mode: result.mode,
            model: result.model,
            map: result,
            text: result.documents.join("\n"),
            query: result.query,
          });
        }
      } catch (e) {
        if (live) patch(project, { pending: "", error: String(e) });
      }
    }
    void check();
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, [project, pending]);

  async function choose(file: boolean) {
    try {
      const path = await open(
        file
          ? {
              multiple: false,
              filters: [{ name: "Passages", extensions: ["txt", "jsonl"] }],
            }
          : { directory: true, multiple: false },
      );
      if (typeof path !== "string") return;
      if (file) {
        const content = await invoke<string>("lab_read_dataset", { path });
        set({ text: linesFromFile(content), error: "" });
      } else set({ model: path, layer: "", position: "", error: "" });
    } catch (e) {
      fail(e);
    }
  }
  async function run() {
    set({ error: "" });
    try {
      const rows = modeProbe ? [] : parsePassages(text);
      if (modeWords) {
        set({ starting: true });
        set({ map: await buildLocalMap(rows, query.trim()) });
        return;
      }
      if (!native || !model.trim())
        throw Error(
          "Select a local Transformers checkpoint in the desktop app.",
        );
      set({ starting: true });
      const config = {
        action: "explore",
        backend: "torch",
        model_path: model,
        mode,
        project_id: project,
        ...(modeProbe
          ? {
              prompt,
              scale,
              ...(position !== "" ? { position: Number(position) } : {}),
              ...(layer !== "" ? { layer: Number(layer) } : {}),
            }
          : { dataset: JSON.stringify(rows), query: query.trim() }),
      };
      const id = await invoke<string>("lab_start", { config });
      set({ pending: id });
    } catch (e) {
      fail(e);
    } finally {
      set({ starting: false });
    }
  }

  return (
    <div className="explore-view">
      <header className="ex-row">
        <div>
          <h1>Explore</h1>
          <p>
            Find patterns in text or measure how a decoder responds to a changed
            activation.
          </p>
        </div>
        {history.length > 0 && (
          <select
            aria-label="Open recent exploration"
            disabled={busy}
            value=""
            onChange={(e) => set({ pending: e.target.value, error: "" })}
          >
            <option disabled value="">
              Recent explorations
            </option>
            {history.map((r) => (
              <option key={r.id} value={r.id}>
                {new Date(Number(r.id.split("-")[0])).toLocaleString()}
              </option>
            ))}
          </select>
        )}
      </header>
      <div
        className="ex-tabs ex-modes"
        role="group"
        aria-label="Exploration mode"
      >
        <button
          aria-pressed={modeWords}
          disabled={busy}
          onClick={() => set({ mode: "words", error: "" })}
        >
          <ScatterChart />
          Word map
        </button>
        <button
          aria-pressed={mode === "embedding"}
          disabled={busy}
          onClick={() => set({ mode: "embedding", error: "" })}
        >
          <Layers3 />
          Embeddings
        </button>
        <button
          aria-pressed={modeProbe}
          disabled={busy}
          onClick={() => set({ mode: "probe", error: "" })}
        >
          <SlidersHorizontal />
          Activation probe
        </button>
      </div>
      <div className="ex-layout">
        <section className="explore-panel">
          <h2>
            {modeProbe
              ? "Adjust a block update"
              : modeWords
                ? "Map shared vocabulary"
                : "Map by meaning"}
          </h2>
          <p>
            {modeWords
              ? "Compare passages with TF-IDF. This runs instantly on your device without a model."
              : modeProbe
                ? "Run a decoder twice and scale one transformer block’s contribution at one token in the second pass. The model files stay unchanged."
                : "Use a local text encoder to compare passages, including ones that use different words."}
          </p>
          <fieldset disabled={busy}>
            {!modeWords && (
              <>
                {!native && (
                  <p role="status">
                    Open the desktop app for local models. The word map also
                    works in this preview.
                  </p>
                )}
                <label>
                  {modeProbe ? "Decoder checkpoint" : "Text encoder"}
                  <select
                    disabled={!native}
                    value={model}
                    onChange={(e) =>
                      set({ model: e.target.value, layer: "", position: "" })
                    }
                  >
                    <option value="">Choose a local model</option>
                    {model && !models.some((m) => m.storagePath === model) && (
                      <option value={model}>{model}</option>
                    )}
                    {models.map((m) => (
                      <option key={m.id} value={m.storagePath}>
                        {m.id}
                      </option>
                    ))}
                  </select>
                </label>
                <div className="ex-actions">
                  <button disabled={!native} onClick={() => void choose(false)}>
                    <FolderOpen />
                    Folder
                  </button>
                  <button
                    onClick={() =>
                      openStudio("lab", {
                        backend: "torch",
                        task: "text-generation",
                        tab: "train",
                      })
                    }
                  >
                    PyTorch setup
                    <ArrowUpRight />
                  </button>
                </div>
                <p>
                  Requires local Transformers safetensors and the Lab PyTorch
                  runtime. Inputs and results stay in local run history.
                </p>
              </>
            )}
            {modeProbe ? (
              <>
                <label>
                  Raw prompt
                  <textarea
                    rows={4}
                    value={prompt}
                    maxLength={4000}
                    onChange={(e) =>
                      set({ prompt: e.target.value, position: "" })
                    }
                  />
                </label>
                <div className="ex-fields">
                  <label>
                    Block (from 0)
                    <input
                      type="number"
                      min={0}
                      placeholder="Middle"
                      value={layer}
                      onChange={(e) => set({ layer: e.target.value })}
                    />
                  </label>
                  <label>
                    Token (from 0)
                    <input
                      type="number"
                      min={0}
                      placeholder="Last"
                      value={position}
                      onChange={(e) => set({ position: e.target.value })}
                    />
                  </label>
                </div>
                <label>
                  Update multiplier · {scale}×
                  <input
                    type="range"
                    min="0"
                    max="2"
                    step="0.1"
                    value={scale}
                    onChange={(e) => set({ scale: Number(e.target.value) })}
                  />
                </label>
                <div className="ex-tabs">
                  {[0, 1, 2].map((n, i) => (
                    <button
                      key={n}
                      onClick={() => set({ scale: n })}
                      aria-pressed={scale === n}
                    >
                      {["Remove", "Control", "Double"][i]}
                    </button>
                  ))}
                </div>
              </>
            ) : (
              <>
                <div className="ex-row">
                  <button disabled={!native} onClick={() => void choose(true)}>
                    <FileUp />
                    TXT or JSONL
                  </button>
                  <button
                    onClick={() =>
                      set({
                        text: sample.join("\n"),
                        query: "",
                        error: "",
                        ...(modeWords ? { map: initial.map } : {}),
                      })
                    }
                  >
                    Load sample
                  </button>
                </div>
                <label>
                  Passages ·{" "}
                  {text.split(/\r?\n/).filter((l) => l.trim()).length} / 256
                  <textarea
                    rows={10}
                    value={text}
                    placeholder="One passage per line"
                    maxLength={1024256}
                    onChange={(e) => set({ text: e.target.value })}
                  />
                </label>
                <label>
                  Search query (optional)
                  <input
                    type="search"
                    placeholder={
                      modeWords ? "solar batteries" : "renewable power"
                    }
                    maxLength={4000}
                    value={query}
                    onChange={(e) => set({ query: e.target.value })}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") void run();
                    }}
                  />
                </label>
              </>
            )}
            <button
              className="ex-primary"
              disabled={
                !modeWords &&
                (!native || !model || (modeProbe && !prompt.trim()))
              }
              onClick={() => void run()}
            >
              <Play />
              {modeProbe
                ? "Compare passes"
                : modeWords
                  ? "Update map"
                  : "Embed passages"}
            </button>
          </fieldset>
          {busy && (
            <div className="ex-row">
              <p role="status">
                {modeWords && !pending
                  ? "Building word map…"
                  : "Reading local model…"}
              </p>
              {pending && (
                <button
                  onClick={() =>
                    void invoke("lab_cancel", { id: pending }).catch(fail)
                  }
                >
                  <CircleStop />
                  Stop
                </button>
              )}
            </div>
          )}
          {error && <p role="alert">{error}</p>}
        </section>
        {modeProbe ? (
          probe ? (
            <div className="ex-results">
              {(model !== probe.model ||
                prompt !== probe.prompt ||
                scale !== probe.scale ||
                position !== String(probe.position) ||
                layer !== String(probe.layer)) && (
                <p role="status">
                  Showing the previous comparison. Rerun to apply edits.
                </p>
              )}
              <ProbeResults
                data={probe}
                canPick={
                  !busy && prompt === probe.prompt && model === probe.model
                }
                onPosition={(n) => set({ position: String(n) })}
              />
            </div>
          ) : (
            <section className="explore-panel ex-guide">
              <h2>Start with the final token</h2>
              <p>
                Choose a decoder such as Qwen2 or Llama. Leave block and token
                blank to change the middle block at the last position.
              </p>
              <h3>0× · Remove</h3>
              <p>
                Pass the block input through at that position, leaving the other
                tokens intact.
              </p>
              <h3>1× · Control</h3>
              <p>
                Keep the original update. The two next-token distributions
                should agree.
              </p>
              <h3>2× · Double</h3>
              <p>
                Add the update twice. Compare which tokens gain and lose
                probability.
              </p>
            </section>
          )
        ) : map && mode === map.mode ? (
          <div className="ex-results">
            {inputChanged && (
              <p role="status">
                Showing the previous map. Rerun to apply edits.
              </p>
            )}
            <SimilarityMap
              key={state.mapVersion}
              data={map}
              onProbe={(value) =>
                set({
                  mode: "probe",
                  prompt: value,
                  position: "",
                  layer: "",
                  model: "",
                  error: "",
                })
              }
              onError={fail}
            />
          </div>
        ) : (
          <section className="explore-panel ex-guide">
            <h2>Build a similarity map</h2>
            <p>
              Use 3–256 passages, one per line.{" "}
              {modeWords
                ? "TF-IDF scores exact words."
                : "Use a small text encoder with up to 256 tokens per passage."}
            </p>
            <h3>1 · Search</h3>
            <p>
              Enter a query to rank every passage, or select a point to see its
              closest neighbors.
            </p>
            <h3>2 · Group</h3>
            <p>
              Change the number of clusters and select one to review related
              passages.
            </p>
            <h3>3 · Check outliers</h3>
            <p>
              Rank by isolation to find passages far from their nearest
              neighbors.
            </p>
          </section>
        )}
      </div>
    </div>
  );
}
