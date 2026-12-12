import { useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { revealItemInDir } from "@tauri-apps/plugin-opener";
import {
  Activity,
  ArrowRight,
  ChartNoAxesCombined,
  Database,
  FileCheck2,
  FolderOpen,
  GitCompare,
  Play,
  ScanSearch,
  SlidersHorizontal,
  Square,
  Upload,
} from "lucide-react";
import { useAppStore, type DownloadedModel } from "../../stores/appStore";
import { useStudio, openStudio, type StudioTask } from "../../stores/studio";
import { listDownloadedModels } from "../../services/modelStorage";
import Button from "../shared/Button";
import { useLabRuns } from "./useLabRuns";
import { useLabDraft } from "./useLabDraft";
import { native, runLabel, type Detail } from "./labTypes";
import EvaluationPanel from "./EvaluationPanel";
import LensReadout from "./LensReadout";
import TrainingChart from "./TrainingChart";
import TrainingSettings from "./TrainingSettings";
import "./lab.css";

const reviews = [
  "Beautifully made and easy to use",
  "I loved the ending",
  "Excellent sound and battery life",
  "I would buy it again",
  "Works well every day",
  "The staff were incredibly helpful",
  "It arrived early and works perfectly",
  "The food was delicious",
  "The fabric feels wonderful",
  "A delightful surprise",
  "It broke after a day",
  "The sound cuts out",
  "I regret buying this",
  "The room was filthy",
  "I could not finish this book",
  "The service was painfully slow",
  "It arrived damaged",
  "The food was cold",
  "The screen keeps freezing",
  "They refused to help",
];
const samples = reviews.map((text, i) => ({
  text,
  label: i < 10 ? "positive" : "negative",
}));
const example = (task: StudioTask) =>
  samples
    .map(({ text, label }) =>
      JSON.stringify(
        task === "text-generation"
          ? {
              prompt:
                "Classify this review as positive or negative. Reply with the label only. " +
                text,
              completion: label,
            }
          : { text, label },
      ),
    )
    .join("\n");
const icon = { size: 18, strokeWidth: 1.5 };
const tabs = [
  ["train", "Fine-tune", SlidersHorizontal],
  ["compare", "Compare", GitCompare],
  ["inspect", "Inspect", ScanSearch],
] as const;

export default function LabView() {
  const projectId = useStudio((s) => s.projectId);
  const [error, setError] = useState("");
  const {
    draft: d,
    update,
    data,
    setData,
    ready,
  } = useLabDraft(projectId, setError);
  const { task, model, selected, tab } = d;
  const { runs, detail, refresh, more, loadMore } = useLabRuns(
    projectId,
    selected,
    setError,
  );
  const [models, setModels] = useState<DownloadedModel[]>([]);
  const storagePath = useAppStore((s) => s.settings.modelStoragePath);
  const [starting, setStarting] = useState(false);
  const inferenceJob = useAppStore((s) => s.activeJobId);
  const labJob = useAppStore((s) => s.labJobLabel);
  const form = useRef<HTMLFormElement>(null);
  const results = useRef<HTMLElement>(null);
  const alert = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (error) alert.current?.scrollIntoView({ block: "nearest" });
  }, [error]);
  const classification = task !== "text-generation";
  const active = runs.find((r) => r.status === "running");
  const busy = Boolean(starting || active || inferenceJob || labJob);
  const trainRuns = runs.filter(
    (r) => r.action === "train" && (r.task || "text-generation") === task,
  );
  const trained = trainRuns.filter((r) => r.status === "completed");
  const training = d.training || trained[0]?.id || "";
  const source = trained.find((r) => r.id === training);
  const backend =
    classification || tab === "inspect"
      ? "torch"
      : tab === "compare" && source
        ? source.backend
        : d.backend;
  const chosen = runs.find((r) => r.id === selected);
  const result = detail?.result;
  const counts = result?.counts ?? detail?.manifest?.split_counts;
  const splitId = result?.split_id ?? detail?.manifest?.split_id;
  const rowCount = useMemo(
    () => data.split("\n").filter((line) => line.trim()).length,
    [data],
  );
  const trainedId =
    chosen?.action === "train"
      ? chosen.id
      : chosen?.sourceId || result?.training_run?.split(/[\\/]/).pop();
  const batch = backend === "torch" ? d.batchSize : 1;

  useEffect(() => {
    if (!native) return;
    let live = true;
    void listDownloadedModels(storagePath)
      .then((rows) => {
        if (live) setModels(rows);
      })
      .catch((e) => {
        if (live) setError(String(e));
      });
    return () => {
      live = false;
    };
  }, [storagePath]);
  useEffect(() => {
    results.current?.scrollTo(0, 0);
  }, [selected]);
  function switchTab(next: string) {
    setError("");
    update({ tab: next });
    form.current?.scrollIntoView({ block: "nearest" });
  }
  const settings = {
    training_method: d.trainingMethod,
    steps: d.steps,
    max_length: d.length,
    rank: d.rank,
    layers: 4,
    learning_rate: d.rate,
    seed: d.seed,
    split_seed: d.splitSeed,
    batch_size: batch,
    device: backend === "torch" ? d.device : "auto",
    eval_every: d.evalEvery,
    validation_limit: d.validationLimit,
    ...d.checks,
  };
  async function start(action: string) {
    if (busy || !native) return;
    if (action === "evaluate" && !form.current?.reportValidity()) return;
    setError("");
    setStarting(true);
    try {
      const config = {
        action,
        task,
        backend:
          action === "evaluate" && !source
            ? (await invoke<Detail>("lab_run_detail", { id: training })).status
                .backend
            : backend,
        project_id: projectId,
        name: d.name.trim(),
        python_path: d.python,
        ...(action === "train"
          ? {
              ...settings,
              model_path: model.trim(),
              dataset: data,
              resume_id: classification ? null : d.resume || null,
            }
          : {}),
        ...(action === "validate"
          ? { dataset: data, split_seed: d.splitSeed, seed: d.seed }
          : {}),
        ...(action === "evaluate"
          ? { run_id: training, max_tokens: d.maxTokens, device: d.device }
          : {}),
        ...(action === "inspect" || action === "fit_lens"
          ? {
              model_path: model.trim(),
              inspection_run_id: d.inspectionRun || null,
              prompt: d.prompt,
              lens_path: action === "inspect" ? d.lens || null : null,
              calibration: action === "fit_lens" ? d.calibration : "",
            }
          : {}),
      };
      const id = await invoke<string>("lab_start", { config });
      update({ selected: id });
      refresh();
      results.current?.scrollIntoView({ block: "nearest" });
    } catch (e) {
      setError(String(e));
    } finally {
      setStarting(false);
    }
  }
  async function choose(
    kind: "images" | "model" | "dataset" | "lens" | "python",
  ) {
    try {
      const path = await open({
        directory: kind === "images" || kind === "model",
        multiple: false,
        title: "Choose " + kind,
      });
      if (typeof path !== "string") return;
      if (kind === "images" || kind === "dataset") {
        setData(
          await invoke<string>(
            kind === "images" ? "lab_import_image_folder" : "lab_read_dataset",
            { path },
          ),
        );
      } else if (kind === "model")
        update({ model: path, resume: "", inspectionRun: "", lens: "" });
      else update({ [kind]: path });
    } catch (e) {
      setError(String(e));
    }
  }
  async function reuse(id: string, prompt?: string) {
    try {
      const saved =
        detail?.status.id === id
          ? detail
          : await invoke<Detail>("lab_run_detail", { id });
      const run = saved.status;
      const path = saved.manifest?.model?.path;
      if (!path || run.status !== "completed" || run.action !== "train")
        throw new Error("Select a completed training run with a saved model.");
      const handoff = {
        task: (run.task || "text-generation") as StudioTask,
        backend: run.backend,
        model: path,
        runId: id,
      };
      if (prompt === undefined) openStudio("arena", handoff);
      else {
        openStudio("lab", { ...handoff, tab: "inspect", prompt });
        form.current?.scrollIntoView({ block: "start" });
      }
    } catch (e) {
      setError(String(e));
    }
  }
  return (
    <div className="lab-view hb-lab">
      <header className="lab-title">
        <h1>
          <Activity {...icon} />
          Model Lab
        </h1>
        <nav className="lab-tabs" aria-label="Lab workflow">
          {tabs.map(([key, title, Icon]) => (
            <button
              key={key}
              aria-current={tab === key ? "page" : undefined}
              onClick={() => {
                if (key === "inspect" && classification)
                  update({
                    task: "text-generation",
                    inspectionRun: "",
                    model: "",
                    resume: "",
                    training: "",
                    checks: {},
                  });
                switchTab(key);
              }}
            >
              <Icon {...icon} />
              {title}
            </button>
          ))}
        </nav>
        <button className="lab-link" onClick={() => openStudio("experiments")}>
          Experiments <ArrowRight {...icon} />
        </button>
      </header>
      {!native && (
        <p className="lab-notice">
          Preview mode · Open the desktop app to load model folders, save drafts
          and run training.
        </p>
      )}
      {starting && !active && <p role="status">Starting Lab job…</p>}
      {busy && !starting && !active && (
        <p role="status">Waiting for the active workspace job to finish.</p>
      )}
      {error && (
        <div ref={alert} role="alert" className="lab-error">
          {error} <button onClick={() => setError("")}>Dismiss</button>
        </div>
      )}
      <div className="lab-layout">
        <form
          ref={form}
          className="lab-card"
          onSubmit={(e) => {
            e.preventDefault();
            if (tab === "train" && model.trim() && data.trim())
              void start("train");
          }}
        >
          <fieldset disabled={busy}>
            {tab !== "inspect" && (
              <label>
                Training task
                <select
                  value={task}
                  onChange={(e) => {
                    const next = e.target.value as StudioTask;
                    update({
                      task: next,
                      training: "",
                      resume: "",
                      selected: "",
                      inspectionRun: "",
                      model: "",
                      checks: {},
                    });
                    setError("");
                  }}
                >
                  <option value="text-generation">
                    Text generation · LoRA
                  </option>
                  <option value="text-classification">
                    Text classification
                  </option>
                  <option value="image-classification">
                    Image classification
                  </option>
                </select>
              </label>
            )}
            {tab !== "compare" && (
              <>
                <div className="lab-section-title">
                  <h2>{tab === "train" ? "Base model" : "Language model"}</h2>
                  <button
                    type="button"
                    className="lab-link"
                    onClick={() => openStudio("browse", { task })}
                  >
                    Find a model <ArrowRight {...icon} />
                  </button>
                </div>
                {models.length > 0 && (
                  <label>
                    Downloaded models
                    <select
                      value={
                        models.some((m) => m.storagePath === model) ? model : ""
                      }
                      onChange={(e) =>
                        update({
                          model: e.target.value,
                          resume: "",
                          inspectionRun: "",
                          lens: "",
                        })
                      }
                    >
                      <option value="">Choose a prepared model</option>
                      {models.map((m) => {
                        const gguf = /gguf/i.test(m.id);
                        const mismatch =
                          Boolean(m.pipeline_tag) && task !== m.pipeline_tag;
                        return (
                          <option
                            key={m.id}
                            value={m.storagePath}
                            disabled={gguf}
                          >
                            {m.id}
                            {gguf
                              ? " · GGUF inference only"
                              : mismatch
                                ? " · check " +
                                  m.pipeline_tag +
                                  " compatibility"
                                : ""}
                          </option>
                        );
                      })}
                    </select>
                  </label>
                )}
                <div className="lab-input-row">
                  <input
                    value={model}
                    aria-label="Local model folder"
                    onChange={(e) =>
                      update({
                        model: e.target.value,
                        lens: "",
                        inspectionRun: "",
                        resume: "",
                      })
                    }
                    placeholder="Local model folder"
                  />
                  <Button
                    icon={<FolderOpen {...icon} />}
                    onClick={() => void choose("model")}
                    disabled={!native}
                  >
                    Browse
                  </Button>
                </div>
                <div className="lab-input-row">
                  <select
                    value={backend}
                    aria-label="Runtime"
                    disabled={classification || tab === "inspect"}
                    onChange={(e) =>
                      update({ backend: e.target.value, resume: "" })
                    }
                  >
                    <option value="torch">PyTorch · Transformers</option>
                    <option value="mlx">MLX · Apple Silicon</option>
                  </select>
                  <Button
                    disabled={!native || !!d.python}
                    onClick={() => void start("setup")}
                  >
                    Set up runtime
                  </Button>
                </div>
                <p className="lab-muted">
                  {backend === "mlx"
                    ? "Use an MLX checkpoint, including quantized MLX."
                    : "Choose a compatible Transformers checkpoint with Safetensors weights."}{" "}
                  GGUF is inference only.
                </p>
              </>
            )}

            {tab === "train" && (
              <>
                <div className="lab-section-title">
                  <h2>Training data</h2>
                  <button
                    type="button"
                    className="lab-link"
                    disabled={!ready}
                    onClick={() =>
                      openStudio("datasets", {
                        task,
                        ...(data ? { dataset: data } : {}),
                      })
                    }
                  >
                    <Database {...icon} />
                    Dataset Studio
                  </button>
                </div>
                <p className="lab-muted">
                  {classification
                    ? "Provide six or more distinct examples per class."
                    : "Provide at least six JSONL pairs or conversations ending with an assistant answer."}
                </p>
                <textarea
                  aria-label="Training dataset"
                  disabled={!ready}
                  className="lab-dataset"
                  value={data}
                  onChange={(e) => setData(e.target.value)}
                  placeholder={
                    !ready
                      ? "Loading draft…"
                      : task === "image-classification"
                        ? '{"image":"/path/to/cat.png","label":"cat"}'
                        : classification
                          ? '{"text":"Great service","label":"positive"}'
                          : '{"prompt":"Question","completion":"Answer"}'
                  }
                />
                <div className="lab-actions">
                  <Button
                    disabled={!native || !ready}
                    icon={<Upload {...icon} />}
                    onClick={() => void choose("dataset")}
                  >
                    JSONL
                  </Button>
                  {task === "image-classification" ? (
                    <Button
                      disabled={!native || !ready}
                      onClick={() => void choose("images")}
                    >
                      Class folders
                    </Button>
                  ) : (
                    !data && (
                      <Button
                        disabled={!ready}
                        onClick={() => setData(example(task))}
                      >
                        Load sample reviews
                      </Button>
                    )
                  )}
                  {data && (
                    <span className="lab-muted">
                      {rowCount.toLocaleString()} rows
                    </span>
                  )}
                </div>
                <TrainingSettings
                  draft={d}
                  update={update}
                  resumable={trainRuns.filter(
                    (r) =>
                      r.checkpointAvailable &&
                      r.status !== "running" &&
                      r.backend === backend,
                  )}
                />
                <label>
                  Run name
                  <input
                    maxLength={80}
                    value={d.name}
                    onChange={(e) => update({ name: e.target.value })}
                    placeholder="Optional · e.g. Support ticket labels"
                  />
                </label>
                <div className="lab-actions">
                  <Button
                    icon={<FileCheck2 {...icon} />}
                    disabled={!native || !data.trim()}
                    onClick={() => void start("validate")}
                  >
                    Validate split
                  </Button>
                  <Button
                    type="submit"
                    variant="primary"
                    icon={<Play {...icon} />}
                    disabled={!native || !model.trim() || !data.trim()}
                  >
                    {classification ? "Train classifier" : "Train adapter"}
                  </Button>
                </div>
                {backend === "torch" && task !== "image-classification" && (
                  <button
                    type="button"
                    className="lab-link"
                    disabled={!data.trim() || (!classification && !!d.resume)}
                    onClick={() =>
                      openStudio("portable", {
                        config: {
                          ...settings,
                          action: "train",
                          dataset: data,
                          task,
                          backend: "torch",
                          device: "auto",
                        },
                      })
                    }
                  >
                    Export GPU job <ArrowRight {...icon} />
                  </button>
                )}
                {!classification && (
                  <button
                    type="button"
                    className="lab-link"
                    onClick={() => openStudio("preferences", { model, task })}
                  >
                    Preference training <ArrowRight {...icon} />
                  </button>
                )}
              </>
            )}
            {tab === "compare" && (
              <>
                <h2>
                  {classification
                    ? "Before and after training"
                    : "Original and adapter"}
                </h2>
                <p>
                  Evaluate both versions on the same held-out test set. The run
                  supplies its own model, settings and runtime.
                </p>
                <label>
                  Completed training run
                  <select
                    value={training}
                    onChange={(e) => update({ training: e.target.value })}
                  >
                    {!training && (
                      <option value="">No training runs in this list</option>
                    )}
                    {training && !source && (
                      <option value={training}>
                        Saved training run · {training}
                      </option>
                    )}
                    {trained.map((r) => (
                      <option key={r.id} value={r.id}>
                        {runLabel(r)}
                      </option>
                    ))}
                  </select>
                </label>
                {!classification && (
                  <label>
                    Maximum generated tokens
                    <input
                      type="number"
                      min={1}
                      max={256}
                      value={d.maxTokens}
                      onChange={(e) =>
                        update({ maxTokens: Number(e.target.value) })
                      }
                    />
                  </label>
                )}
                <Button
                  icon={<GitCompare {...icon} />}
                  variant="primary"
                  disabled={!native || !training}
                  onClick={() => void start("evaluate")}
                >
                  Evaluate test set
                </Button>
                <p className="lab-muted">
                  {classification
                    ? "The baseline uses the same new classifier head before training. Compare per-class errors alongside accuracy."
                    : "Exact matching suits short, constrained answers. Review individual outputs for open-ended questions."}
                </p>
                <button
                  type="button"
                  className="lab-link"
                  onClick={() => openStudio("arena", { task })}
                >
                  Compare other models in Arena <ArrowRight {...icon} />
                </button>
              </>
            )}
            {tab === "inspect" && (
              <>
                <h2>Inside the model</h2>
                <p>
                  Explore token associations in sampled layers of a supported
                  language decoder. Scores are exploratory.
                </p>
                <label>
                  Adapter readouts
                  <select
                    value={d.inspectionRun}
                    onChange={(e) => update({ inspectionRun: e.target.value })}
                  >
                    <option value="">Original model only</option>
                    {d.inspectionRun &&
                      !trained.some((r) => r.id === d.inspectionRun) && (
                        <option value={d.inspectionRun}>
                          Adapter · {d.inspectionRun}
                        </option>
                      )}
                    {trained
                      .filter((r) => r.backend === "torch")
                      .map((r) => (
                        <option key={r.id} value={r.id}>
                          {runLabel(r)}
                        </option>
                      ))}
                  </select>
                </label>
                <label>
                  Prompt · up to 64 tokens
                  <textarea
                    value={d.prompt}
                    onChange={(e) => update({ prompt: e.target.value })}
                  />
                </label>
                <label>Optional matching J-lens</label>
                <div className="lab-input-row">
                  <input
                    aria-label="Matching J-lens"
                    value={d.lens}
                    onChange={(e) => update({ lens: e.target.value })}
                    placeholder="lens.pt and its manifest"
                  />
                  <Button
                    disabled={!native}
                    onClick={() => void choose("lens")}
                  >
                    Browse
                  </Button>
                </div>
                <Button
                  variant="primary"
                  icon={<ScanSearch {...icon} />}
                  disabled={!native || !model.trim() || !d.prompt.trim()}
                  onClick={() => void start("inspect")}
                >
                  Inspect prompt
                </Button>
                <details>
                  <summary>Fit a J-lens</summary>
                  <p>
                    Fit two layers to this checkpoint. This requires backward
                    passes and can take a while. Check the result with
                    independent prompts.
                  </p>
                  <label>
                    Calibration prompts · one per line
                    <textarea
                      value={d.calibration}
                      onChange={(e) => update({ calibration: e.target.value })}
                      placeholder="2–100 short, varied prompts"
                    />
                  </label>
                  <Button
                    disabled={
                      !native ||
                      !model.trim() ||
                      !d.prompt.trim() ||
                      !d.calibration.trim()
                    }
                    onClick={() => void start("fit_lens")}
                  >
                    Fit lens & inspect
                  </Button>
                </details>
                <button
                  type="button"
                  className="lab-link"
                  onClick={() =>
                    openStudio("explore", {
                      model,
                      prompt: d.prompt,
                      task: "text-generation",
                    })
                  }
                >
                  Explore activations <ArrowRight {...icon} />
                </button>
              </>
            )}
            <details>
              <summary>
                Python environment{d.python ? " · override active" : ""}
              </summary>
              <p className="lab-muted">
                Leave blank to use the isolated Lab environment. An existing
                Python executable needs the selected runtime installed.
              </p>
              <div className="lab-input-row">
                <input
                  aria-label="Existing Python executable"
                  value={d.python}
                  onChange={(e) => update({ python: e.target.value })}
                  placeholder="Python executable"
                />
                <Button
                  disabled={!native}
                  onClick={() => void choose("python")}
                >
                  Browse
                </Button>
              </div>
            </details>
          </fieldset>
        </form>
        <section
          ref={results}
          className="lab-results"
          aria-label="Runs and results"
        >
          <div className="lab-card">
            <div className="lab-section-title">
              <h2>
                <ChartNoAxesCombined {...icon} />
                Runs & results
              </h2>
              {active && (
                <Button
                  variant="danger"
                  icon={<Square {...icon} />}
                  onClick={() =>
                    void invoke("lab_cancel", { id: active.id }).catch((e) =>
                      setError(String(e)),
                    )
                  }
                >
                  Stop {active?.action || "job"}
                </Button>
              )}
            </div>
            {active && active.id !== selected && (
              <button
                className="lab-link"
                onClick={() => update({ selected: active.id })}
              >
                Show active run <ArrowRight {...icon} />
              </button>
            )}
            {!!runs.length && (
              <label>
                Saved run
                <select
                  value={selected}
                  onChange={(e) => update({ selected: e.target.value })}
                >
                  <option value="">Choose a run</option>
                  {selected && !chosen && (
                    <option value={selected}>Loading run…</option>
                  )}
                  {runs.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.action} · {r.status} · {runLabel(r)}
                    </option>
                  ))}
                </select>
              </label>
            )}
            {more && (
              <button className="lab-link" onClick={loadMore}>
                Load older runs
              </button>
            )}
            {!selected && (
              <div className="lab-empty">
                <h3>
                  {tab === "train"
                    ? "Before training"
                    : tab === "compare"
                      ? "Review your changes"
                      : "Trace a prompt"}
                </h3>
                {tab === "train" ? (
                  <>
                    <ol className="lab-plan">
                      <li>
                        <strong>
                          {model
                            ? "Model chosen"
                            : "Choose a compatible checkpoint"}
                        </strong>
                        <span>
                          {model || "Use a local folder or a downloaded model."}
                        </span>
                      </li>
                      <li>
                        <strong>
                          {rowCount
                            ? rowCount.toLocaleString() + " rows loaded"
                            : "Prepare your examples"}
                        </strong>
                        <span>
                          Validate duplicates, labels and held-out split sizes.
                        </span>
                      </li>
                      <li>
                        <strong>
                          {d.steps.toLocaleString()} steps · batch {batch}
                        </strong>
                        <span>
                          {backend === "mlx" ? "MLX" : "PyTorch"} · validation
                          every {d.evalEvery} steps · split seed {d.splitSeed}
                        </span>
                      </li>
                    </ol>
                    <p>
                      Training and validation loss appear here as the run
                      progresses. Reserve the test set for a final comparison.
                    </p>
                  </>
                ) : (
                  <p>
                    {tab === "compare"
                      ? "Choose a completed run to compare outputs, filter regressions and inspect individual examples."
                      : "Select a model and inspect a short input. Choose a token and layer to see its top vocabulary scores."}
                  </p>
                )}
              </div>
            )}
            {chosen && (
              <p role="status">
                <span className="lab-badge">{chosen.status}</span>{" "}
                {chosen.action} · {chosen.backend} · {chosen.task}
              </p>
            )}
            {selected && !detail && !error && <p role="status">Loading run…</p>}
            {detail?.error && (
              <p role="alert" className="lab-error">
                {detail.error.message}
              </p>
            )}
            {detail && chosen?.action === "train" && (
              <TrainingChart detail={detail} />
            )}
            {result?.message && <p>{result.message}</p>}
            {chosen?.action === "train" && chosen.status === "completed" && (
              <div className="lab-actions">
                <Button
                  icon={<GitCompare {...icon} />}
                  onClick={() => {
                    update({
                      task: (chosen.task || "text-generation") as StudioTask,
                      training: chosen.id,
                      tab: "compare",
                    });
                    form.current?.scrollIntoView({ block: "start" });
                  }}
                >
                  Compare this run
                </Button>
                <Button
                  icon={<Play {...icon} />}
                  onClick={() => void reuse(chosen.id)}
                >
                  Try in Arena
                </Button>
              </div>
            )}
            {counts && (
              <>
                <div className="lab-score-grid">
                  {Object.entries(counts).map(([k, n]) => (
                    <div key={k}>
                      <strong>{n}</strong>
                      <span>{k} examples</span>
                    </div>
                  ))}
                </div>
                {counts.test < 20 && (
                  <p className="lab-notice">
                    Test set size · {counts.test}. Use this split for a pipeline
                    check.
                  </p>
                )}
              </>
            )}
            {splitId && (
              <p className="lab-muted" title={splitId}>
                Split · {splitId.slice(0, 12)}
              </p>
            )}
            {result?.preview && (
              <details open>
                <summary>Training preview</summary>
                <pre>{JSON.stringify(result.preview, null, 2)}</pre>
              </details>
            )}
            {result?.scores && chosen?.action === "evaluate" && (
              <>
                {trainedId && (
                  <button
                    className="lab-link"
                    onClick={() => void reuse(trainedId)}
                  >
                    Try new inputs in Arena <ArrowRight {...icon} />
                  </button>
                )}
                <EvaluationPanel
                  key={selected}
                  result={result}
                  inspect={
                    trainedId && chosen.backend === "torch"
                      ? (prompt) => void reuse(trainedId, prompt)
                      : undefined
                  }
                />
              </>
            )}
            {result?.views && chosen?.action !== "explore" && (
              <LensReadout
                key={selected}
                result={result}
                useLens={(lens) =>
                  update({
                    lens,
                    tab: "inspect",
                    model: result.model?.path || model,
                    task: "text-generation",
                    prompt: result.prompt || d.prompt,
                  })
                }
              />
            )}
            {detail && (
              <>
                <details>
                  <summary>Progress & diagnostics</summary>
                  <pre>{detail.log || "No log output yet."}</pre>
                </details>
                <Button
                  icon={<FolderOpen {...icon} />}
                  onClick={() =>
                    void revealItemInDir(detail.path).catch((e) =>
                      setError(String(e)),
                    )
                  }
                >
                  Show run folder
                </Button>
              </>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
