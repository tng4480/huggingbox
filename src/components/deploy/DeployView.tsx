import { useEffect, useState } from "react";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { revealItemInDir } from "@tauri-apps/plugin-opener";
import { Copy, FolderOpen, Package, Play, Server, Square } from "lucide-react";
import { useWorkspaceDraft } from "../../hooks/useWorkspaceDraft";
import { listDownloadedModels } from "../../services/modelStorage";
import { useAppStore, type DownloadedModel } from "../../stores/appStore";
import { openStudio, takeHandoff, useStudio } from "../../stores/studio";
import Button from "../shared/Button";
import { runLabel, type Run } from "../lab/labTypes";
import "./deploy.css";

type Status = {
  active: boolean;
  info?: {
    event: "starting" | "stopping" | "ready" | "exported" | "failed";
    action: string;
    label: string;
    port: number;
    key: string;
    count?: number;
    message?: string;
    path: string;
    bytes: number;
  };
};
const desktop = isTauri();
const icon = { size: 18, strokeWidth: 1.5 };

export default function DeployView() {
  const projectId = useStudio((s) => s.projectId);
  const draft = "deploy:" + projectId;
  const storage = useAppStore((s) => s.settings.modelStoragePath);
  const [models, setModels] = useState<DownloadedModel[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);
  const [source, setSource] = useWorkspaceDraft(draft, "source", "");
  const [backend, setBackend] = useWorkspaceDraft(draft, "backend", "auto");
  const [port, setPort] = useWorkspaceDraft(draft, "port", "0");
  const [operation, setOperation] = useState("export");
  const [pending, setPending] = useState(false);
  const [status, setStatus] = useState<Status>({ active: false });
  const [error, setError] = useState("");
  const [copied, setCopied] = useState("");
  const [reload, setReload] = useState(0);
  const [showKey, setShowKey] = useState(false);

  useEffect(() => {
    const handoff = takeHandoff("deploy");
    if (handoff?.runId) setSource("run:" + handoff.runId);
    else if (handoff?.model) setSource(handoff.model);
    if (handoff?.backend) setBackend(handoff.backend);
    if (!desktop) return;
    let live = true;
    const fail = (e: unknown) => {
      if (live) setError(String(e));
    };
    void listDownloadedModels(storage)
      .then((data) => {
        if (!live) return;
        setModels(data);
        if (handoff?.modelId && !handoff.runId && !handoff.model) {
          setSource(
            data.find((m) => m.id === handoff.modelId)?.storagePath || "",
          );
        }
      })
      .catch(fail);
    void invoke<Run[]>("lab_runs", { limit: 500, projectId })
      .then(async (data) => {
        const selected = handoff?.runId;
        if (selected && !data.some((r) => r.id === selected)) {
          const detail = await invoke<{ status: Run }>("lab_run_detail", {
            id: selected,
          });
          if (detail.status) data.push(detail.status);
        }
        if (live)
          setRuns(
            data.filter(
              (r) => ["train","preferences"].includes(r.action) && r.status === "completed",
            ),
          );
      })
      .catch(fail);
    return () => {
      live = false;
    };
  }, [storage, setSource, setBackend, projectId]);

  useEffect(() => {
    if (!desktop) return;
    let live = true;
    let timer: number | undefined;
    async function refresh() {
      try {
        const next = await invoke<Status>("deploy_status");
        if (!live) return;
        setStatus(next);
        if (next.active)
          timer = window.setTimeout(
            refresh,
            next.info?.event === "ready" ? 2500 : 700,
          );
      } catch (e) {
        if (live) setError(String(e));
      }
    }
    void refresh();
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, [reload]);

  const run = runs.find((r) => source === "run:" + r.id);
  const model = models.find((m) => m.storagePath === source);
  const adapter = run && (run.task || "text-generation") === "text-generation";
  const ready = status.info?.event === "ready";
  const busy = pending || status.active;
  const selected = source && (!source.startsWith("run:") || run);
  const disabled = !selected || busy || !desktop;
  const info = status.info;
  const url =
    "http://127.0.0.1:" +
    (ready ? info?.port : Number(port) || "<port>") +
    "/v1";
  const example = [
    "import os",
    "from openai import OpenAI",
    "",
    "client = OpenAI(",
    '    base_url="' + url + '",',
    '    api_key=os.environ["HUGGINGBOX_KEY"],',
    ")",
    "reply = client.chat.completions.create(",
    '    model="huggingbox-local",',
    '    messages=[{"role": "user", "content": "Hello!"}],',
    "    max_tokens=64,",
    ")",
    "print(reply.choices[0].message.content)",
  ].join("\n");

  function choose(value: string) {
    setOperation("export");
    setSource(value);
    setBackend("auto");
    setError("");
  }
  async function browse() {
    try {
      const directory = await open({ directory: true, multiple: false });
      if (directory) choose(directory);
    } catch (e) {
      setError(String(e));
    }
  }
  async function copy(value: string, name: string) {
    try {
      await navigator.clipboard.writeText(value);
      setCopied(name);
    } catch {
      setError(
        "Clipboard access unavailable. Select and copy the text manually.",
      );
    }
  }
  async function submit(action: string) {
    setPending(true);
    setCopied("");
    setShowKey(false);
    setError("");
    try {
      if (
        action === "serve" &&
        Number(port) !== 0 &&
        (!Number.isInteger(Number(port)) ||
          Number(port) < 1024 ||
          Number(port) > 65535)
      ) {
        setError(
          "Enter port 0 for automatic selection, or an integer from 1024 to 65535.",
        );
        return;
      }
      if (action === "stop") {
        await invoke("deploy_stop");
      } else {
        const destination =
          action !== "serve"
            ? await open({
                directory: true,
                multiple: false,
                title: "Choose an export destination",
              })
            : undefined;
        if (action !== "serve" && !destination) return;
        const { settings, workspaceDrafts } = useAppStore.getState();
        const environmentId =
          model && (workspaceDrafts[model.id]?.environmentId || model.id);
        await invoke("deploy_start", {
          config: {
            action,
            destination,
            port: Number(port),
            runId: run?.id,
            modelPath: run ? "" : source,
            backend: run?.backend || backend,
            label: run ? runLabel(run) : model?.id || source,
            environmentId,
            envStoragePath: settings.envStoragePath,
          },
        });
      }
      setStatus(await invoke<Status>("deploy_status"));
    } catch (e) {
      setError(String(e));
    } finally {
      setPending(false);
      setReload((r) => r + 1);
    }
  }

  return (
    <div className="hb-deploy">
      <header>
        <div>
          <h1>Deploy</h1>
          <p>
            Use a model from another app on this computer or export its weights.
          </p>
        </div>
        <span className="deploy-state" data-live={ready} role="status">
          {ready
            ? "Listening · " + (info?.count ?? 0) + " replies"
            : busy
              ? info?.event === "stopping"
                ? "Stopping…"
                : info?.action === "serve"
                  ? "Loading…"
                  : "Working…"
              : "Offline"}
        </span>
      </header>
      {!desktop && (
        <p className="deploy-message">
          Open the desktop app to access local model files and serve requests.
        </p>
      )}
      {(error || info?.message) && (
        <p role="alert" className="deploy-message">
          {error || info?.message}
        </p>
      )}
      <section className="deploy-source">
        <label>
          Model or training run
          <select
            disabled={busy}
            value={source}
            onChange={(e) => choose(e.target.value)}
          >
            <option value="">Select a downloaded model or completed run</option>
            {source && !run && !model && (
              <option value={source}>{source}</option>
            )}
            <optgroup label="Downloaded models">
              {models.map((m) => (
                <option key={m.id} value={m.storagePath}>
                  {m.id}
                </option>
              ))}
            </optgroup>
            <optgroup label="Completed training">
              {runs.map((r) => (
                <option key={r.id} value={"run:" + r.id}>
                  {runLabel(r)}
                </option>
              ))}
            </optgroup>
          </select>
        </label>
        <Button
          disabled={busy || !desktop}
          icon={<FolderOpen {...icon} />}
          onClick={() => void browse()}
        >
          Local folder
        </Button>
        <Button disabled={busy} onClick={() => openStudio("browse")}>
          Browse models
        </Button>
      </section>
      <div className="deploy-grid">
        <section>
          <h2>
            <Server {...icon} /> Local API
          </h2>
          {status.active && info?.action === "serve" && (
            <p className="deploy-current">{info.label}</p>
          )}
          <p>
            Text generation on 127.0.0.1 only. One model stays in memory and
            handles one request at a time. Stop it before starting another model
            job.
          </p>
          <div className="deploy-controls">
            <label>
              Runtime
              <select
                disabled={busy || !!run}
                value={run?.backend || backend}
                onChange={(e) => setBackend(e.target.value)}
              >
                <option value="auto">Automatic</option>
                <option value="torch">PyTorch</option>
                <option value="mlx">MLX</option>
                <option value="gguf">GGUF</option>
              </select>
            </label>
            <label>
              Port · 0 for automatic
              <input
                type="number"
                min="0"
                max="65535"
                step="1"
                value={port}
                disabled={busy}
                onChange={(e) => setPort(e.target.value)}
              />
            </label>
          </div>
          {status.active && info?.action === "serve" ? (
            <Button
              variant="danger"
              icon={<Square {...icon} />}
              disabled={pending}
              onClick={() => void submit("stop")}
            >
              Stop server
            </Button>
          ) : (
            <Button
              variant="primary"
              icon={<Play {...icon} />}
              disabled={disabled || (!!run && !adapter)}
              onClick={() => void submit("serve")}
            >
              Start server
            </Button>
          )}
          {run && !adapter && (
            <p>
              Classifiers can be exported below. Select a language model for
              chat.
            </p>
          )}
          {ready && info && (
            <>
              <code>{url}</code>
              <label>
                Session key
                <input
                  readOnly
                  type={showKey ? "text" : "password"}
                  value={info.key}
                />
              </label>
              <div className="deploy-buttons">
                <Button onClick={() => setShowKey(!showKey)}>
                  {showKey ? "Hide" : "Show"} key
                </Button>
                <Button
                  icon={<Copy {...icon} />}
                  onClick={() => void copy(info.key, "key")}
                >
                  {copied === "key" ? "Copied" : "Copy key"}
                </Button>
              </div>
            </>
          )}
        </section>
        <section>
          <h2>Connect with Python</h2>
          <p>
            Set HUGGINGBOX_KEY to this session’s key in your client environment.
            Supports GET /v1/models and non-streaming POST /v1/chat/completions.
          </p>
          <pre>{example}</pre>
          <Button
            icon={<Copy {...icon} />}
            disabled={!ready}
            onClick={() => void copy(example, "example")}
          >
            {copied === "example" ? "Copied" : "Copy example"}
          </Button>
        </section>
        <section className="deploy-export">
          <h2>
            <Package {...icon} /> Export weights
          </h2>
          <div className="deploy-controls">
            <label>
              Output format
              <select
                disabled={busy}
                value={operation}
                onChange={(e) => setOperation(e.target.value)}
              >
                <option value="export">
                  {adapter
                    ? "Adapter only · original model required"
                    : "Safetensors checkpoint"}
                </option>
                {adapter && (
                  <option value="merge">Merge adapter into model</option>
                )}
                {!run && (
                  <>
                    <option value="mlx4">MLX · 4-bit</option>
                    <option value="mlx8">MLX · 8-bit</option>
                  </>
                )}
              </select>
            </label>
            <Button
              variant="secondary"
              disabled={disabled}
              onClick={() => void submit(operation)}
            >
              Choose destination
            </Button>
          </div>
          <p>
            {operation.startsWith("mlx")
              ? "Requires Apple Silicon, the MLX Lab runtime and unquantized Transformers weights."
              : operation === "merge"
                ? "Creates a standalone model. Allow enough memory and disk for the full checkpoint."
                : adapter
                  ? "Exports just the adapter and configuration. Load with the original base model and tokenizer."
                  : "Copies supported safetensors weights, tokenizer and configuration files. Training data and run logs stay here."}{" "}
            Exports use a new folder. Keep the app open until complete.
          </p>
          {info?.event === "exported" && (
            <div className="deploy-message" role="status">
              Exported {(info.bytes / 1048576).toFixed(1)} MiB to {info.path}
              <Button
                onClick={() =>
                  void revealItemInDir(info.path).catch((e) =>
                    setError(String(e)),
                  )
                }
              >
                Reveal
              </Button>
              {["merge", "mlx4", "mlx8"].includes(info.action) && (
                <Button
                  disabled={busy}
                  onClick={() =>
                    openStudio("playground", {
                      model: info.path,
                      backend: info.action.startsWith("mlx") ? "mlx" : "auto",
                      task: "text-generation",
                    })
                  }
                >
                  Try in Playground
                </Button>
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
