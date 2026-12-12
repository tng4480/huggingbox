import { useEffect, useCallback, useRef } from "react";
import { invoke } from "@tauri-apps/api/core";
import { useAppStore } from "../../stores/appStore";
import {
  takeHandoff,
  useStudio,
  type Handoff,
  type StudioTask,
} from "../../stores/studio";
import { native } from "./labTypes";

const defaults = {
  task: "text-generation" as StudioTask,
  trainingMethod: "head",
  tab: "train",
  model: "",
  name: "",
  backend:
    typeof navigator !== "undefined" && /mac/i.test(navigator.platform)
      ? "mlx"
      : "torch",
  steps: 100,
  length: 256,
  rank: 8,
  rate: 0.0001,
  seed: 42,
  splitSeed: 42,
  python: "",
  selected: "",
  training: "",
  inspectionRun: "",
  resume: "",
  prompt: "The currency of Japan is",
  lens: "",
  calibration: "",
  advanced: false,
  device: "auto",
  evalEvery: 10,
  validationLimit: 64,
  batchSize: 1,
  maxTokens: 64,
  checks: {} as Record<string, string>,
};
type Draft = typeof defaults & Record<string, unknown>;
const settings = {
  steps: "steps",
  length: "max_length",
  rank: "rank",
  rate: "learning_rate",
  seed: "seed",
  splitSeed: "split_seed",
  trainingMethod: "training_method",
  device: "device",
  batchSize: "batch_size",
  evalEvery: "eval_every",
  validationLimit: "validation_limit",
  maxTokens: "max_tokens",
  name: "name",
} as const;
export function readHandoff(payload: Handoff): Partial<Draft> {
  if (!Object.keys(payload).length) return {};
  if (Object.keys(payload).length === 1 && payload.tab === "train")
    return { tab: "train" };
  const config = payload.config || {};
  const task = payload.task || defaults.task;
  const tab = payload.tab || "train";
  const patch: Partial<Draft> = {
    task,
    tab,
    checks: {},
    selected: payload.runId || "",
    training:
      tab === "compare"
        ? typeof config.run_id === "string"
          ? config.run_id
          : payload.runId || ""
        : "",
    inspectionRun:
      tab === "inspect" && payload.prompt !== undefined
        ? payload.runId || ""
        : "",
    resume:
      typeof config.resume_id === "string" &&
      /^[0-9]+-[0-9]+$/.test(config.resume_id)
        ? config.resume_id
        : "",
    lens: "",
    python: "",
    backend:
      task !== "text-generation" || tab === "inspect"
        ? "torch"
        : payload.backend || defaults.backend,
  };
  if (payload.prompt !== undefined) patch.prompt = payload.prompt;
  if (payload.model !== undefined) patch.model = payload.model;
  if (payload.dataset !== undefined) {
    patch["dataset-" + task] = payload.dataset;
    patch.splitSeed = 42;
  }
  if (payload.config) {
    const safe: Record<string, unknown> = {};
    for (const [key, field] of Object.entries(settings)) {
      const fallback = defaults[key as keyof typeof settings];
      safe[key] =
        typeof config[field] === typeof fallback ? config[field] : fallback;
    }
    const checks = Object.fromEntries(
      Object.entries(config).filter(
        ([k, v]) =>
          [
            "expected_model_sha256",
            "expected_dataset_sha256",
            "expected_split_id",
          ].includes(k) &&
          typeof v === "string" &&
          v,
      ),
    );
    Object.assign(patch, safe, { advanced: true, checks });
  }
  return patch;
}

export function useLabDraft(projectId: string, onError: (s: string) => void) {
  const key = projectId === "default" ? "lab" : "lab:" + projectId;
  const current = useAppStore((s) => s.workspaceDrafts[key]);
  const draft = { ...defaults, ...current } as Draft;
  const update = useCallback(
    (patch: Partial<Draft>) =>
      useAppStore.getState().setWorkspaceDraft(key, patch),
    [key],
  );
  const incoming = useStudio((s) => s.incoming.lab);
  useEffect(() => {
    const payload = takeHandoff("lab");
    if (payload && Object.keys(payload).length) update(readHandoff(payload));
  }, [incoming, update]);
  const loaded = useRef<{ key: string; value: string } | null>(null);
  const task = draft.task;
  const dataKey = "dataset-" + task;
  const data = current?.[dataKey];
  const ready = typeof data === "string" || !native;
  useEffect(() => {
    if (!native || ready) return;
    let live = true;
    void invoke<string>("lab_dataset_draft", { text: null, task, projectId })
      .then((value) => {
        if (
          live &&
          useAppStore.getState().workspaceDrafts[key]?.[dataKey] === undefined
        ) {
          loaded.current = { key: key + "-" + dataKey, value };
          update({ [dataKey]: value });
        }
      })
      .catch((e) => {
        if (live) onError(String(e));
      });
    return () => {
      live = false;
    };
  }, [key, dataKey, task, projectId, ready, update, onError]);
  useEffect(() => {
    if (!native || typeof data !== "string") return;
    if (
      loaded.current?.key === key + "-" + dataKey &&
      loaded.current.value === data
    )
      return;
    loaded.current = null;
    const revision = Date.now();
    let saved = false;
    const save = () => {
      saved = true;
      void invoke("lab_dataset_draft", {
        text: data,
        task,
        projectId,
        revision,
      }).catch((e) => onError(String(e)));
    };
    const timer = setTimeout(save, 400);
    const flush = () => {
      if (!saved) {
        clearTimeout(timer);
        save();
      }
    };
    window.addEventListener("pagehide", flush);
    return () => {
      clearTimeout(timer);
      window.removeEventListener("pagehide", flush);
      // Flush an outstanding edit on task changes or when navigating away.
      if (
        !saved &&
        useAppStore.getState().workspaceDrafts[key]?.[dataKey] === data
      )
        save();
    };
  }, [data, key, dataKey, task, projectId, onError]);
  return {
    draft,
    update,
    data: typeof data === "string" ? data : "",
    ready,
    setData: (next: string) => update({ [dataKey]: next }),
  };
}
