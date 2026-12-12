export type Run = {
  id: string;
  action: string;
  backend: string;
  task?: string;
  status: string;
  checkpointAvailable?: boolean;
  path: string;
  sourceId?: string;
  name?: string;
  model?: string;
  projectId?: string;
};
export type Cell = {
  layer: number;
  position: number;
  top: { token: string; score: number }[];
};
export type EvaluationRow = {
  prompt: { role: string; content: string }[];
  expected: string;
  base: { text: string; seconds?: number };
  adapter: { text: string; seconds?: number };
};
export type Result = {
  counts?: Record<string, number>;
  preview?: unknown[];
  message?: string;
  scores?: Record<string, number>;
  metric?: string;
  task?: string;
  classification_metrics?: Record<
    string,
    {
      accuracy: number;
      macro_f1: number;
      labels: string[];
      confusion_matrix: number[][];
    }
  >;
  rows?: EvaluationRow[];
  tokens?: string[];
  views?: Record<string, Cell[]>;
  lens_path?: string;
  calibration_count?: number;
  meaning?: string;
  training_run?: string;
  split_id?: string;
  prompt?: string;
  model?: { path?: string };
};
export type Metric = {
  kind: string;
  iteration?: number;
  train_loss?: number;
  val_loss?: number;
  examples_per_second?: number;
  eta_seconds?: number;
  tokens_per_second?: number;
  peak_memory?: number;
  current_memory?: number;
  memory_source?: string;
  message?: string;
};
export type Detail = {
  result: Result | null;
  error: { message: string } | null;
  log: string;
  path: string;
  manifest?: {
    settings?: { steps?: number };
    model?: { path?: string };
    best_step?: number;
    device?: string;
    full_val_loss?: number;
    selection_count?: number;
    continuation?: string;
    best_val_loss?: number;
    split_counts?: Record<string, number>;
    split_id?: string;
  };
  status: Run;
  metrics: Metric[];
  metricsOffset: number;
};
export const runLabel = (r: Run) =>
  [
    r.name,
    r.model,
    r.backend,
    new Date(Number(r.id.split("-")[0])).toLocaleString(),
  ]
    .filter(Boolean)
    .join(" · ");
export const native =
  typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
