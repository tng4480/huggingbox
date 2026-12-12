// Only these fields may cross machines. In particular, never import executable,
// checkpoint or data paths from a recipe.
const bounds = {
  steps: [1, 10000, 100],
  max_length: [32, 2048, 256],
  rank: [1, 64, 8],
  layers: [1, 32, 4],
  seed: [0, 2147483647, 42],
  split_seed: [0, 2147483647, 42],
  max_tokens: [1, 256, 64],
  batch_size: [1, 32, 1],
  eval_every: [1, 10000, 10],
  validation_limit: [1, 10000, 64],
  learning_rate: [1e-7, 0.01, 0.0001],
} as const;

type NumericKey = keyof typeof bounds;
type Task = 'text-generation' | 'text-classification' | 'image-classification';
type Params = Record<NumericKey, number> & {
  backend: 'torch' | 'mlx';
  task: Task;
  training_method: 'head' | 'full';
  device: 'auto' | 'cpu' | 'mps';
};
export type Config = Params & {
  dataset: string;
  model_path: string;
  resume_id?: string;
};
export type Run = {
  id: string;
  action: string;
  status: string;
  backend: string;
  task?: string;
  model?: string;
  name?: string;
  finishedAt?: number;
  bytes?: number;
  projectId?: string;
  sourceId?: string;
  sweepId?: string;
  splitId?: string;
  bestValLoss?: number;
  fullValLoss?: number;
};
export type Manifest = {
  settings?: Partial<Config>;
  model?: { sha256?: string };
  dataset_sha256?: string;
  split_id?: string;
  split_seed?: number;
  split_counts?: Record<string, number>;
  best_val_loss?: number;
  full_val_loss?: number;
  best_step?: number;
};
export type Detail = {
  manifest?: Manifest;
  status: Run;
  error?: { message: string };
  result?: { scores?: Record<string, number>; message?: string };
};
const format = 'huggingbox.training/1';

function numberField(key: NumericKey, value: unknown) {
  const [min, max] = bounds[key];
  if (
    typeof value !== 'number' ||
    !Number.isFinite(value) ||
    value < min ||
    value > max ||
    (key !== 'learning_rate' && !Number.isInteger(value))
  ) {
    throw Error(`${key.replace(/_/g, ' ')} must be between ${min} and ${max}.`);
  }
  return value;
}

export function parameters(input: Partial<Config>): Params {
  const {
    backend,
    task = 'text-generation',
    training_method = 'head',
    device = 'auto',
  } = input;
  if (backend !== 'torch' && backend !== 'mlx')
    throw Error('Choose a supported backend.');
  if (
    ![
      'text-generation',
      'text-classification',
      'image-classification',
    ].includes(task) ||
    (backend === 'mlx' && task !== 'text-generation')
  )
    throw Error('Unsupported task for this backend.');
  if (
    !['auto', 'cpu', 'mps'].includes(device) ||
    !['head', 'full'].includes(training_method)
  ) {
    throw Error('Unsupported device or training method.');
  }
  const result = { backend, task, device, training_method } as Params;
  for (const key of Object.keys(bounds) as NumericKey[]) {
    // v0.3 training used the training seed for splitting.
    const fallback = key === 'split_seed' ? (input.seed ?? 42) : bounds[key][2];
    result[key] = numberField(key, input[key] ?? fallback);
  }
  return result;
}

function hash(value: unknown) {
  return typeof value === 'string' && /^[a-f\d]{64}$/i.test(value)
    ? value.toLowerCase()
    : undefined;
}

export function recipe(manifest: Manifest) {
  if (!manifest.settings) throw Error('This run has no training settings.');
  return {
    format,
    settings: parameters({
      ...manifest.settings,
      split_seed: manifest.split_seed ?? manifest.settings.split_seed,
    }),
    model: hash(manifest.model?.sha256),
    dataset: hash(manifest.dataset_sha256),
    split: hash(manifest.split_id),
    validationLoss: manifest.full_val_loss ?? manifest.best_val_loss,
    bestStep: manifest.best_step,
    requiresCheckpoint: Boolean(manifest.settings.resume_id),
  };
}

export function parseRecipe(text: string) {
  const data = JSON.parse(text);
  if (data?.format !== format || !data.settings?.task)
    throw Error('Select a HuggingBox training recipe.');
  for (const key of ['model', 'dataset', 'split']) {
    if (key in data && !hash(data[key]))
      throw Error('Invalid recipe fingerprint.');
  }
  return {
    settings: parameters(data.settings),
    requiresCheckpoint: data.requiresCheckpoint === true,
    model: hash(data.model),
    dataset: hash(data.dataset),
    split: hash(data.split),
  };
}

export type Grid = {
  rates: string;
  ranks: string;
  batches: string;
  steps: number;
  trials: number;
  minutes: number;
  gib: number;
};

// Center the initial search around the selected training run rather than
// changing the optimization regime, sequence length and batch size together.
export function startingGrid(settings: Partial<Config>): Grid {
  const rate = settings.learning_rate ?? 0.0001;
  const candidates = [rate, rate / 2, rate * 2].filter(
    (n) => n >= 1e-7 && n <= 0.01,
  );
  const rank = settings.rank ?? 8;
  return {
    rates: candidates.map((n) => Number(n.toPrecision(8))).join(', '),
    ranks: [rank, rank <= 32 ? rank * 2 : Math.floor(rank / 2)].join(', '),
    batches: String(settings.batch_size ?? 1),
    steps: Math.min(100, settings.steps ?? 100),
    trials: 6,
    minutes: 30,
    gib: 5,
  };
}

function values(key: NumericKey, raw: string) {
  const entries = raw.split(',');
  if (entries.length > 12) throw Error('Use up to 12 choices per setting.');
  return [...new Set(entries.map((v) => numberField(key, Number(v.trim()))))];
}

export function plan(
  grid: Grid,
  origin: Pick<Run, 'task' | 'backend' | 'bytes'>,
) {
  const rates = values('learning_rate', grid.rates);
  const ranks =
    origin.task && origin.task !== 'text-generation'
      ? [undefined]
      : values('rank', grid.ranks);
  const batches =
    origin.backend === 'mlx' ? [undefined] : values('batch_size', grid.batches);
  const steps = numberField('steps', grid.steps);
  if (!Number.isInteger(grid.trials) || grid.trials < 1 || grid.trials > 24)
    throw Error('Choose 1–24 trials.');
  if (
    !Number.isInteger(grid.minutes) ||
    grid.minutes < 1 ||
    grid.minutes > 1440
  )
    throw Error('Choose 1–1440 minutes.');
  if (!Number.isFinite(grid.gib) || grid.gib <= 0 || grid.gib > 1024)
    throw Error('Choose a positive storage budget up to 1024 GiB.');
  if (!origin.bytes)
    throw Error(
      'Storage estimate unavailable for this run. Train a new baseline first.',
    );
  const all = batches.flatMap((batch_size) =>
    ranks.flatMap((rank) =>
      rates.map((learning_rate) => ({
        steps,
        learning_rate,
        ...(rank ? { rank } : {}),
        ...(batch_size ? { batch_size } : {}),
      })),
    ),
  );
  const maxBytes = grid.gib * 2 ** 30;
  const trials = all.slice(
    0,
    Math.min(grid.trials, Math.floor(maxBytes / origin.bytes)),
  );
  if (!trials.length) throw Error('The source run exceeds the storage budget.');
  return {
    trials,
    combinations: all.length,
    maxBytes,
    maxMs: grid.minutes * 60000,
    estimate: origin.bytes,
  };
}

// Never rank test-set outcomes or runs with different validation membership.
export const validationLoss = (r: Run) => r.fullValLoss ?? r.bestValLoss;
export function recommendation(runs: Run[]) {
  if (
    runs.length < 2 ||
    !runs[0].sweepId ||
    !runs[0].splitId ||
    runs.some(
      (r) =>
        r.status !== 'completed' ||
        !Number.isFinite(validationLoss(r)) ||
        (r.fullValLoss != null) !== (runs[0].fullValLoss != null) ||
        r.splitId !== runs[0].splitId ||
        r.sweepId !== runs[0].sweepId,
    )
  )
    return;
  return runs.reduce((best, r) =>
    validationLoss(r)! < validationLoss(best)! ? r : best,
  );
}
