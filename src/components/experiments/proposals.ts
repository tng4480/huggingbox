import {
  type Grid,
  type Manifest,
  type Run,
  recommendation,
  validationLoss,
} from './recipe';

export type LossMetric = {
  kind: string;
  train_loss?: number;
  val_loss?: number;
};
export type Proposal = {
  hypothesis: string;
  rates: number[];
  generatedSummary?: boolean;
};
const good = (n: unknown): n is number =>
  typeof n === 'number' && Number.isFinite(n) && n >= 0;

// Equal-size, non-overlapping windows reduce single-step noise. The validation
// stream can describe a selection sample, so keep it separate from final loss.
function trend(values: number[]) {
  if (values.length < 2) return undefined;
  const width = Math.min(5, Math.floor(values.length / 2));
  const average = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / width;
  return {
    start: average(values.slice(0, width)),
    end: average(values.slice(-width)),
    width,
  };
}

export function evidence(manifest: Manifest, events: LossMetric[]) {
  const train = trend(
    events
      .filter((m) => m.kind === 'metric')
      .map((m) => m.train_loss)
      .filter(good),
  );
  const validation = trend(
    events
      .filter((m) => m.kind === 'validation')
      .map((m) => m.val_loss)
      .filter(good),
  );
  const rate = manifest.settings?.learning_rate;
  const count = manifest.split_counts?.valid;
  return {
    train,
    validation,
    learningRate: good(rate) && rate > 0 ? rate : 0.0001,
    validationRows: good(count) ? count : undefined,
    finalLoss: good(manifest.full_val_loss)
      ? manifest.full_val_loss
      : undefined,
  };
}

export type Evidence = ReturnType<typeof evidence>;
function candidates(rate: number, choices: number[]) {
  const min = Math.max(1e-7, rate / 4),
    max = Math.min(0.01, rate * 4);
  const extra = choices.slice(0, 3).map((n) => Math.max(min, Math.min(max, n)));
  return [...new Set([rate, ...extra])];
}

export function suggest(stats: Evidence): Proposal {
  const { train, validation, learningRate: r } = stats;
  if (validation && validation.end > validation.start * 1.03 && r > 1e-7) {
    const explanation =
      train && train.end < train.start
        ? 'Training loss fell while validation loss rose. The model may be overfitting.'
        : 'Validation loss rose. Updates may be too large.';
    return {
      hypothesis:
        explanation +
        ' Test whether smaller learning rates reduce validation loss.',
      rates: candidates(r, [r / 2, r / 4]),
    };
  }
  if (
    validation &&
    validation.end >= validation.start * 0.97 &&
    validation.end <= validation.start * 1.03 &&
    r < 0.01
  ) {
    return {
      hypothesis:
        'Validation loss changed little. Test whether a higher learning rate improves it in the same number of steps.',
      rates: candidates(r, [r * 1.5, r * 2]),
    };
  }
  const observation = !validation
    ? 'Too few validation checks to infer a trend.'
    : validation.end < validation.start
      ? 'Validation loss declined.'
      : 'Validation loss increased near the rate limit.';
  return {
    hypothesis:
      observation +
      ' Test nearby rates against the original to check sensitivity.',
    rates: candidates(r, [r / 2, r * 2]),
  };
}

export function localPrompt(stats: Evidence) {
  const r = stats.learningRate;
  const options = candidates(r, [r / 2, r * 2, r * 0.75]).slice(1);
  return [
    'Choose one or two learning rates to test for lower validation loss.',
    'Return only a JSON object with a "hypothesis" string and a "rates" array of numbers.',
    'Briefly explain the observed loss trend in the hypothesis without quoting numbers. Keep other settings fixed.',
    'Choose rates from ' + JSON.stringify(options) + '.',
    'Aggregate loss statistics: ' + JSON.stringify(stats),
  ].join(' ');
}
export function parseProposal(output: string, rate: number): Proposal {
  let value;
  try {
    value = JSON.parse(
      output
        .trim()
        .replace(/^```(?:json)?\s*/i, '')
        .replace(/\s*```$/, ''),
    );
  } catch {
    throw Error(
      'The model did not return JSON. Try again or use the rule-based suggestion.',
    );
  }
  if (
    typeof value?.hypothesis !== 'string' ||
    !value.hypothesis.trim() ||
    value.hypothesis.length > 360 ||
    !Array.isArray(value.rates) ||
    value.rates.length < 1 ||
    value.rates.length > 3 ||
    !value.rates.every((n: unknown) => good(n) && n > 0)
  ) {
    throw Error('The model returned an invalid hypothesis or learning rate.');
  }
  const rates = candidates(rate, value.rates);
  if (rates.length < 2)
    throw Error('The model only proposed the original rate.');
  // Small local models sometimes emit placeholders or describe a higher
  // rate as a decrease. In those cases describe the actual bounded grid.
  const text = value.hypothesis.trim();
  const lower = rates.some((n) => n < rate),
    higher = rates.some((n) => n > rate);
  const adjusted = value.rates.some((n: number) => !rates.includes(n));
  if (
    text.split(/\s+/).length < 4 ||
    adjusted ||
    (!lower &&
      /(?:reduc|decreas|lower|smaller)\w* (?:the )?(?:learning )?rate/i.test(
        text,
      )) ||
    (!higher &&
      /(?:increas|rais|higher|larger)\w* (?:the )?(?:learning )?rate/i.test(
        text,
      ))
  ) {
    const direction =
      lower && higher
        ? 'higher or lower rates'
        : lower
          ? 'lower rates'
          : 'higher rates';
    return {
      hypothesis:
        'Test whether ' +
        direction +
        ' improve validation loss over the original rate at a fixed step count.',
      rates,
      generatedSummary: true,
    };
  }
  return { hypothesis: text, rates };
}

// Preserve all user budgets and vary one factor at a time.
export function applyProposal(
  grid: Grid,
  manifest: Manifest,
  proposal: Proposal,
): Grid {
  return {
    ...grid,
    rates: proposal.rates.join(', '),
    ranks: String(manifest.settings?.rank ?? 8),
    batches: String(manifest.settings?.batch_size ?? 1),
  };
}

export function outcome(runs: Run[]) {
  const winner = recommendation(runs);
  const first = runs.find((r) => r.name?.startsWith('Trial 1 ·'));
  if (!winner || !first) return;
  const delta = validationLoss(first)! - validationLoss(winner)!;
  return delta > 0
    ? `Validation loss fell by ${delta.toPrecision(3)} compared with trial 1. Check the selected model on held-out examples.`
    : 'No loaded trial reduced validation loss below trial 1. Keep the first configuration unless another is cheaper.';
}
