import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  parameters,
  startingGrid,
  parseRecipe,
  plan,
  recipe,
  recommendation,
  type Run,
} from '../src/components/experiments/recipe';
import { startSweep, useSweep } from '../src/components/experiments/sweep';

const baseline: Run = {
  id: '1-1',
  status: 'completed',
  action: 'train',
  task: 'text-generation',
  backend: 'torch',
  bytes: 2 ** 30,
  splitId: 'stable',
  sweepId: 'first',
  bestValLoss: 0.2,
};
const grid = {
  rates: '0.0001, 0.0002, 0.0001',
  ranks: '4,8',
  batches: '1, 2',
  steps: 20,
  trials: 6,
  minutes: 20,
  gib: 3,
};
test('portable recipes keep provenance, omit local paths and never import executable settings', () => {
  const key = 'a'.repeat(64);
  const value = recipe({
    model: { sha256: key },
    settings: {
      backend: 'torch',
      dataset: 'PRIVATE',
      model_path: 'PRIVATE',
      seed: 91,
    },
    split_id: key,
  });
  assert.ok(!JSON.stringify(value).includes('PRIVATE'));
  const imported = parseRecipe(
    JSON.stringify({
      ...value,
      settings: {
        ...value.settings,
        python_path: '/bin/example',
        action: 'setup',
      },
    }),
  );
  assert.equal(imported.model, key);
  assert.equal(imported.split, key);
  assert.equal(imported.settings.split_seed, 91);
  assert.equal('python_path' in imported.settings, false);
  assert.equal('action' in imported.settings, false);
  assert.throws(() => parseRecipe('{"settings":{}}'));
  assert.throws(() => parameters({ backend: 'torch', steps: 1.5 }));
  assert.throws(() =>
    parameters({ backend: 'mlx', task: 'text-classification' }),
  );
  assert.equal(
    parameters({ backend: 'torch', seed: 1, split_seed: 8 }).split_seed,
    8,
  );
});

test('sweep limits apply to unique, relevant combinations before dispatch', () => {
  const result = plan(grid, baseline);
  assert.equal(result.combinations, 8);
  assert.equal(result.trials.length, 3);
  assert.deepEqual(result.trials[0], {
    rank: 4,
    steps: 20,
    batch_size: 1,
    learning_rate: 0.0001,
  });
  assert.equal(plan({ ...grid, trials: 1 }, baseline).trials.length, 1);
  assert.equal(plan(grid, { ...baseline, backend: 'mlx' }).combinations, 4);
  assert.equal(
    plan(grid, { ...baseline, task: 'text-classification' }).trials[0].rank,
    undefined,
  );
  for (const change of [
    { trials: 100 },
    { minutes: 0 },
    { rates: '0' },
    { ranks: '1.5' },
    { gib: 0.5 },
    { batches: '1,' },
  ]) {
    assert.throws(() => plan({ ...grid, ...change }, baseline));
  }
});

test('rank validation only within completed sweeps sharing all split IDs', () => {
  const better = { ...baseline, bestValLoss: 0.1, id: '2-1' };
  assert.equal(recommendation([baseline, better]), better);
  for (const change of [
    { splitId: 'changed' },
    { status: 'failed' },
    { sweepId: 'other' },
    { bestValLoss: NaN },
    { fullValLoss: 0.2 },
  ]) {
    assert.equal(
      recommendation([baseline, { ...better, ...change }]),
      undefined,
    );
  }
  assert.equal(
    recommendation([
      { ...baseline, fullValLoss: 0.05 },
      { ...better, fullValLoss: 1 },
    ])?.id,
    baseline.id,
  );
});

test('sequential queue respects actual disk use, project and locked split', async () => {
  const global = globalThis as any;
  const prior = global.bridge;
  const launches: any[] = [];
  const settings = {
    backend: 'torch',
    task: 'text-generation',
    dataset: 'example',
    model_path: 'local',
    seed: 99,
    split_seed: 4,
  };
  global.bridge = async (cmd: string, args: any) => {
    if (cmd === 'lab_training_config') return settings;
    if (cmd === 'lab_start') {
      launches.push(args.config);
      return baseline.id;
    }
    if (cmd === 'lab_active') return null;
    if (cmd === 'lab_run_detail')
      return { status: { ...baseline, bytes: 2 ** 31 } };
    throw Error(cmd);
  };
  try {
    await startSweep(
      baseline,
      { split_id: 'stable' },
      plan(grid, baseline),
      'project',
    );
    assert.equal(launches.length, 1);
    assert.equal(launches[0].project_id, 'project');
    assert.equal(launches[0].split_seed, 4);
    assert.equal(launches[0].expected_split_id, 'stable');
    assert.match(useSweep.getState().message, /storage limit/);
    assert.ok(!useSweep.getState().active);
  } finally {
    global.bridge = prior;
  }
});

test('a cancellation arriving during launch targets only that trial and prevents further dispatches', async () => {
  const global = globalThis as any;
  const prior = global.bridge;
  const { stopSweep } = await import('../src/components/experiments/sweep');
  const ids: string[] = [];
  let count = 0;
  global.bridge = async (cmd: string, args: any) => {
    if (cmd === 'lab_training_config')
      return { backend: 'torch', dataset: 'example', model_path: 'local' };
    if (cmd === 'lab_start') {
      count++;
      await stopSweep();
      return '12-9';
    }
    if (cmd === 'lab_cancel') {
      ids.push(args.id);
      return;
    }
    if (cmd === 'lab_active') return null;
    if (cmd === 'lab_run_detail')
      return { status: { ...baseline, status: 'cancelled' } };
    throw Error(cmd);
  };
  try {
    await startSweep(baseline, {}, plan(grid, baseline), 'default');
    assert.equal(count, 1);
    assert.deepEqual(ids, ['12-9']);
    assert.ok(!useSweep.getState().active);
  } finally {
    global.bridge = prior;
  }
});

test('starter grid holds batch size and clips choices to runtime limits', () => {
  const grid = startingGrid({
    rank: 64,
    learning_rate: 0.01,
    batch_size: 3,
    steps: 5000,
  });
  assert.equal(grid.ranks, '64, 32');
  assert.equal(grid.rates, '0.01, 0.005');
  assert.equal(grid.batches, '3');
  assert.equal(grid.steps, 100);
  assert.equal(plan(grid, baseline).combinations, 4);
});

import {
  applyProposal,
  evidence,
  localPrompt,
  outcome,
  parseProposal,
  suggest,
} from '../src/components/experiments/proposals';

test('advisor detects diverging losses and builds an isolated, budget-preserving experiment', () => {
  const manifest = {
    settings: {
      learning_rate: 0.0002,
      rank: 4,
      batch_size: 3,
      dataset: 'PRIVATE',
      model_path: '/private/weights',
    },
    split_counts: { valid: 5 },
  };
  const stats = evidence(manifest, [
    { kind: 'metric', train_loss: 0.8 },
    { kind: 'metric', train_loss: 0.4 },
    { kind: 'validation', val_loss: 0.3 },
    { kind: 'validation', val_loss: 0.45 },
  ]);
  const proposal = suggest(stats);
  assert.match(proposal.hypothesis, /overfitting/);
  assert.deepEqual(proposal.rates, [0.0002, 0.0001, 0.00005]);
  const applied = applyProposal(grid, manifest, proposal);
  assert.deepEqual(applied, {
    ...grid,
    ranks: '4',
    batches: '3',
    rates: '0.0002, 0.0001, 0.00005',
  });
  assert.doesNotMatch(localPrompt(stats), /private|weights|dataset/i);
  assert.match(suggest(evidence(manifest, [])).hypothesis, /Too few/);
});
test('advisor rejects arbitrary output, clamps numeric rates and ignores model-supplied budgets', () => {
  const proposal = parseProposal(
    JSON.stringify({
      hypothesis: 'Check stability.',
      rates: [0.9, 0.0000000001],
      trials: 400,
      action: 'train',
    }),
    0.001,
  );
  assert.deepEqual(proposal.rates, [0.001, 0.004, 0.00025]);
  assert.equal(proposal.generatedSummary, true);
  assert.equal('trials' in proposal, false);
  assert.equal('action' in proposal, false);
  assert.equal(
    parseProposal('{"hypothesis":"hypothesis1","rates":[0.0002]}', 0.0001)
      .generatedSummary,
    true,
  );
  assert.match(
    parseProposal(
      '{"hypothesis":"Reduce the learning rate","rates":[0.0002]}',
      0.0001,
    ).hypothesis,
    /higher rates/,
  );
  assert.equal(
    parseProposal(
      '{"hypothesis":"Test a higher learning rate.","rates":[0.0002]}',
      0.0001,
    ).hypothesis,
    'Test a higher learning rate.',
  );
  for (const rates of [
    [],
    ['0.002'],
    [Infinity],
    [0],
    [-1],
    [0.001],
    [0.1, 0.2, 0.3, 0.4],
  ]) {
    assert.throws(() =>
      parseProposal(JSON.stringify({ hypothesis: 'Test.', rates }), 0.001),
    );
  }
  assert.throws(() => parseProposal('not json', 0.001));
});
test('reports changes relative to the actual first trial only when comparable', () => {
  const first = { ...baseline, name: 'Trial 1 · LR 0.0001', fullValLoss: 0.4 };
  const second = {
    ...baseline,
    id: '2-1',
    name: 'Trial 2 · LR 0.0002',
    fullValLoss: 0.3,
  };
  assert.match(outcome([second, first])!, /fell by 0.100/);
  assert.match(
    outcome([second, { ...first, fullValLoss: 0.2 }])!,
    /No loaded trial/,
  );
  assert.equal(
    outcome([second, { ...first, splitId: 'different' }]),
    undefined,
  );
  assert.equal(outcome([second, second]), undefined);
});
