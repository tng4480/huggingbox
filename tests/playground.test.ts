import { test } from 'node:test';
import assert from 'node:assert/strict';
import { editSession, generate, getPlayground } from '../src/components/playground/jobs';
import { fromHandoff, historyFor, initial, teacherRows } from '../src/components/playground/session';

const models = [
  { modelPath: '/local/teacher', label: 'Base' },
  { modelPath: '', runId: '42', label: 'Student' },
];

test('Playground sessions use independent context for each variant, even after navigation', async () => {
  const id = 'playground-paired';
  editSession(id, { models, prompt: 'First question' });
  const started: string[] = [];
  await generate(id, async (config, onRow) => {
    const model = config.runId || config.modelPath;
    started.push(model);
    onRow?.({ index: 0, seconds: 0.1, output: model });
    return [];
  });
  assert.deepEqual(started, ['/local/teacher', '42']);
  const { turns } = getPlayground(id).session;
  assert.equal(historyFor(turns, models[0], 0)[1].content, '/local/teacher');
  assert.equal(historyFor(turns, models[1], 1)[1].content, '42');
  assert.deepEqual(historyFor(turns, models[1], 0), []);
  assert.equal(getPlayground('different-project').session.turns.length, 0);
});

test('Playground handoff preserves zero decoding values and excludes held-out prompts', () => {
  const value = fromHandoff(
    {
      task: 'text-generation',
      runId: 'run1',
      dataset:
        '{"prompt":"train","split":"train"}\n{"prompt":"validation","split":"valid"}\n{"prompt":"other","split":"test"}',
      config: { seed: 0, temperature: 0, system: 'Be brief.' },
    },
    initial,
  );
  assert.equal(value.settings.temperature, 0);
  assert.equal(value.settings.seed, 0);
  assert.equal(value.settings.system, 'Be brief.');
  assert.equal(value.models[0].runId, 'run1');
  assert.equal(value.batch, 'train');
  assert.equal(value.mode, 'batch');
  assert.throws(() => fromHandoff({ dataset: '{"prompt":"private","split":"test"}' }, initial), /excluded/);
});

test('Teacher batches skip empty and failed outputs and map completions to the original input', async () => {
  const id = 'playground-teacher';
  editSession(id, { models, mode: 'batch', batch: 'phone\ntablet\nlaptop' });
  let calls = 0;
  await generate(id, async (config, onRow) => {
    calls++;
    assert.deepEqual(config.history, []);
    onRow?.({ index: 1, output: 'portable', seconds: 0.1 });
    onRow?.({ index: 0, output: ' ', seconds: 0.1 });
    onRow?.({ index: 2, output: 'wrong', error: 'lookup failed', seconds: 0.1 });
    return [];
  });
  assert.equal(calls, 1);
  const { generated } = getPlayground(id).session;
  assert.deepEqual(teacherRows(generated, 'text-generation'), [{ prompt: 'tablet', completion: 'portable' }]);
  assert.deepEqual(teacherRows(generated, 'text-classification'), [{ text: 'tablet', label: 'portable' }]);
  assert.deepEqual(teacherRows(generated, 'image-classification'), [{ image: 'tablet', label: 'portable' }]);
});

test('Cancelling classifies a partial batch as stopped and retains completed examples', async () => {
  const id = 'playground-stop';
  editSession(id, { models, mode: 'batch', batch: 'example 1\nexample 2' });
  await generate(id, async (_, onRow, signal) => {
    onRow?.({ index: 0, output: 'returned', seconds: 0.1 });
    getPlayground(id).job?.controller.abort();
    assert.equal(signal?.aborted, true);
    throw new Error('Stopped');
  });
  assert.match(getPlayground(id).note || '', /Stopped/);
  assert.equal(getPlayground(id).session.generated.length, 1);
  assert.equal(getPlayground(id).job, undefined);
});

test('Generate training pairs project recipe preserves six multiline support requests', async () => {
  const id = 'playground-recipe';
  const prompts = [
    'I was charged twice this month',
    'Please send my last invoice',
    'Where is my refund?',
    'My card payment failed',
    'Can I pay annually?',
    'How do I update my card?',
  ].map(
    (input) =>
      'Return one category (Access, Billing or Delivery) for this support request. Reply with the category only.\n' +
      input,
  );
  const session = fromHandoff(
    { task: 'text-generation', dataset: prompts.map((prompt) => JSON.stringify({ prompt })).join('\n') },
    initial,
  );
  assert.equal(session.mode, 'batch');
  assert.equal(session.batch.split('\n').length, 6);
  editSession(id, { ...session, models });
  let received: string[] = [];
  await generate(id, async (config) => {
    received = config.prompts;
    return [];
  });
  assert.deepEqual(received, prompts);
});

test('Model residency is ephemeral and only applies to opted-in single-model chat', async () => {
  const id = 'playground-memory';
  const requests: boolean[] = [];
  const run = async (config: { keepWarm?: boolean }) => {
    requests.push(!!config.keepWarm);
    return [];
  };
  editSession(id, { models: [models[0]], prompt: 'Hello' });
  await generate(id, run);
  await generate(id, run, true);
  assert.equal(JSON.stringify(getPlayground(id).session).includes('keepWarm'), false);
  editSession(id, { models });
  await generate(id, run, true);
  editSession(id, { mode: 'batch', batch: 'one' });
  await generate(id, run, true);
  assert.deepEqual(requests, [false, true, false, false, false]);
});
