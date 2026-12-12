import { test } from 'node:test';
import assert from 'node:assert/strict';
import { useAppStore } from '../src/stores/appStore';
import { useStudio, openStudio, takeHandoff } from '../src/stores/studio';
import { saveProject, toggleArchive, selectProject } from '../src/stores/projects';
import { flushWorkspace } from '../src/stores/workspaceStorage';
import { score, validateCriteria } from '../src/components/arena/scoring';

test('handoffs are single-use and do not cross projects', () => {
  openStudio('arena', { dataset: 'test row' });
  assert.equal(takeHandoff('arena')?.dataset, 'test row');
  assert.equal(takeHandoff('arena'), undefined);
  openStudio('datasets', { prompt: 'unsent' });
  assert.ok(saveProject({ id: '', name: 'Audit', notes: '' }));
  assert.equal(takeHandoff('datasets'), undefined);
  const id = useStudio.getState().projectId;
  assert.notEqual(id, 'default');
  toggleArchive(id);
  assert.equal(useStudio.getState().projectId, 'default');
  assert.equal(selectProject(id), false);
  toggleArchive(id);
  assert.equal(selectProject(id), true);
  selectProject('default');
});
test('transient updates cause no workspace storage writes and Lab datasets stay out of localStorage', () => {
  const s = useAppStore.getState();
  s.setWorkspaceDraft('lab:some-id', { 'dataset-text-generation': 'do not persist', rank: 5 });
  flushWorkspace();
  const key = 'huggingbox-workspaces-v1';
  const raw = JSON.parse(localStorage.getItem(key)!);
  assert.deepEqual(raw.state.workspaceDrafts['lab:some-id'], { rank: 5 });
  const store = globalThis.localStorage;
  const orig = store.setItem;
  let count = 0;
  try {
    store.setItem = function (k, v) {
      count++;
      orig.call(store, k, v);
    };
    for (let i = 0; i < 1000; i++) s.setExecutionElapsed(i);
    flushWorkspace();
    assert.equal(count, 0);
    for (let i = 0; i < 100; i++) s.setWorkspaceDraft('lab:some-id', { rank: i });
    flushWorkspace();
    assert.equal(count, 1);
  } finally {
    store.setItem = orig;
  }
});
test('Arena checks required JSON types and literal text, with no code evaluation', () => {
  const rule = { metric: 'rules' as const, field: 'city: string\ndate.month: integer' };
  assert.equal(validateCriteria([], rule), '');
  assert.equal(
    score({ output: '{"city":"Paris","date":{"month":7}}', seconds: 1 }, undefined, rule),
    'pass',
  );
  assert.equal(
    score({ output: '{"city":"Paris","date":{"month":"7"}}', seconds: 1 }, undefined, rule),
    'fail',
  );
  assert.equal(score({ output: 'City: Paris\nMonth: July', seconds: 1 }, undefined, rule), 'fail');
  assert.ok(validateCriteria([], { ...rule, field: 'city: anything' }));
  assert.equal(
    score({ output: 'city: Paris', seconds: 1 }, undefined, { metric: 'contains', field: 'PARIS' }),
    'pass',
  );
});

import { initial, receive } from '../src/components/arena/session';
test('Playground passes both models and the same settings to Arena', () => {
  const setup = receive(initial.draft, {
    model: '/base',
    modelId: 'sample/base',
    task: 'text-generation',
    comparison: { model: '/base', runId: '100-1', backend: 'torch' },
    config: { temperature: 0.3, system: 'Summarize' },
    prompt: 'This is a test.',
  });
  assert.equal(setup.a.modelPath, '/base');
  assert.equal(setup.b.runId, '100-1');
  assert.equal(setup.a.system, setup.b.system);
  assert.equal(setup.temperature, 0.3);
});
