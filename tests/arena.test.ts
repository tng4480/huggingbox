import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  preferences,
  readExamples,
  score,
  summarize,
  validateCriteria,
} from '../src/components/arena/scoring';

const exact = { metric: 'exact', field: '' } as const;
const answer = (output: string, seconds = 1) => ({ output, seconds });

test('Arena imports reference values and free prompts without silently truncating input', () => {
  assert.deepEqual(
    readExamples(
      'a\tb\n{"text":"c","label":"d"}\n{"image":"/a","expected":0}\nfree',
    ),
    [
      { prompt: 'a', expected: 'b' },
      { prompt: 'c', expected: 'd' },
      { prompt: '/a', expected: '0' },
      { prompt: 'free', expected: undefined },
    ],
  );
  assert.throws(() => readExamples('a\n'.repeat(501)), /500/);
  assert.throws(() => readExamples('a\n{bad'), /line 2/);
  assert.match(validateCriteria(readExamples('a'), exact), /reference/);
});

test('Arena scores JSON structurally, respects array order and checks nested paths safely', () => {
  const json = { metric: 'json', field: '' } as const;
  const field = { metric: 'field', field: 'items.0.id' } as const;
  const target = '{"ok":true,"items":[{"id":0},1]}';
  const actual = answer('{"items":[{"id":0},1],"ok":true}');
  assert.equal(score(actual, target, json), 'pass');
  assert.equal(score(answer('[1,2]'), '[2,1]', json), 'fail');
  assert.equal(
    score(answer('0'), undefined, { metric: 'valid', field: '' }),
    'pass',
  );
  assert.equal(score(answer('not JSON'), target, json), 'fail');
  assert.equal(score(answer('{"items":[{"id":0}]}'), target, field), 'pass');
  assert.equal(
    score(answer('{"items":[{"id":false}]}'), target, field),
    'fail',
  );
  assert.match(
    validateCriteria([{ prompt: 'p', expected: '{}' }], {
      ...field,
      field: 'toString',
    }),
    /no reference field/,
  );
});

test('Arena reports paired regressions and excludes failures from latency and scored counts', () => {
  const rows = readExamples('x\t1\ny\t2\nz\t3');
  const result = summarize(
    rows,
    {
      a: [answer(' 1 '), answer('bad'), answer('3')],
      b: [answer('bad', 3), answer('2', 1), { ...answer('', 0), error: 'oom' }],
    },
    exact,
  );
  assert.equal(result.regressions, 1);
  assert.equal(result.improvements, 1);
  assert.deepEqual(result.b, {
    passed: 1,
    scored: 2,
    errors: 1,
    medianSeconds: 2,
  });
  assert.equal(result.items[2].regression, false);
});

test('Arena preference export respects protected splits, ties, failures and blind choices', () => {
  const rows = readExamples(
    [
      '{"prompt":"x","split":"test"}',
      'x',
      '{"prompt":"z","split":"validation"}',
      'free',
      'tie',
      'error',
      'same',
    ].join('\n'),
  );
  const a = rows.map(() => answer('no')),
    b = rows.map(() => answer('yes'));
  b[5] = { ...answer(''), error: 'OOM' } as (typeof b)[number];
  b[6] = answer('no');
  const pairs = preferences({
    rows,
    outputs: { a, b },
    votes: { 0: 'a', 1: 'b', 2: 'a', 3: 'b', 4: 'tie', 5: 'b', 6: 'a' },
  });
  assert.deepEqual(JSON.parse(pairs), {
    prompt: 'free',
    chosen: 'yes',
    rejected: 'no',
  });
});

import { snapshot, restore } from '../src/components/arena/comparisons';
test('Arena snapshots preserve blinded votes and protected references without duplicating inputs', () => {
  const text = '{"prompt":"hi","split":"test","expected":"hello"}';
  const result = {
    date: '2026-12-12',
    setup: { text },
    rows: readExamples(text),
    votes: { 0: 'a' },
    flipped: [true],
    revealed: false,
    outputs: { a: [answer('hello')], b: [answer('hi')] },
  } as unknown as import('../src/components/arena/session').Result;
  const saved = snapshot(result);
  assert.equal('rows' in saved, false);
  assert.deepEqual(restore(saved), result);
  assert.throws(() => restore({ ...saved, flipped: [] }), /Incomplete/);
});
