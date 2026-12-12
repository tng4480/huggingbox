import assert from 'node:assert/strict';
import { test } from 'node:test';
import { analyse, mapSource, parseSource, sample, serialize } from '../src/components/datasets/dataset';
import { datasetPath, filePath } from '../src/components/datasets/hub';
import { fingerprint } from '../src/components/datasets/versions';

test('Studio maps escaped CSV, preserves embedded newlines and permits manual labels', () => {
  const csv = '\uFEFFsentence,category\r\n"here, ""there""\nnext line",7\r\n"an example",\r\n';
  const source = parseSource(csv, true);
  const rows = mapSource({ ...source, input: 'sentence', target: 'category' });
  assert.deepEqual(rows, [
    { input: 'here, "there"\nnext line', target: '7' },
    { input: 'an example', target: '' },
  ]);
  assert.deepEqual(mapSource(parseSource('text\na\nb\n', true)), [
    { input: 'a', target: '' },
    { input: 'b', target: '' },
  ]);
  assert.throws(() => parseSource('x,x\na,b', true), /unique/);
  assert.throws(() => parseSource('a,b\na,b,c', true), /record 2/);
  assert.throws(() => parseSource('a,b\n"broken', true), /Unclosed/);
  assert.throws(() => parseSource('a,b\n"a"b,c', true), /quoting/);
});
test('Studio round trips chat context, blank examples, numeric labels and image paths', () => {
  const messages = [
    { role: 'system', content: 'Brief' },
    { role: 'user', content: 'first' },
    { role: 'assistant', content: 'answer' },
  ];
  const raw = JSON.stringify({ messages }) + '\n' + JSON.stringify({ prompt: 'new', completion: '' });
  const rows = mapSource(parseSource(raw));
  assert.equal(serialize('text-generation', rows), raw);
  rows[0].target = '';
  assert.deepEqual(mapSource(parseSource(serialize('text-generation', rows))), rows);
  const classification = parseSource('{"text":"hello","label":0}');
  assert.equal(classification.task, 'text-classification');
  assert.deepEqual(mapSource(classification), [{ input: 'hello', target: '0' }]);
  const images = parseSource('{"image":"/path/example.jpg","label":"bike"}');
  assert.equal(images.task, 'image-classification');
  assert.equal(serialize(images.task, mapSource(images)), '{"image":"/path/example.jpg","label":"bike"}');
});
test('Studio rejects malformed, oversize, nested, and held-out rows before projection', () => {
  assert.throws(() => parseSource('{"text":"x"}\n\n[]'), /line 3/);
  assert.throws(() => parseSource('{}\n'.repeat(10_001)), /10,000/);
  assert.throws(() => parseSource('😀'.repeat(2_000_001)), /8 MB/);
  assert.throws(() => mapSource(parseSource('{"prompt":["nested"],"completion":"no"}')), /nested/);
  assert.throws(() => parseSource('{"prompt":"Q","completion":"A","held_out":true}'), /reserved/);
  assert.throws(() => parseSource('text,label,split\na,b,TEST', true), /reserved/);
  assert.deepEqual(mapSource(parseSource('text,label,locked\na,b,false', true)), [
    { input: 'a', target: 'b' },
  ]);
});
test('Studio normalizes repeated classification inputs and forecasts the stratified Lab split', () => {
  const ok = analyse(sample.task, sample.rows);
  assert.equal(ok.test, 3);
  assert.equal(ok.train, 24);
  assert.deepEqual(ok.problems, []);
  const data = analyse('text-classification', [
    { input: 'Text  A', target: 'ok' },
    { input: '  text a ', target: 'other' },
    { input: ' ', target: 'empty' },
  ]);
  assert.deepEqual([...data.duplicates], [0, 1]);
  assert.deepEqual([...data.missing], [2]);
  const generation = analyse('text-generation', sample.rows.slice(0, 12));
  assert.equal(generation.test, 1);
  assert.equal(generation.train, 10);
});
test('Studio hashes exact UTF-8 JSONL bytes and protects Hub paths', async () => {
  assert.equal(
    (await fingerprint('abc')).hash,
    'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
  );
  assert.equal((await fingerprint('🙂')).bytes, 4);
  assert.equal(filePath('train/labels 1.csv'), 'train/labels%201.csv');
  assert.equal(datasetPath('test-owner/public_corpus'), 'test-owner/public_corpus');
  assert.throws(() => datasetPath('../bad'));
  assert.throws(() => filePath('..//bad.csv'));
});
