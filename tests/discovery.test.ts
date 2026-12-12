import test from 'node:test';
import assert from 'node:assert/strict';
import type { HFModel } from '../src/stores/appStore';
import { discover, trainingCandidate } from '../src/components/browse/discovery';
import { estimateModelSize, fetchModelPage, getGgufFiles, isModelSizeEstimated, recommendGguf } from '../src/services/huggingfaceApi';

const make = (id: string, files: [string, number?][] = []): HFModel => ({
  id, modelId: id, author: 'owner', downloads: 0, pipeline_tag: 'text-generation', tags: [], lastModified: '',
  siblings: files.map(([rfilename, size]) => ({rfilename, size})),
});

test('Browse uses the opaque server cursor without following foreign links or sending configs', async () => {
  const previous = globalThis.fetch;
  const requests: URL[] = [];
  try {
    globalThis.fetch = async input => {
      requests.push(new URL(String(input)));
      return new Response('[{"id":"a/b"}]', {headers: {link:'<https://example.org/test?cursor=y%2Bv%3D>; rel="next"'}});
    };
    const first = await fetchModelPage({search:'test'}, 'test-token');
    assert.equal(first.models[0].modelId, 'a/b');
    assert.equal(first.next, 'y+v=');
    await fetchModelPage({search:'test', cursor:first.next}, 'test-token');
    assert.equal(requests[1].origin,'https://huggingface.co');
    assert.equal(requests[1].searchParams.get('cursor'),'y+v=');
    assert.equal(requests[1].searchParams.has('config'),false);
    assert.equal(requests[1].searchParams.has('offset'),false);
  } finally { globalThis.fetch = previous; }
});

test('Fit ranking honors device memory and keeps Hub order, even when sizes are unknown', () => {
  const large = make('model-30B'), small = make('tiny-250M'), other = make('other-50M'), unknown = make('foo');
  const models = [large, small, unknown, other];
  const opts = {totalRam:16 * 1024 ** 3, fits:false, size:null, trainable:false, prioritizeFit:true};
  assert.deepEqual(discover(models, opts), [small, other, unknown, large]);
  assert.deepEqual(discover(models, {...opts, fits:true}), [small, other]);
  assert.deepEqual(discover(models, {...opts, totalRam:0}), models);
  assert.deepEqual(discover(models, {...opts, size:'small'}), [small, other]);
});

test('Training candidates require supported tasks and non-adapter, non-GGUF checkpoints', () => {
  const checkpoint = make('starter', [['config.json'],['model-00001-of-00002.safetensors'],['model-00002-of-00002.safetensors']]);
  assert.equal(trainingCandidate(checkpoint), true);
  assert.equal(trainingCandidate({...checkpoint, tags:['gptq']}), false);
  assert.equal(trainingCandidate({...checkpoint, pipeline_tag:'text-to-image'}), false);
  assert.equal(trainingCandidate(make('gguf', [['model.gguf']])), false);
  assert.equal(trainingCandidate(make('adapter', [['config.json'],['adapter_model.safetensors']])), false);
});

test('Weight estimates use dtype counts, avoid alternatives and aggregate all GGUF shards', () => {
  const noSizes = {...make('tiny'), safetensors:{parameters:{BF16:200, F32:100, I8:50}, total:350}};
  assert.equal(estimateModelSize(noSizes),850);
  assert.ok(isModelSizeEstimated(noSizes));
  const mixed = make('mixed', [['model.safetensors',15],['pytorch_model.bin',50],['README.md',10],['model.fp16.safetensors',20]]);
  assert.equal(estimateModelSize(mixed),15);
  assert.equal(isModelSizeEstimated(mixed),false);
  const split = make('repo', [['a-Q4_K_M-00002-of-00002.gguf',150], ['a-Q4_K_M-00001-of-00002.gguf',250], ['mmproj.gguf',99]]);
  assert.deepEqual(getGgufFiles(split), [{name:'a-Q4_K_M-00001-of-00002.gguf',size:400,quant:'Q4_K_M'}]);
  assert.equal(estimateModelSize(split),400);
});

test('Quantization recommendations respect measured memory and selected files', () => {
  const model = make('gguf', [['a-Q4_K_M.gguf', 500], ['a-Q3_K_M.gguf', 430], ['a-F16.gguf', 2000]]);
  assert.equal(recommendGguf(model, 1000)?.quant, 'Q3_K_M');
  assert.equal(recommendGguf(model, 1000, 'a-Q3_K_M.gguf'), null);
  assert.equal(recommendGguf(model, 0), null);
  assert.equal(recommendGguf(model, 600), null);
});

test('Fit filtering and size use the same quantization selected in model details', () => {
  const gb = 1024 ** 3;
  const model = make('test/q', [['a-Q4_K_M.gguf', 2 * gb], ['a-F16.gguf', 30 * gb]]);
  const opts = {totalRam:16 * gb, fits:true, size:'medium', trainable:false, prioritizeFit:true};
  const drafts = {'test/q':{selectedGguf:'a-F16.gguf'}};
  assert.deepEqual(discover([model], opts),[model]);
  assert.deepEqual(discover([model], {...opts, drafts}),[]);
  assert.deepEqual(discover([model], {...opts, drafts, fits:false, size:'xlarge'}),[model]);
});
