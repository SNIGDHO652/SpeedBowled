import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { tensors, fit, project } from '../site/lab/learning.js';
const read = (path) => new Uint8Array(readFileSync(new URL('../' + path, import.meta.url)));
const starter = read('site/lab/starter.onnx');
test('web and native ship the same four-output starter', () => {
  assert.deepEqual(read('native/assets/starter.onnx'), starter);
  assert.equal(tensors(starter)['9.bias'].data.length, 4);
  for (const name of ['improve.js', 'learning.js', 'neural-gpu.js', 'dataset.js', 'starter.onnx']) {
    assert.ok(new TextDecoder().decode(read('site/sw.js')).includes('lab/' + name));
  }
});
test('local fine-tuning writes a smaller residual without changing the classifier or backbone', () => {
  const weights = tensors(starter);
  const x = Array.from({ length: 64 }, (_, i) => i / 100);
  const orig = project(weights, x);
  const y = [orig[0] + 0.04, orig[1] - 0.03, orig[2] + 0.05];
  const train = { x, y, split: 'train' },
    valid = { x, y: [-0.17, 0.14, 0.15], split: 'val' };
  function run(samples) {
    const b = starter.slice();
    return fit(b, tensors(b), samples);
  }
  const result = run([train]),
    held = run([train, valid]);
  assert.equal(held.validation, true);
  assert.equal(held.examples, 1);
  assert.deepEqual(held.bytes, result.bytes);
  assert.notDeepEqual(held.before, result.before);
  assert.ok(result.after.every((e, i) => e < result.before[i]));
  const after = tensors(result.bytes);
  for (const [name, row] of Object.entries(weights)) {
    const skip = name === '9.weight' ? 192 : name === '9.bias' ? 3 : 0;
    assert.deepEqual(after[name].data.slice(skip), row.data.slice(skip));
  }
  assert.throws(() => run([valid]), /training frame/);
  assert.throws(() => tensors(Uint8Array.of(1, 2, 3)));
});
