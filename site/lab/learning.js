// Read only the ten float tensors of our supported PyTorch export. Preserve the
// complete original ONNX graph and edit only the three localization rows.
function fields(b, start = 0, end = b.length) {
  let i = start;
  function uint() {
    let value = 0;
    for (let k = 0; k < 5 && i < end; k++) {
      const x = b[i++];
      value += (x & 127) * 2 ** (k * 7);
      if (x < 128) return value;
    }
    throw Error('Invalid protobuf integer');
  }
  const a = [];
  while (i < end) {
    const tag = uint(),
      id = tag >> 3,
      w = tag & 7;
    if (w === 0) {
      a.push({ id, v: uint() });
      continue;
    }
    const n = w === 2 ? uint() : w === 1 ? 8 : w === 5 ? 4 : -1;
    if (n < 0 || i + n > end || a.length > 5000) throw Error('Invalid ONNX layout');
    a.push({ id, start: i, end: i + n });
    i += n;
  }
  return a;
}
export function tensors(bytes) {
  const sub = (f) => fields(bytes, f.start, f.end);
  const graph = sub(fields(bytes).find((f) => f.id === 7));
  const text = (f) => new TextDecoder().decode(bytes.subarray(f.start, f.end));
  const nodes = graph.filter((f) => f.id === 1).map((f) => text(sub(f).find((p) => p.id === 4)));
  if (nodes.join() !== 'Conv,Relu,Conv,Relu,Conv,Relu,Flatten,Gemm,Relu,Gemm')
    throw Error('Unsupported layers');
  const weights = {};
  for (const f of graph.filter((f) => f.id === 5)) {
    const t = sub(f),
      raw = t.find((f) => f.id === 9),
      key = text(t.find((f) => f.id === 8));
    if (!raw || t.find((f) => f.id === 2)?.v !== 1) throw Error('Expected raw float weights');
    const data = new Float32Array(bytes.slice(raw.start, raw.end).buffer);
    weights[key] = { start: raw.start, data };
  }
  const count = weights['9.bias'].data.length;
  if (count !== 3 && count !== 4) throw Error('Expected 3 or 4 outputs');
  for (const [k, tot, n] of [
    [0, 432, 16],
    [2, 4608, 32],
    [4, 9216, 32],
    [7, 131072, 64],
    [9, 64 * count, count],
  ]) {
    if (weights[k + '.weight'].data.length !== tot || weights[k + '.bias'].data.length !== n)
      throw Error('Weights have unexpected dimensions');
  }
  return weights;
}
export function project(weights, x) {
  const b = weights['9.bias'].data,
    w = weights['9.weight'].data;
  return Array.from(b, (p, j) => {
    for (let k = 0; k < 64; k++) p += x[k] * w[j * 64 + k];
    return p;
  });
}
// Closed-form ridge regression fits a residual to the chosen model. The bias
// and 64 features are regularized. Classifier weights stay frozen.
export function fit(bytes, w, samples) {
  const train = samples.filter((s) => s.split === 'train'),
    valid = samples.filter((s) => s.split === 'val');
  if (!train.length) throw Error('Save at least one training frame.');
  const size = 65;
  const A = Array.from({ length: size }, () => new Float64Array(size + 3));
  for (let i = 0; i < size; i++) A[i][i] = 0.08 * train.length;
  for (const { x, y } of train) {
    const h = [...x, 1],
      pred = project(w, x);
    for (let i = 0; i < size; i++) {
      for (let j = 0; j < size; j++) A[i][j] += h[i] * h[j];
      for (let k = 0; k < 3; k++) A[i][size + k] += h[i] * (y[k] - pred[k]);
    }
  }
  for (let i = 0; i < size; i++) {
    const d = A[i][i];
    for (let j = i; j < size + 3; j++) A[i][j] /= d;
    for (let k = 0; k < size; k++)
      if (k !== i) {
        const c = A[k][i];
        for (let j = i; j < size + 3; j++) A[k][j] -= c * A[i][j];
      }
  }
  const check = valid.length ? valid : train;
  function score() {
    let center = 0,
      radius = 0;
    for (const { x, y } of check) {
      const pred = project(w, x);
      center += Math.hypot(pred[0] - y[0], pred[1] - y[1]);
      radius += Math.abs(pred[2] - y[2]);
    }
    return [(center * 64) / check.length, (radius * 64) / check.length];
  }
  const before = score();
  for (let j = 0; j < 3; j++) {
    const weight = w['9.weight'].data,
      bias = w['9.bias'].data;
    for (let i = 0; i < 64; i++) weight[j * 64 + i] += A[i][size + j];
    bias[j] += A[64][size + j];
  }
  const after = score();
  if (![...before, ...after].every(Number.isFinite)) throw Error('Non-finite training result.');
  for (const key of ['9.weight', '9.bias']) {
    const { start, data } = w[key];
    bytes.set(new Uint8Array(data.buffer), start);
  }
  return { bytes, before, after, validation: !!valid.length, examples: train.length };
}
