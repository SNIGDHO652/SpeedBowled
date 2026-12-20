import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync, existsSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import { focalAt, parseCameras, profile, report, swing, summarize } from '../site/lab/engine.js';

const camera = {
  id: 'phone',
  name: 'Rear camera',
  width: 640,
  height: 360,
  diameterCm: 7.25,
  focalPx: 1000,
  hsv: [178, 220, 190],
  tolerance: [10, 40, 40],
};
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-7, a + ' vs ' + b);

test('A straight horizontal path has zero swing even while dropping and slowing', () => {
  for (const sign of [-1, 1]) {
    const previous = { x: 2, y: 5, z: sign * 10 };
    close(swing(previous, { x: 1, y: -9, z: sign * 5 }, 0.2), 0);
    const forward = { x: 0, y: -4, z: sign * 10 };
    for (const side of [-1, 1])
      close(swing(forward, { x: side * 10, y: 12, z: sign * 10 }, 0.5), side * 90);
    assert.equal(swing(previous, forward, 0), null);
    assert.equal(swing(previous, { x: 0.03, y: 50, z: 0.02 }, 0.1), null);
  }
});

test('A native camera backup selects the correct lens and scales across video formats', () => {
  const second = { ...camera, id: 'tele', focalPx: 2750 };
  const backup = { speedbowled: 1, cameras: [camera, second], selected: 'tele' };
  assert.deepEqual(parseCameras(JSON.stringify(backup)), backup);
  close(focalAt(second, 1280, 720), 5500);
  close(focalAt(camera, 960, 720), camera.focalPx * 1.5);
  close(focalAt(camera, 360, 640), camera.focalPx);
  const manual = profile({ ...camera, width: null, height: null });
  close(focalAt(manual, 1280, 720), camera.focalPx);
  assert.throws(() => profile({ ...camera, width: null }));
  assert.throws(() => focalAt(camera, 0, 720));
  assert.throws(() => profile({ ...camera, hsv: [180, 0, 0] }));
  assert.throws(() => profile({ ...camera, focalPx: 0 }));
  assert.throws(() => parseCameras(JSON.stringify({ ...backup, cameras: [camera, camera] })));
});

function samples(vertical = () => 0) {
  return Array.from({ length: 45 }, (_, i) => {
    const t = i / 60,
      z = 3 + 2 * t;
    return { t, frame: i, track: 0, x: 320, y: 180 + (vertical(t) * 1000) / z, r: 36.25 / z };
  });
}

test('The saved focal length drives speed and track breaks are never differentiated', () => {
  const points = samples();
  for (const focalPx of [1000, 2000]) {
    const r = report(points, 45, 640, 360, { ...camera, focalPx });
    close(summarize(r.rows.map((p) => p.speed)).avg, (7.2 * focalPx) / 1000);
    assert.equal(r.bounces.length, 0);
    close(summarize(r.rows.map((p) => p.swing)).avg, 0);
  }
  for (const p of points.slice(22)) p.track++;
  const r = report(points, 45, 640, 360, camera);
  assert.equal(r.rows[21].speed, null);
  assert.equal(r.rows[22].swing, null);
  assert.equal(r.rows[26].accel, null);
  assert.equal(r.rows[31].swing, 0);
  assert.throws(() => report(points.slice(0, 5), 45, 640, 360, camera));
});

test('A vertical bounce can be marked without counting it as swing', () => {
  const points = samples((t) => -0.85 * Math.abs(t - 0.35));
  const { rows, bounces } = report(points, 45, 640, 360, camera);
  assert.equal(bounces.length, 1);
  assert.ok(Math.abs(bounces[0].t - 0.35) < 0.04);
  assert.ok(rows[21].nearBounce && !rows[4].nearBounce);
  const rates = rows.map((p) => p.swing).filter(Number.isFinite);
  assert.ok(rates.length > 0 && rates.every((v) => v === 0));
});

test('The service worker precaches only existing, local app assets', async () => {
  const root = new URL('../site/', import.meta.url);
  const source = readFileSync(new URL('sw.js', root), 'utf8');
  const scope = 'https://app.example/',
    events = {};
  let list;
  const self = {
    registration: { scope },
    addEventListener: (event, fn) => {
      events[event] = fn;
    },
  };
  const caches = {
    open: async () => ({
      addAll: (r) => {
        list = r.map((x) => x.url);
      },
    }),
  };
  runInNewContext(source, { self, caches, Request, URL });
  await new Promise((success) => events.install({ waitUntil: success }));
  for (const item of list) {
    assert.ok(item.startsWith(scope));
    const url = new URL(item.slice(scope.length), root);
    assert.ok(existsSync(url.pathname.endsWith('/') ? new URL('index.html', url) : url), url.href);
  }
  for (const asset of [
    '',
    'lab/',
    'lab/worker.js',
    'lab/vendor/opencv.js',
    'lab/vendor/media.js',
    'lab/example.webm',
    'lab/gpu.js',
  ]) {
    assert.ok(list.includes(scope + asset), asset);
  }
});

test('Depth noise alone does not mark a bounce', () => {
  const points = samples();
  points[20].r += 0.8;
  assert.equal(report(points, 45, 640, 360, camera).bounces.length, 0);
});
