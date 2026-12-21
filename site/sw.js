// Bump the revision with any public file change. Install atomically so partial
// downloads never replace a working offline build. User videos are never cached.
const revision = 'speedbowled-static-2026-12-21-improve-1';
const files = [
  './',
  'app.js',
  'style.css',
  'releases.js',
  'ball.svg',
  'manrope.woff2',
  'barlow.woff2',
  'lab/',
  'lab/app.webmanifest',
  'lab/icon-192.png',
  'lab/icon-512.png',
  'lab/lab.css',
  'lab/lab.js',
  'lab/worker.js',
  'lab/gpu.js',
  'lab/improve.js',
  'lab/learning.js',
  'lab/neural-gpu.js',
  'lab/dataset.js',
  'lab/starter.onnx',
  'lab/engine.js',
  'lab/plots.js',
  'lab/example.webm',
  'lab/example.webp',
  'lab/vendor/opencv.js',
  'lab/vendor/media.js',
].map((path) => new URL(path, self.registration.scope).href);
self.addEventListener('install', (e) =>
  e.waitUntil(
    (async () => {
      const cache = await caches.open(revision);
      await cache.addAll(files.map((url) => new Request(url, { cache: 'reload' })));
    })(),
  ),
);
self.addEventListener('activate', (e) =>
  e.waitUntil(
    (async () => {
      for (const key of await caches.keys())
        if (key.startsWith('speedbowled-static-') && key !== revision) await caches.delete(key);
      await self.clients.claim();
    })(),
  ),
);
self.addEventListener('message', (e) => {
  if (e.data === 'check')
    e.waitUntil(
      (async () => {
        const cache = await caches.open(revision);
        const keys = new Set((await cache.keys()).map((r) => r.url));
        e.ports[0].postMessage(files.every((f) => keys.has(f)));
      })(),
    );
});
self.addEventListener('fetch', (e) => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || u.origin !== location.origin) return;
  u.pathname = u.pathname.replace(/\/index\.html$/, '/');
  u.search = '';
  u.hash = '';
  if (!files.includes(u.href)) return;
  e.respondWith(
    (async () => {
      const c = await caches.open(revision);
      const hit = await c.match(u.href);
      return hit || fetch(e.request);
    })(),
  );
});
