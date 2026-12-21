// Exercise the production web worker against known centers and radii.
// Compare only matching frames and report coverage separately.
const { chromium } = require('playwright');
const path = require('node:path');
const fs = require('node:fs');
const assert = require('node:assert/strict');
async function benchmark(browser, url, folder) {
  const page = await browser.newPage();
  try {
    await page.goto(new URL('lab/', url).href);
    let result = [];
    for (const name of ['sharp', 'shade', 'blur']) {
      const truth = JSON.parse(fs.readFileSync(path.join(folder, name + '.json')));
      const file = fs.readFileSync(path.join(folder, name + '.webm')).toString('base64');
      const [baseline, assisted] = await page.evaluate(
        async ({ file, name }) => {
          const run = (payload) =>
            new Promise((ok, fail) => {
              const worker = new Worker('./worker.js');
              worker.onmessage = ({ data }) => {
                if (data.kind === 'progress') return;
                worker.terminate();
                if (data.kind === 'done') ok(data.result);
                else fail(Error(data.error || data.kind));
              };
              worker.onerror = (e) => {
                worker.terminate();
                fail(Error(e.message));
              };
              worker.postMessage(payload);
            });
          const job = {
            kind: 'analyze',
            file: new Blob([Uint8Array.from(atob(file), (c) => c.charCodeAt(0))], {
              type: 'video/webm',
            }),
            start: 0,
            end: 1,
            gpu: false,
            cam: {
              focalPx: 750,
              width: 480,
              height: 270,
              diameterCm: 7.25,
              hsv: [1, 208, 211],
              tolerance: [8, 40, 40],
            },
          };
          const model = await (await fetch('./starter.onnx')).blob();
          if (name === 'sharp') {
            // No contour for a color that isn't in the scene. A standalone
            // detector would have a chance to emit circles despite this mask.
            const mismatch = await run({
              ...job,
              model,
              cam: { ...job.cam, hsv: [118, 255, 255], tolerance: [0, 0, 0] },
            }).then(
              () => '',
              (err) => err.message,
            );
            if (!mismatch.includes('Fewer than seven')) throw Error('CV gate failed: ' + mismatch);
          }
          return [await run(job), await run({ ...job, model })];
        },
        { name, file },
      );
      assert.equal(baseline.refined, 0);
      assert.ok(assisted.refined > 0);
      const shared = baseline.rows.filter((r) => assisted.rows.some((s) => s.frame === r.frame));
      const quality = (data) => {
        let center = 0,
          radius = 0;
        for (const q of shared) {
          const p = data.rows.find((v) => v.frame === q.frame),
            [x, y, r] = truth[q.frame];
          center += Math.hypot(p.x - x, p.y - y);
          radius += Math.abs(p.r - r);
        }
        return {
          tracked: data.rows.length,
          refined: data.refined,
          center_px: center / shared.length,
          radius_px: radius / shared.length,
        };
      };
      result.push({
        clip: name,
        frames: truth.length,
        shared: shared.length,
        opencv: quality(baseline),
        hybrid: quality(assisted),
      });
    }
    console.log(JSON.stringify(result, null, 2));
  } finally {
    await page.close();
  }
}
module.exports = benchmark;
if (require.main === module)
  chromium
    .launch()
    .then(async (b) => {
      try {
        await benchmark(b, process.argv[2], process.argv[3]);
      } finally {
        await b.close();
      }
    })
    .catch((e) => {
      console.error(e);
      process.exitCode = 1;
    });
