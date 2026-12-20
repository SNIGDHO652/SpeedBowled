// Run against a local server with Playwright Chromium. No hosted services needed.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');

async function smoke(browser, url) {
  const context = await browser.newContext({ viewport: { width: 375, height: 840 } });
  try {
    const page = await context.newPage(),
      errors = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('dialog', (d) => d.accept());
    await page.route('https://api.github.com/**', (r) => r.fulfill({ json: [] }));
    // Simulate two capture devices without requesting hardware access.
    await page.addInitScript(() => {
      const devices = ['front', 'rear'].map((deviceId) => ({
        kind: 'videoinput',
        deviceId,
        label: deviceId,
      }));
      navigator.mediaDevices.enumerateDevices = async () => devices;
      navigator.mediaDevices.getUserMedia = async ({ video }) => {
        const deviceId = video.deviceId?.exact || video.deviceId?.ideal || 'front';
        const stream = document.createElement('canvas').captureStream();
        stream.getVideoTracks()[0].getSettings = () => ({ deviceId });
        return stream;
      };
    });
    await page.goto(url);
    await page.click('.hero a[href="./lab/"]');
    await page.waitForSelector('#offline.ready', { timeout: 60000 });
    const click = (id) => page.locator('#' + id).click();
    const fill = (id, value) => page.locator('#' + id).fill(String(value));
    const upload = (id, file) => page.locator('#' + id).setInputFiles(file);
    const fitted = async () =>
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await fitted();
    await click('record');
    await page.selectOption('#devices', 'rear');
    await page.waitForFunction(() => document.querySelector('#live').srcObject
      ?.getVideoTracks()[0].getSettings().deviceId === 'rear');
    await click('closeRecorder');
    await click('add');
    await fill('cameraName', 'Rear 1×');
    await click('manual');
    await fill('focal', 1400);
    assert.equal(await page.locator('#width, #height').count(), 0);
    await click('saveCamera');
    await click('edit');
    await fill('focal', 1450);
    await click('saveCamera');
    const download = async (id) =>
      (await Promise.all([page.waitForEvent('download'), click(id)]))[0];
    const backup = await download('backup');
    await click('delete');
    await upload('restoreFile', {
      name: 'backup.json',
      mimeType: 'application/json',
      buffer: require('node:fs').readFileSync(await backup.path()),
    });
    await page.waitForSelector('#edit');
    await context.setOffline(true);
    await page.reload();
    await page.waitForSelector('#offline.ready');
    assert.match(await page.innerText('#cameraDetails'), /1450\.00 px/);
    await click('record');
    await page.waitForSelector('#devices option', { state: 'attached' });
    assert.equal(await page.inputValue('#devices'), 'rear');
    await click('closeRecorder');
    await upload('videoFile', path.join(__dirname, '../site/lab/example.webm'));
    await page.waitForSelector('#clear');
    await page.click('#advanced summary');
    await page.uncheck('#gpu');
    await click('analyze');
    await page.waitForSelector('#results', { timeout: 90000 });
    assert.match(await page.innerText('#tracking'), /72 \/ 72 frames tracked · CPU/);
    const boundBackup = await download('backup');
    const saved = JSON.parse(require('node:fs').readFileSync(await boundBackup.path()));
    assert.equal(saved.cameras[0].width, 960);
    assert.equal(saved.cameras[0].height, 540);
    assert.equal(await page.locator('.metric').count(), 3);
    assert.equal(await page.locator('#events button').count(), 1);
    assert.match(await page.innerText('#events'), /0\.850 s/);
    await fitted();
    const time = page.locator('#time');
    await time.press('Home');
    assert.match(await page.innerText('#stamp'), /^0\.000/);
    await time.press('End');
    assert.match(await page.innerText('#stamp'), /^1\.18/);
    const csv = await download('csv');
    const contents = require('node:fs').readFileSync(await csv.path(), 'utf8');
    assert.match(contents, /radius_px,.*signed_swing_deg_s/);
    assert.equal(contents.trim().split(/\r?\n/).length, 73);
    await page.setViewportSize({ width: 1280, height: 900 });
    await fitted();
    await page.click('.brand');
    await page.waitForSelector('.hero');
    assert.deepEqual(errors, []);
    console.log(
      'Offline navigation, camera CRUD and backup, CPU tracking, path, bounce, charts and CSV passed.',
    );
  } finally {
    await context.close();
  }
}
module.exports = smoke;
if (require.main === module) {
  chromium
    .launch()
    .then(async (browser) => {
      try {
        await smoke(browser, process.argv[2] || 'http://127.0.0.1:8000/');
      } finally {
        await browser.close();
      }
    })
    .catch((e) => {
      console.error(e);
      process.exitCode = 1;
    });
}
