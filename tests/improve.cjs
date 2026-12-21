const { chromium } = require('playwright');
const fs = require('node:fs');
const assert = require('node:assert/strict');
async function smoke(browser, url) {
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 910 } });
  const page = await ctx.newPage();
  try {
    const errors = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('dialog', (d) => d.accept());
    page.setDefaultTimeout(30000);
    await page.goto(new URL('lab/', url).href);
    await page.waitForSelector('#offline.ready');
    await ctx.setOffline(true);
    await page.reload();
    const click = (id) => page.click('#' + id),
      get = (id) => page.innerText('#' + id);
    const dl = async (id) => {
      let [f] = await Promise.all([page.waitForEvent('download'), click(id)]);
      return fs.readFileSync(await f.path());
    };
    const labelCount = (n) =>
      page.waitForFunction(
        (n) => document.getElementById('counts').innerText.startsWith(n + ' training'),
        n,
      );
    await click('example');
    await page.waitForSelector('#clear');
    await click('improve');
    await page.waitForFunction(() => !document.querySelector('#learnFields').disabled);
    assert.match(await get('frameInfo'), /^of 72/);
    await page.fill('#frameNo', '72');
    await page.press('#frameNo', 'Tab');
    await page.waitForFunction(() => document.querySelector('#nextOne').disabled);
    await page.fill('#frameNo', '1');
    await page.press('#frameNo', 'Tab');
    await page.waitForFunction(
      () => document.querySelector('#backOne').disabled && !document.querySelector('video').seeking,
    );
    const point = async (id, x, y) => {
      let l = page.locator('#' + id),
        r = await l.boundingBox();
      await l.click({ position: { x: r.width * x, y: r.height * y } });
    };
    await point('wideFrame', 172 / 960, 119 / 540);
    await point('closeFrame', 0.5, 0.5);
    await point('closeFrame', 0.565, 0.5);
    assert.match(await get('geometry'), / r [67]\./);
    await click('saveMark');
    await labelCount(1);
    await click('radUp');
    await click('saveMark');
    await page.waitForSelector('#saveMark:disabled');
    await page.waitForFunction(() => !document.querySelector('#learnFields').disabled);
    assert.match(await get('counts'), /^1 training/);
    await page.setViewportSize({ width: 360, height: 760 });
    assert.ok(await page.locator('#workshop').evaluate((el) => el.scrollWidth <= el.clientWidth));
    await page.setViewportSize({ width: 1280, height: 910 });
    const zip = await dl('zip');
    assert.ok(zip.includes('labels.csv') && zip.includes('ball_000005.png'));
    const original = await dl('modelOut');
    await click('fit');
    await page.waitForSelector('#outcome');
    assert.match(await get('quality'), /Training only/);
    console.log(await get('learnStatus'));
    const copy = await dl('trialOut');
    assert.equal(copy.length, original.length);
    assert.ok(!copy.equals(original));
    await click('apply');
    await click('doneLearn');
    await click('analyze');
    await page.waitForSelector('#results', { timeout: 90000 });
    assert.match(await get('tracking'), /72 \/ 72 frames tracked.*72 ONNX refinements/);
    console.log(await get('tracking'));
    await page.reload();
    await click('improve');
    await page.waitForSelector('#base option[value=trained]', { state: 'attached' });
    await labelCount(1);
    await page.selectOption('#base', 'trained');
    const [chooser] = await Promise.all([page.waitForEvent('filechooser'), click('importHere')]);
    await chooser.setFiles({
      name: 'test.onnx',
      mimeType: 'application/octet-stream',
      buffer: copy,
    });
    await page.waitForFunction(() => document.querySelector('#base').value === 'refiner');
    await click('fit');
    await page.waitForSelector('#outcome');
    await click('discard');
    await page.selectOption('#base', 'starter');
    assert.ok(original.equals(await dl('modelOut')));
    await click('emptyMarks');
    await labelCount(0);
    assert.deepEqual(errors, []);
    console.log(
      'Offline frame selection, annotation, editing, training, export, tracking and re-import passed.',
    );
  } finally {
    await ctx.close();
  }
}
module.exports = smoke;
if (require.main === module)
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
