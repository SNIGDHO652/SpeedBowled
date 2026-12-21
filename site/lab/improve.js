import { zip } from './dataset.js';
const $ = (id) => document.getElementById(id),
  set = (id, v) => ($(id).textContent = v),
  show = (id, on) => ($(id).hidden = !on);
const area = document.createElement('canvas'),
  video = $('video'),
  full = $('wideFrame'),
  zoom = $('closeFrame');
const point = (e, c) => {
  const b = c.getBoundingClientRect();
  return { x: (e.clientX - b.left) / b.width, y: (e.clientY - b.top) / b.height };
};
const specs = [
  [4, 0, 0],
  [4.65, 0.25, -0.18],
  [3.65, -0.18, 0.16],
  [4.35, 0.2, 0.18],
  [3.8, -0.22, -0.22],
];
function png(c) {
  return new Promise((ok, fail) =>
    c.toBlob((b) => (b ? ok(b) : fail(Error('Could not create a label.'))), 'image/png'),
  );
}
function mark(ctx, x, y, r) {
  ctx.strokeStyle = '#d9fc77';
  ctx.shadowColor = '#062f23';
  ctx.shadowBlur = 3;
  ctx.beginPath();
  ctx.moveTo(x - 6, y);
  ctx.lineTo(x + 6, y);
  ctx.moveTo(x, y - 6);
  ctx.lineTo(x, y + 6);
  ctx.stroke();
  if (r) {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.stroke();
  }
}
async function examples(p) {
  const result = [];
  for (const [s, a, b] of specs) {
    const side = Math.max(16, Math.round(s * p.r));
    const l = Math.round(p.x + a * p.r - side / 2),
      t = Math.round(p.y + b * p.r - side / 2);
    const c = document.createElement('canvas');
    c.width = c.height = 64;
    const ctx = c.getContext('2d');
    ctx.fillStyle = 'black';
    ctx.fillRect(0, 0, 64, 64);
    ctx.drawImage(area, l, t, side, side, 0, 0, 64, 64);
    result.push({
      png: await png(c),
      y: [(p.x - l) / side - 0.5, (p.y - t) / side - 0.5, p.r / side],
    });
  }
  return result;
}
export function workshop({ store, job, clip, load, download, invalidate, stop }) {
  const dialog = $('workshop'),
    files = {},
    names = {
      starter: 'Starter · cricket ball',
      refiner: 'Imported',
      trained: 'Your trained copy',
    };
  let id = 'starter',
    labels = [],
    trial,
    focus,
    circle,
    frames = [],
    frame = 0,
    stamp = '',
    ready = false,
    unsaved = false,
    inRun = false,
    rev = 0;
  const title = () => (id === 'starter' ? names.starter : names[id] + ' · ' + files[id]?.name);
  const message = (s = '', bad = false) => {
    const el = dialog.open ? $('learnStatus') : $('message');
    el.hidden = !s;
    el.textContent = s;
    el.classList.toggle('bad', bad);
  };
  function on(k, fn, event = 'click') {
    $(k).addEventListener(event, async (e) => {
      try {
        await fn(e);
      } catch (err) {
        message(err.message || 'Operation failed.', true);
      }
    });
  }
  const dbGet = (k) => store((s) => s.get(k)),
    dbSet = (k, v) => store((s) => s.put(v, k));
  const selected = async () => {
    if (id === 'starter' && !files.starter) {
      const r = await fetch('./starter.onnx');
      if (!r.ok) throw Error('Starter unavailable. Reopen the app online.');
      files.starter = new File([await r.blob()], 'starter.onnx');
    }
    return files[id];
  };
  function modelUI() {
    const pick = $('base');
    pick.replaceChildren();
    for (const key of Object.keys(names))
      if (key === 'starter' || files[key])
        pick.add(
          new Option(key === 'starter' ? names[key] : names[key] + ' · ' + files[key].name, key),
        );
    pick.value = id;
    set('modelName', 'Enable ' + title());
    set('activeHint', $('enableModel').checked ? 'OpenCV + ' + title() : 'OpenCV only');
    show('removeModel', id !== 'starter');
    show('forget', id !== 'starter');
    set(
      'baseNote',
      'OpenCV proposes balls first. The starter ranks up to three candidates and adjusts the best circle. Low-confidence results keep the CV measurement.',
    );
    show('modelRow', true);
  }
  function choose(k) {
    id = k;
    $('enableModel').checked = true;
    modelUI();
    invalidate();
    trial = null;
    show('outcome', false);
  }
  $('enableModel').checked = true;
  modelUI();
  const startup = Promise.all(
    ['refiner', 'trained', 'labelsV1'].map(async (k) => {
      const data = await dbGet(k);
      if (!data) return;
      if (k === 'labelsV1') labels = data;
      else files[k] = data;
    }),
  )
    .catch(() =>
      message('Device storage is unavailable. Allow site storage to save changes.', true),
    )
    .finally(modelUI);
  async function active() {
    await startup;
    if (!$('enableModel').checked) return null;
    try {
      return await selected();
    } catch (e) {
      message(e.message + ' Using OpenCV only.', true);
      return null;
    }
  }
  on('enableModel', modelUI, 'input');
  on('base', (e) => choose(e.target.value), 'change');
  function lock(flag, canCancel = false) {
    inRun = flag;
    $('learnFields').disabled = flag;
    $('doneLearn').disabled = flag;
    show('cancelLearn', flag && canCancel);
    $('settings').disabled = flag;
  }
  for (const k of ['chooseModel', 'importHere']) on(k, () => $('model').click());
  on(
    'model',
    async (e) => {
      const f = e.target.files[0];
      e.target.value = '';
      if (!f) return;
      if (!f.name.toLowerCase().endsWith('.onnx') || f.size > 64 * 1024 ** 2 || !f.size)
        throw Error('Use a single .onnx file up to 64 MiB.');
      if (
        !confirm(
          'Only use a model you trust. Replace the imported copy if it passes the shape check?',
        )
      )
        return;
      lock(true);
      message('Checking model…');
      try {
        await startup;
        await job({ kind: 'check', model: f });
        await dbSet('refiner', f);
        files.refiner = f;
        choose('refiner');
        message('Model loaded. This selection is active for this session.');
      } finally {
        lock(false);
      }
    },
    'change',
  );
  for (const k of ['forget', 'removeModel'])
    on(k, async () => {
      if (id === 'starter' || !confirm('Remove this saved model copy?')) return;
      await store((s) => s.delete(id));
      delete files[id];
      choose('starter');
      message('Starter selected.');
    });
  on('modelOut', async () => download(await selected(), 'SpeedBowled-' + id + '.onnx'));
  function counts() {
    const n = labels.filter((a) => a.split === 'train').length;
    set('counts', n + ' training · ' + (labels.length - n) + ' validation frames');
    set(
      'computeNote',
      $('gpu').checked ? 'WebGPU where supported · CPU fallback' : 'CPU processing',
    );
    $('fit').disabled = !n;
    $('zip').disabled = $('emptyMarks').disabled = !labels.length;
  }
  function current() {
    return labels.find((a) => a.key === stamp && a.frame === frame);
  }
  function refresh() {
    const item = current(),
      other = labels.find((a) => a.key === stamp);
    if (other) $('split').value = other.split;
    $('split').disabled = !!other;
    circle = item ? { ...item.circle } : null;
    focus = item ? { x: circle.x, y: circle.y } : null;
    unsaved = false;
    paint();
  }
  function paint() {
    const W = area.width,
      H = area.height;
    if (!ready) return;
    const scale = Math.min(1, 1280 / W, 850 / H);
    full.width = Math.round(W * scale);
    full.height = Math.round(H * scale);
    full.style.maxWidth = Math.round((W / H) * 460) + 'px';
    const g = full.getContext('2d');
    g.drawImage(area, 0, 0, full.width, full.height);
    const z = zoom.getContext('2d'),
      d = zoom.width;
    z.fillStyle = '#0b302e';
    z.fillRect(0, 0, d, d);
    const radius = circle?.r;
    if (focus) {
      const span =
        focus.span || (focus.span = Math.max(38, Math.min(W, H) * 0.2, 5 * (radius || 0)));
      const l = focus.x - span / 2,
        t = focus.y - span / 2;
      z.imageSmoothingEnabled = false;
      z.drawImage(area, l, t, span, span, 0, 0, d, d);
      g.lineWidth = 2;
      g.strokeStyle = '#d9fc77';
      g.strokeRect(l * scale, t * scale, span * scale, span * scale);
      if (circle) {
        z.lineWidth = 2;
        mark(
          z,
          ((circle.x - l) / span) * d,
          ((circle.y - t) / span) * d,
          ((radius || 0) / span) * d,
        );
        if (radius) mark(g, circle.x * scale, circle.y * scale, radius * scale);
      }
    } else {
      z.font = '600 23px sans-serif';
      z.textAlign = 'center';
      z.fillStyle = '#d9fc77';
      z.fillText('Tap the ball in the frame', d / 2, d / 2);
    }
    set(
      'clickHint',
      !focus
        ? 'Choose the ball on the full frame.'
        : !circle
          ? 'Tap the exact center here.'
          : !radius
            ? 'Now tap the outer edge.'
            : 'Check the ring before saving.',
    );
    set(
      'geometry',
      radius
        ? 'Center (' +
            circle.x.toFixed(1) +
            ', ' +
            circle.y.toFixed(1) +
            ') · r ' +
            radius.toFixed(2) +
            ' px'
        : '',
    );
    $('saveMark').disabled = !radius || !unsaved;
    set('saveMark', current() ? 'Update label' : 'Save label');
    $('deleteMark').disabled = !current();
    $('radUp').disabled = $('radDown').disabled = !radius;
  }
  const leave = () => !unsaved || confirm('Discard this unsaved edit?');
  async function go(i) {
    if (!frames.length) return;
    if (!leave()) {
      $('timeline').value = frame;
      $('frameNo').value = frame + 1;
      return;
    }
    const token = ++rev;
    ready = unsaved = false;
    frame = Math.max(0, Math.min(Math.round(i) || 0, frames.length - 1));
    $('timeline').value = frame;
    $('frameNo').value = frame + 1;
    $('backOne').disabled = !frame;
    $('nextOne').disabled = frame === frames.length - 1;
    const t = frames[frame],
      end = frames[frame + 1] ?? clip().duration;
    set('frameInfo', 'of ' + frames.length + ' · ' + t.toFixed(4) + ' s');
    const time = t + Math.max(0, end - t) * 0.35;
    $('saveMark').disabled = $('deleteMark').disabled = true;
    if (Math.abs(video.currentTime - time) > 0.00001 || video.seeking) {
      await new Promise((ok, fail) => {
        const done = (err) => {
          clearTimeout(timer);
          video.removeEventListener('seeked', endSeek);
          err ? fail(err) : ok();
        };
        const endSeek = () => done(),
          timer = setTimeout(() => done(Error('Video seek failed. Try a different frame.')), 12000);
        video.addEventListener('seeked', endSeek);
        video.currentTime = time;
      });
    }
    if (token !== rev) return;
    area.width = video.videoWidth;
    area.height = video.videoHeight;
    area.getContext('2d').drawImage(video, 0, 0);
    ready = true;
    refresh();
  }
  async function indexClip() {
    const c = clip();
    ready = false;
    frames = [];
    show('labelClip', false);
    if (!c) {
      set('sourceInfo', 'Open a video to label any frame.');
      return;
    }
    video.pause();
    set('sourceInfo', 'Reading video timestamps…');
    const m = await import('./vendor/media.js');
    const input = new m.Input({ formats: m.ALL_FORMATS, source: new m.BlobSource(c.file) });
    const times = [];
    try {
      const tr = await input.getPrimaryVideoTrack(),
        origin = await tr.getFirstTimestamp();
      for await (const p of new m.EncodedPacketSink(tr).packets(undefined, undefined, {
        metadataOnly: true,
      })) {
        const t = p.timestamp - origin;
        if (t >= 0 && t < c.duration) times.push(t);
      }
    } finally {
      input.dispose();
    }
    frames = [...new Set(times)].sort((a, b) => a - b);
    if (!frames.length) throw Error('Cannot index the frames of this file.');
    const f = c.file,
      size = Math.min(f.size, 16384);
    // Android file pickers and renamed downloads may change the filename.
    const offsets = [0, Math.floor((f.size - size) / 2), f.size - size];
    const parts = await new Blob(offsets.map((i) => f.slice(i, i + size))).arrayBuffer();
    const key = crypto.subtle
      ? Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', parts)))
      : [f.name, f.lastModified];
    stamp = JSON.stringify([key, f.size, frames.length, video.videoWidth, video.videoHeight]);
    $('split').value = 'train';
    $('frameNo').max = frames.length;
    $('timeline').max = frames.length - 1;
    set(
      'sourceInfo',
      f.name +
        ' · ' +
        video.videoWidth +
        ' × ' +
        video.videoHeight +
        ' · ' +
        labels.filter((a) => a.key === stamp).length +
        ' previously saved',
    );
    show('labelClip', true);
    let i = frames.findIndex((t) => t > video.currentTime + 0.000001);
    await go(i < 0 ? frames.length - 1 : Math.max(0, i - 1));
  }
  async function openWorkshop() {
    if (inRun) return;
    await startup;
    video.pause();
    message();
    counts();
    modelUI();
    dialog.showModal();
    dialog.scrollTop = 0;
    lock(true);
    try {
      await indexClip();
    } finally {
      lock(false);
    }
  }
  on('improve', openWorkshop);
  if (location.hash === '#improve') openWorkshop().catch((e) => message(e.message, true));
  dialog.oncancel = (e) => {
    if (inRun || !leave()) e.preventDefault();
  };
  dialog.onclose = () => {
    rev++;
    unsaved = ready = false;
    area.width = 1;
    frames = [];
  };
  on('doneLearn', () => {
    if (leave()) dialog.close();
  });
  on('learnOpen', () => $('workFile').click());
  on(
    'workFile',
    async (e) => {
      const f = e.target.files[0];
      e.target.value = '';
      if (!f || !leave()) return;
      unsaved = false;
      lock(true);
      try {
        show('labelClip', false);
        await load(f);
        await indexClip();
        message();
      } finally {
        lock(false);
      }
    },
    'change',
  );
  on('frameNo', (e) => go(+e.target.value - 1), 'change');
  on('timeline', (e) => go(+e.target.value), 'change');
  on('nextOne', () => go(frame + 1));
  on('backOne', () => go(frame - 1));
  on('wideFrame', (e) => {
    if (inRun || !ready) return;
    message();
    const p = point(e, full);
    focus = { x: p.x * area.width, y: p.y * area.height };
    circle = null;
    unsaved = false;
    paint();
  });
  on('closeFrame', (e) => {
    if (inRun || !ready || !focus) return;
    const p = point(e, zoom);
    const x = focus.x + (p.x - 0.5) * focus.span,
      y = focus.y + (p.y - 0.5) * focus.span;
    if (x < 0 || x >= area.width || y < 0 || y >= area.height)
      throw Error('Mark points inside the source frame.');
    if (!circle || circle.r) circle = { x, y };
    else circle.r = Math.hypot(x - circle.x, y - circle.y);
    unsaved = true;
    paint();
  });
  for (const [k, d] of [
    ['radUp', 0.1],
    ['radDown', -0.1],
  ])
    on(k, () => {
      circle.r = Math.max(0.1, circle.r + d);
      unsaved = true;
      paint();
    });
  on('restartMark', () => {
    circle = null;
    unsaved = false;
    paint();
  });
  async function commit(data) {
    await dbSet('labelsV1', data);
    labels = data;
    trial = null;
    show('outcome', false);
    counts();
    if (ready) refresh();
  }
  on('saveMark', async () => {
    if (!circle?.r || !ready) return;
    if (circle.r < 1 || circle.r > Math.min(area.width, area.height) * 0.45)
      throw Error('Use a visible ball with a radius of at least 1 px.');
    lock(true);
    try {
      const row = {
        key: stamp,
        frame,
        t: frames[frame],
        circle: { ...circle },
        split: $('split').value,
        crops: await examples(circle),
      };
      await commit(labels.filter((x) => x !== current()).concat(row));
      message('Saved frame ' + (frame + 1) + '. Choose another clear frame or open another video.');
    } finally {
      lock(false);
    }
  });
  on('deleteMark', async () => {
    if (confirm('Remove this frame and its crops?')) {
      await commit(labels.filter((a) => a !== current()));
      message('Frame removed.');
    }
  });
  on('emptyMarks', async () => {
    if (confirm('Delete every saved label and crop? Installed models remain.')) {
      $('split').value = 'train';
      await commit([]);
      message('Labels cleared.');
    }
  });
  const all = () => labels.flatMap((r) => r.crops.map((c) => ({ ...c, split: r.split })));
  on('zip', async () => {
    lock(true);
    try {
      const list = [];
      for (const c of all()) {
        const [dx, dy, radius] = c.y;
        let b = '';
        for (const n of new Uint8Array(await c.png.arrayBuffer())) b += String.fromCharCode(n);
        list.push({ dx, dy, radius, split: c.split, png: btoa(b) });
      }
      download(zip(list), 'dataset.zip');
      message(
        labels.some((a) => a.split === 'val')
          ? 'Training data exported.'
          : 'Exported. Add a separate validation clip before using the Python trainer.',
      );
    } finally {
      lock(false);
    }
  });
  on('fit', async () => {
    if (unsaved) throw Error('Save or redraw your current label before training.');
    lock(true, true);
    message('Preparing model…');
    trial = null;
    show('outcome', false);
    try {
      const r = await job({
        kind: 'train',
        model: await selected(),
        examples: all(),
        gpu: $('gpu').checked,
      });
      trial = new File([r.bytes], 'personal.onnx', { type: 'application/octet-stream' });
      const err = (i) => r.before[i].toFixed(3) + ' → ' + r.after[i].toFixed(3) + ' px';
      set(
        'quality',
        (r.validation
          ? 'Validation'
          : 'Training only · Add a different validation clip before judging improvement') +
          '. Mean center error ' +
          err(0) +
          '. Mean radius error ' +
          err(1) +
          '. Measured on 64 × 64 crops. ' +
          (r.after.some((v, i) => v > r.before[i])
            ? 'At least one error increased. Consider keeping the original.'
            : 'Check on a new clip before relying on the changes.'),
      );
      show('outcome', true);
      message(
        r.backend + ' features · ' + r.examples + ' training crops · original model unchanged.',
      );
      $('outcome').scrollIntoView({ block: 'nearest' });
    } finally {
      lock(false);
    }
  });
  on('cancelLearn', () => stop());
  on('discard', () => {
    trial = null;
    show('outcome', false);
    message('Trial discarded.');
  });
  on('trialOut', () => download(trial, 'personal.onnx'));
  on('apply', async () => {
    if (
      files.trained &&
      !confirm('Replace the previous trained copy? Export it first if you want to keep both.')
    )
      return;
    await dbSet('trained', trial);
    files.trained = trial;
    choose('trained');
    message(
      'Trained copy enabled. Select it again after reopening the app. Tap Done and analyze a new clip.',
    );
  });
  return { active };
}
