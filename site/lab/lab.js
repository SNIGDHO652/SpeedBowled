import { profile, parseCameras, focalAt, clamp } from './engine.js';
import { renderReport, resetReport, followVideo } from './plots.js';
const $ = (id) => document.getElementById(id);
const video = $('video'),
  storageKey = 'speedbowled.cameras.v1';
const example = {
  name: 'Sample camera',
  id: '',
  focalPx: 1450,
  diameterCm: 7.25,
  width: 960,
  height: 540,
  hsv: [2, 211, 222],
  tolerance: [8, 46, 47],
};
let data = { speedbowled: 1, selected: null, cameras: [] },
  clip = null,
  demo = false,
  selection = null,
  url = null;
let hsvOverride = null,
  editing = null,
  auto = true,
  reference = null,
  measurement = null;
let cancelJob = null,
  model = null,
  capturing = null,
  stream = null,
  savedDataError = false;
const camera = () => (demo ? example : data.cameras.find((c) => c.id === selection));
const show = (id, yes = true) => ($(id).hidden = !yes);
const text = (id, s) => ($(id).textContent = s);
function notice(s = '', bad = false) {
  const id = $('editor').open ? 'editorError' : 'message';
  $(id).classList.toggle('bad', bad);
  text(id, s);
  show(id, !!s);
  if (s && bad) $(id).scrollIntoView({ block: 'nearest' });
}
const fail = (e) => notice(e?.message || 'Unable to open this file. Try a different file.', true);
function on(id, fn, event = 'click') {
  $(id).addEventListener(event, async (e) => {
    try {
      await fn(e);
    } catch (err) {
      fail(err);
    }
  });
}
function fileButton(button, input, fn) {
  on(button, () => $(input).click());
  on(
    input,
    (e) => {
      const f = e.target.files[0];
      e.target.value = '';
      if (f) return fn(f);
    },
    'change',
  );
}
function download(file, name) {
  const u = URL.createObjectURL(file),
    a = document.createElement('a');
  a.href = u;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(u), 10000);
}
function busy(flag, status = '') {
  $('settings').disabled = flag;
  show('working', flag);
  text('state', status);
  $('progress').removeAttribute('value');
  show('stop', !!cancelJob);
  if (flag) {
    notice();
    $('working').scrollIntoView({ block: 'nearest' });
  }
}
function invalidate() {
  resetReport();
  notice();
}
function fields(id, names, limits, values) {
  for (let i = 0; i < 3; i++) {
    const l = document.createElement('label'),
      f = document.createElement('input');
    l.textContent = names[i];
    f.type = 'number';
    f.min = 0;
    f.max = limits[i];
    f.value = values[i];
    f.step = id === 'ballHSV' ? 1 : 'any';
    f.required = true;
    l.append(f);
    $(id).append(l);
  }
}
fields('ballHSV', ['Hue 0–179', 'Sat. 0–255', 'Value 0–255'], [179, 255, 255], [0, 220, 190]);
for (const id of ['defaults', 'runTolerance'])
  fields(id, ['Hue %', 'Sat. %', 'Value %'], [100, 100, 100], [10, 40, 40]);
const inputs = (id) => [...$(id).querySelectorAll('input')];
function getValues(id) {
  return inputs(id).map((i) => {
    if (!i.checkValidity()) throw Error('Check the HSV values and tolerances.');
    return i.valueAsNumber;
  });
}
function setValues(id, list) {
  inputs(id).forEach((n, i) => (n.value = list[i]));
}
function persistenceError(s) {
  text('storageWarning', s);
  show('storageWarning');
}
try {
  const value = localStorage.getItem(storageKey);
  if (value) data = parseCameras(value);
  selection = data.selected;
} catch {
  savedDataError = true;
  persistenceError(
    'Browser storage unavailable or invalid. Changes will only last in this tab. Export a backup before leaving.',
  );
}
function persist() {
  if (savedDataError) return;
  try {
    localStorage.setItem(storageKey, JSON.stringify(data));
  } catch {
    persistenceError(
      'Camera changes are temporary. Browser storage is unavailable. Export a backup now.',
    );
  }
}
function updateSample() {
  const hsv = hsvOverride || camera()?.hsv;
  text(
    'hsvHint',
    hsv
      ? (hsvOverride ? 'Video sample' : 'Saved color') + ' · HSV ' + hsv.join(' / ')
      : 'Select a camera before sampling.',
  );
}
function updateCameras() {
  const c = camera();
  const menu = $('cameras');
  menu.replaceChildren();
  if (demo) menu.add(new Option('Sample camera · this clip only', ''));
  else if (!data.cameras.length) menu.add(new Option('No saved cameras', ''));
  for (const p of data.cameras) menu.add(new Option(p.name, p.id));
  menu.value = c?.id || '';
  menu.disabled = demo || !data.cameras.length;
  text(
    'cameraDetails',
    c
      ? c.focalPx.toFixed(2) +
          ' px · Ø ' +
          c.diameterCm +
          ' cm'
      : 'Save one profile per lens, zoom and crop.',
  );
  show('edit', !!c && !demo);
  show('delete', !!c && !demo);
  show('backup', !!data.cameras.length);
  show('add', !demo);
  show('restore', !demo);
  setValues('runTolerance', c?.tolerance || [10, 40, 40]);
  hsvOverride = null;
  updateSample();
}
function choose(id) {
  data.selected = selection = id;
  persist();
  updateCameras();
  invalidate();
}
on('cameras', (e) => choose(e.target.value), 'change');
on('backup', () =>
  download(
    new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }),
    'SpeedBowled-cameras.json',
  ),
);
fileButton('restore', 'restoreFile', async (f) => {
  if (f.size > 1048576) throw Error('Choose a camera backup up to 1 MiB.');
  const incoming = parseCameras(await f.text());
  if (!incoming.cameras.length) throw Error('This backup has no cameras.');
  const merged = [
    ...incoming.cameras,
    ...data.cameras.filter((p) => !incoming.cameras.some((c) => c.id === p.id)),
  ];
  if (merged.length > 1000) throw Error('Maximum of 1,000 profiles.');
  if (
    confirm(
      'Restore ' + incoming.cameras.length + ' profiles? Matching camera IDs will be replaced.',
    )
  ) {
    data.cameras = merged;
    choose(incoming.selected);
  }
});
on('delete', () => {
  if (!confirm('Delete ' + camera().name + ' from this browser?')) return;
  data.cameras = data.cameras.filter((c) => c.id !== selection);
  choose(data.cameras[0]?.id ?? null);
});
function waitFor(el, name, timeout = 18000) {
  return new Promise((resolve, reject) => {
    const finish = (err) => {
      clearTimeout(timer);
      el.removeEventListener(name, done);
      el.removeEventListener('error', fail);
      err ? reject(err) : resolve();
    };
    const done = () => finish(),
      fail = () =>
        finish(Error('Video could not be opened. Try H.264 MP4 or WebM in an up-to-date browser.'));
    const timer = setTimeout(fail, timeout);
    el.addEventListener(name, done);
    el.addEventListener('error', fail);
  });
}
async function job(payload) {
  if (cancelJob) throw Error('Wait for the current operation to finish.');
  const worker = new Worker('./worker.js');
  try {
    return await new Promise((resolve, reject) => {
      cancelJob = () => reject(Error('Analysis cancelled.'));
      worker.onerror = (e) =>
        reject(
          Error(e.message || 'Analysis worker failed. Reload online to refresh offline files.'),
        );
      worker.onmessage = async ({ data: m }) => {
        if (m.kind === 'progress') {
          $('progress').value = clamp((m.t - payload.start) / (payload.end - payload.start), 0, 1);
          text(
            'state',
            (m.gpu ? 'WebGPU' : 'CPU') + ' · ' + m.frames + ' frames · ' + m.t.toFixed(3) + ' s',
          );
        } else if (m.kind === 'seek') {
          try {
            if (Math.abs(video.currentTime - m.time) > 0.0001) {
              const ready = waitFor(video, 'seeked');
              video.currentTime = m.time;
              await ready;
            }
            const image = await createImageBitmap(video);
            worker.postMessage({ image }, [image]);
          } catch (e) {
            reject(e);
          }
        } else if (m.kind === 'done') resolve(m.result);
        else reject(Error(m.error));
      };
      worker.postMessage(payload);
    });
  } finally {
    worker.terminate();
    cancelJob = null;
  }
}
on('stop', () => cancelJob?.());
function mode(manual) {
  auto = !manual;
  show('measure', auto);
  show('pixels', manual);
  $('automatic').setAttribute('aria-pressed', String(auto));
  $('manual').setAttribute('aria-pressed', String(manual));
  for (const input of inputs('pixels')) {
    input.disabled = auto;
    input.required = manual;
  }
  notice();
}
function openEditor(c) {
  editing = c?.id;
  reference = measurement = null;
  $('cameraName').value = c?.name || '';
  $('diameter').value = c?.diameterCm || 7.25;
  $('focal').value = c?.focalPx || '';
  setValues('defaults', c?.tolerance || [10, 40, 40]);
  setValues('ballHSV', c?.hsv || [0, 220, 190]);
  text('editorTitle', c ? 'Edit camera' : 'Add camera');
  text('reading', '');
  $('photo').parentElement.hidden = true;
  show('current', !!clip);
  video.pause();
  $('editor').showModal();
  mode(!!c);
}
on('add', () => openEditor());
on('edit', () => openEditor(camera()));
on('closeEditor', () => $('editor').close());
$('editor').onclose = () => {
  reference = null;
  measurement = null;
  $('photo').width = 1;
};
on('manual', () => mode(true));
on('automatic', () => mode(false));
function resetMeasurement() {
  measurement = null;
  text('reading', reference ? 'Tap the ball center to calibrate.' : '');
  if (reference) $('photo').getContext('2d').putImageData(reference, 0, 0);
}
for (const id of ['diameter', 'defaults']) on(id, resetMeasurement, 'input');
function drawSource(canvas, source) {
  const w = source.videoWidth || source.width,
    h = source.videoHeight || source.height;
  if (!w || !h || w * h > 25000000) throw Error('Choose a reference up to 25 megapixels.');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, w, h);
  canvas.style.maxWidth = Math.min(10000, Math.round((420 * w) / h)) + 'px';
  return ctx.getImageData(0, 0, w, h);
}
function setReference(source) {
  notice();
  reference = drawSource($('photo'), source);
  $('photo').parentElement.hidden = false;
  resetMeasurement();
}
on('current', () => {
  video.pause();
  setReference(video);
});
fileButton('reference', 'referenceFile', async (f) => {
  if (f.type.startsWith('video/')) {
    const v = document.createElement('video'),
      u = URL.createObjectURL(f);
    v.muted = true;
    v.playsInline = true;
    v.preload = 'auto';
    try {
      const ready = waitFor(v, 'loadeddata');
      v.src = u;
      await ready;
      setReference(v);
    } finally {
      v.removeAttribute('src');
      v.load();
      URL.revokeObjectURL(u);
    }
  } else {
    if (f.size > 40 * 1024 * 1024) throw Error('Reference photos must be under 40 MiB.');
    const img = await createImageBitmap(f);
    try {
      setReference(img);
    } finally {
      img.close();
    }
  }
});
function xy(e) {
  const c = e.target,
    b = c.getBoundingClientRect();
  return {
    x: clamp(Math.floor(((e.clientX - b.left) * c.width) / b.width), 0, c.width - 1),
    y: clamp(Math.floor(((e.clientY - b.top) * c.height) / b.height), 0, c.height - 1),
  };
}
on('photo', async (e) => {
  if (!reference || cancelJob) return;
  resetMeasurement();
  notice();
  const diameter = $('diameter').valueAsNumber,
    tolerance = getValues('defaults');
  if (!(diameter >= 1 && diameter <= 50)) throw Error('Check the ball diameter in cm.');
  const snapshot = reference;
  text('reading', 'Measuring…');
  $('saveCamera').disabled = true;
  try {
    const m = await job({ kind: 'calibrate', image: reference, ...xy(e), diameter, tolerance });
    if (
      snapshot !== reference ||
      !auto ||
      diameter !== $('diameter').valueAsNumber ||
      String(getValues('defaults')) !== String(tolerance)
    )
      return;
    measurement = m;
    const ctx = $('photo').getContext('2d');
    ctx.lineWidth = Math.max(2, reference.width / 360);
    ctx.strokeStyle = '#ccff5f';
    ctx.beginPath();
    ctx.arc(m.x, m.y, m.r, 0, Math.PI * 2);
    ctx.stroke();
    $('focal').value = m.focalPx;
    setValues('ballHSV', m.hsv);
    text(
      'reading',
      m.focalPx.toFixed(2) +
        ' px focal length · ' +
        m.width +
        ' × ' +
        m.height +
        (m.circularity < 0.6
          ? ' · Irregular outline. Check the ring.'
          : ' · Check the ring before saving.'),
    );
  } catch (err) {
    text('reading', '');
    throw err;
  } finally {
    $('saveCamera').disabled = false;
  }
});
on(
  'cameraForm',
  (e) => {
    e.preventDefault();
    if (auto && !measurement)
      throw Error('Load a reference and tap the ball, or choose Enter pixels.');
    const focalPx = $('focal').valueAsNumber;
    const previous = measurement || (editing ? camera() : null);
    const referenceSize = previous?.focalPx === focalPx ? previous : null;
    const p = profile({
      id: editing || crypto.randomUUID(),
      name: $('cameraName').value,
      diameterCm: $('diameter').valueAsNumber,
      focalPx,
      width: referenceSize?.width ?? (clip ? video.videoWidth : null),
      height: referenceSize?.height ?? (clip ? video.videoHeight : null),
      hsv: getValues('ballHSV'),
      tolerance: getValues('defaults'),
    });
    if (!editing && data.cameras.length >= 1000) throw Error('Maximum of 1,000 cameras.');
    data.cameras = [p, ...data.cameras.filter((x) => x.id !== p.id)];
    $('editor').close();
    choose(p.id);
  },
  'submit',
);

function sampling(on) {
  show('picker', on);
  show('video', !!clip && !on);
  text('sample', on ? 'Cancel color sample' : 'Sample ball color');
  text(
    'tip',
    on
      ? 'Tap the center of the ball in this paused frame.'
      : 'Choose one delivery. For a better color match, pause on a clear frame and sample the ball.',
  );
}
on('sample', () => {
  if (!$('picker').hidden) return sampling(false);
  video.pause();
  drawSource($('picker'), video);
  sampling(true);
  $('picker').scrollIntoView({ block: 'nearest' });
});
on('picker', async (e) => {
  const picker = $('picker');
  const image = picker.getContext('2d').getImageData(0, 0, picker.width, picker.height);
  const request = job({ kind: 'calibrate', image, ...xy(e), colorOnly: true });
  busy(true, 'Sampling…');
  try {
    hsvOverride = (await request).hsv;
    sampling(false);
    updateSample();
    invalidate();
  } finally {
    busy(false);
  }
});
function clear() {
  invalidate();
  clip = null;
  demo = false;
  video.pause();
  video.removeAttribute('src');
  video.load();
  if (url) URL.revokeObjectURL(url);
  url = null;
  show('window', false);
  show('clear', false);
  show('empty');
  sampling(false);
  text('clipTitle', 'Video preview');
  text('clipInfo', '');
  text('tip', 'Keep the camera level and still. Use a sharp clip at normal playback speed.');
  updateCameras();
}
on('clear', clear);
async function load(f, sample = false) {
  if (f.size > 1073741824) throw Error('Choose a clip smaller than 1 GiB.');
  clear();
  busy(true, 'Opening video…');
  try {
    url = URL.createObjectURL(f);
    const ready = waitFor(video, 'loadeddata');
    video.src = url;
    await ready;
    let duration = video.duration;
    if (!Number.isFinite(duration) || !duration) {
      const m = await import('./vendor/media.js');
      const input = new m.Input({ formats: m.ALL_FORMATS, source: new m.BlobSource(f) });
      try {
        const track = await input.getPrimaryVideoTrack();
        duration = (await track.computeDuration()) - (await track.getFirstTimestamp());
      } finally {
        input.dispose();
      }
    }
    if (!Number.isFinite(duration) || duration <= 0)
      throw Error('Missing video timestamps. Try an MP4 recorded at normal speed.');
    clip = { file: f, duration };
    demo = sample;
    $('from').value = 0;
    $('to').value = duration.toFixed(5);
    text(
      'clipInfo',
      video.videoWidth + ' × ' + video.videoHeight + ' · ' + duration.toFixed(2) + ' s',
    );
    text('clipTitle', sample ? 'Synthetic practice delivery' : f.name);
    updateCameras();
    show('empty', false);
    show('window');
    show('clear');
    sampling(false);
    if (demo)
      text(
        'tip',
        'Sample calibration loaded. Select Analyze delivery to test the browser tracker.',
      );
    else if (!camera())
      text('tip', 'Add the camera used for this clip. Match the lens, zoom and crop.');
  } catch (e) {
    clear();
    throw e;
  } finally {
    busy(false);
  }
}
fileButton('open', 'videoFile', (f) => load(f));
on('example', async () => {
  const r = await fetch('./example.webm');
  if (!r.ok) throw Error('Sample unavailable. Reopen the lab online once.');
  await load(new File([await r.blob()], 'sample.webm', { type: 'video/webm' }), true);
  $('analyze').scrollIntoView({ block: 'nearest' });
});
on('setFrom', () => {
  $('from').value = video.currentTime.toFixed(5);
  invalidate();
});
on('setTo', () => {
  $('to').value = video.currentTime.toFixed(5);
  invalidate();
});
for (const id of ['from', 'to', 'runTolerance', 'gpu', 'enableModel']) on(id, invalidate, 'input');
on('analyze', async () => {
  if (!clip) throw Error('Open or record a delivery, or try the sample clip.');
  if (!camera()) throw Error('Add a camera to apply its focal length.');
  const start = $('from').valueAsNumber,
    end = $('to').valueAsNumber;
  if (!(start >= 0 && end > start && end <= clip.duration + 0.00001))
    throw Error('Choose an interval inside the video.');
  const selected = camera();
  if (selected.width === null) {
    selected.width = video.videoWidth;
    selected.height = video.videoHeight;
    persist();
  }
  const cam = {
    ...selected,
    hsv: hsvOverride || camera().hsv,
    tolerance: getValues('runTolerance'),
  };
  focalAt(cam, video.videoWidth, video.videoHeight);
  video.pause();
  video.controls = false;
  invalidate();
  sampling(false);
  const request = job({
    kind: 'analyze',
    file: clip.file,
    cam,
    start,
    end,
    gpu: $('gpu').checked,
    model: $('enableModel').checked ? model : null,
  });
  busy(true, 'Opening local tracker…');
  try {
    const result = await request;
    renderReport(result, cam.name);
    text('tip', 'Play the clip or scrub the white ball path to inspect each detection.');
    $('pathCard').scrollIntoView({ block: 'start' });
  } finally {
    video.controls = true;
    busy(false);
  }
});
if (!video.requestVideoFrameCallback)
  video.addEventListener('timeupdate', () => followVideo(video.currentTime));

function modelStore(action) {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open('speedbowled-model', 1);
    open.onupgradeneeded = () => open.result.createObjectStore('models');
    open.onerror = () => reject(open.error);
    open.onsuccess = () => {
      const db = open.result,
        tx = db.transaction('models', 'readwrite'),
        req = action(tx.objectStore('models'));
      tx.oncomplete = () => {
        db.close();
        resolve(req.result);
      };
      tx.onabort = () => {
        db.close();
        reject(tx.error);
      };
    };
  });
}
function showModel(f, enable) {
  model = f;
  show('removeModel', !!model);
  show('modelRow', !!model);
  text('modelName', 'Use ' + (f?.name || 'model'));
  $('enableModel').checked = enable;
}
modelStore((s) => s.get('refiner'))
  .then((f) => {
    if (!model) showModel(f, false);
  })
  .catch(() => {});
fileButton('chooseModel', 'model', async (f) => {
  if (f.size > 64 * 1024 ** 2 || !f.name.toLowerCase().endsWith('.onnx'))
    throw Error('Use a trusted .onnx file up to 64 MiB.');
  if (!confirm('Load this model only if you trained it or trust its source. Continue?')) return;
  const request = job({ kind: 'check', model: f });
  busy(true, 'Testing model…');
  try {
    await request;
    invalidate();
    showModel(f, true);
    try {
      await modelStore((s) => s.put(f, 'refiner'));
      notice('Model saved on this device and enabled for this session.');
    } catch {
      notice('Model enabled in this tab only. Browser storage unavailable.');
    }
  } finally {
    busy(false);
  }
});
on('removeModel', async () => {
  if (confirm('Remove the saved model from this browser?')) {
    await modelStore((s) => s.delete('refiner'));
    showModel(null, false);
    invalidate();
  }
});

function closeStream() {
  if (capturing) {
    capturing.onstop = null;
    if (capturing.state !== 'inactive') capturing.stop();
    capturing = null;
  }
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  $('live').srcObject = null;
}
const deviceKey = 'speedbowled.captureDevice';
let preferredDevice;
try {
  preferredDevice = localStorage.getItem(deviceKey);
} catch {
  // Keep the choice in memory when browser storage is disabled.
}
async function startDevice(deviceId) {
  closeStream();
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        ...(deviceId
          ? { deviceId: { exact: deviceId } }
          : preferredDevice
            ? { deviceId: { ideal: preferredDevice } }
            : { facingMode: 'environment' }),
        width: { ideal: 1920 },
        height: { ideal: 1080 },
        frameRate: { ideal: 60 },
      },
      audio: false,
    });
    if (!$('recorder').open) {
      closeStream();
      return;
    }
    $('live').srcObject = stream;
    const current = stream.getVideoTracks()[0].getSettings().deviceId;
    if (current) {
      preferredDevice = current;
      try {
        localStorage.setItem(deviceKey, current);
      } catch {
        // Session-only preference.
      }
    }
    const cameras = (await navigator.mediaDevices.enumerateDevices()).filter(
      (d) => d.kind === 'videoinput',
    );
    $('devices').replaceChildren(
      ...cameras.map(
        (d, i) =>
          new Option(d.label || 'Camera ' + (i + 1), d.deviceId, false, current === d.deviceId),
      ),
    );
    $('toggleRecord').disabled = false;
  } catch {
    closeStream();
    $('recorder').close();
    throw Error('Camera unavailable. Check camera permission or import an existing clip.');
  }
}
on('record', async () => {
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    $('capture').click();
    return;
  }
  video.pause();
  $('recorder').showModal();
  $('toggleRecord').disabled = true;
  text('toggleRecord', 'Start recording');
  $('devices').disabled = false;
  await startDevice();
});
on('devices', (e) => startDevice(e.target.value), 'change');
on(
  'capture',
  (e) => {
    const f = e.target.files[0];
    e.target.value = '';
    if (f) return load(f);
  },
  'change',
);
on('closeRecorder', () => $('recorder').close());
$('recorder').onclose = closeStream;
window.addEventListener('pagehide', closeStream);
on('toggleRecord', () => {
  if (capturing) {
    $('toggleRecord').disabled = true;
    capturing.stop();
    return;
  }
  const parts = [];
  const recorder = new MediaRecorder(stream);
  recorder.ondataavailable = (e) => {
    if (e.data.size) parts.push(e.data);
  };
  recorder.onstop = () => {
    const mime = recorder.mimeType.split(';')[0] || 'video/webm';
    $('recorder').close();
    closeStream();
    load(
      new File(parts, 'Delivery.' + (mime.includes('mp4') ? 'mp4' : 'webm'), { type: mime }),
    ).catch(fail);
  };
  recorder.start();
  capturing = recorder;
  $('devices').disabled = true;
  text('toggleRecord', 'Stop and use clip');
});
on('guideBtn', () => {
  show('guide', $('guide').hidden);
  if (!$('guide').hidden) $('guide').scrollIntoView({ block: 'start' });
});
on('closeGuide', () => show('guide', false));
if (location.hash === '#guide') show('guide');
updateCameras();
let installPrompt;
window.addEventListener('beforeinstallprompt', (e) => {
  e.preventDefault();
  installPrompt = e;
  show('install');
});
on('install', async () => {
  await installPrompt.prompt();
  installPrompt = null;
  show('install', false);
});
async function offline() {
  if (!('serviceWorker' in navigator)) throw Error();
  await navigator.serviceWorker.register('../sw.js');
  const slow = setTimeout(
    () => text('offline', 'Offline files pending · reconnect and reload'),
    45000,
  );
  const reg = await navigator.serviceWorker.ready;
  const channel = new MessageChannel();
  channel.port1.onmessage = (e) => {
    clearTimeout(slow);
    channel.port1.close();
    text('offline', e.data ? 'Offline ready' : 'Open online to cache');
    $('offline').classList.toggle('ready', e.data);
  };
  reg.active.postMessage('check', [channel.port2]);
}
offline().catch(() => text('offline', 'Offline cache unavailable'));
