import { clamp, needsRestitutionWarning, summarize } from './engine.js';
const $ = (id) => document.getElementById(id);
const fmt = (value, n = 1) => (Number.isFinite(value) ? value.toFixed(n) : '—');
const signed = (x) => (x > 0.049 ? '+' + fmt(x) : fmt(x));
let result = null,
  active = 0,
  plots = [],
  frame = 0,
  playing = false;
function stop() {
  playing = false;
  cancelAnimationFrame(frame);
  $('playTrail').textContent = '▶︎ Replay';
}
function find(t) {
  const rows = result.rows;
  let lo = 0,
    hi = rows.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (rows[mid].t < t) lo = mid + 1;
    else hi = mid;
  }
  return lo > 0 && t - rows[lo - 1].t < rows[lo].t - t ? lo - 1 : lo;
}
function same(a, b) {
  return a && b && a.track === b.track && b.frame === a.frame + 1 && Math.abs(b.t - a.t) < 0.25;
}
function paintPath() {
  const { w, h, rows } = result,
    c = $('trail'),
    p = rows[active];
  const scale = Math.min((c.parentElement.clientWidth - 2) / w, 270 / h);
  if (scale <= 0) return;
  const dpr = Math.min(3, devicePixelRatio);
  c.width = Math.round(w * scale * dpr);
  c.height = Math.round(h * scale * dpr);
  c.style.width = w * scale + 'px';
  c.style.height = h * scale + 'px';
  const ctx = c.getContext('2d');
  ctx.scale(c.width / w, c.height / h);
  ctx.fillStyle = 'white';
  ctx.fillRect(0, 0, w, h);
  const ring = (b, r, fill) => {
    ctx.beginPath();
    ctx.arc(b.x, b.y, r, 0, 2 * Math.PI);
    fill ? ctx.fill() : ctx.stroke();
  };
  for (let i = 0; i <= active; i++) {
    const a = rows[i - 1],
      b = rows[i];
    ctx.lineWidth = 0.95 / scale;
    ctx.strokeStyle = 'rgba(0,114,100,' + (0.15 + (0.42 * i) / Math.max(active, 1)) + ')';
    ring(b, b.r, false);
    if (same(a, b)) {
      ctx.strokeStyle = '#067067';
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }
    ctx.fillStyle = '#0b665e';
    ring(b, 1.1 / scale, true);
  }
  ctx.strokeStyle = '#d53f25';
  ctx.fillStyle = '#ef452824';
  ctx.lineWidth = 1.8 / scale;
  ring(p, p.r, true);
  ring(p, p.r, false);
  ctx.fillStyle = '#d53f25';
  ring(p, 2.3 / scale, true);
  $('stamp').textContent = fmt(p.t, 3) + ' s';
  $('position').textContent =
    'Center (' + fmt(p.x) + ', ' + fmt(p.y) + ') px  ·  Radius ' + fmt(p.r, 2) + ' px';
}
function cursor(index, seek = false) {
  active = index;
  $('time').value = index;
  paintPath();
  plots.forEach((f) => f());
  if (seek) {
    const video = $('video');
    video.pause();
    const p = result.rows[index];
    video.currentTime = p.t + Math.min(0.001, (result.rows[index + 1]?.t - p.t || 0.01) / 3);
  }
}
export function followVideo(t) {
  if (result && !playing && !$('video').paused) {
    const next = find(t);
    if (active !== next) cursor(next);
  }
}
const preview = $('video');
let videoCallback = null;
preview.addEventListener('play', () => {
  if (!result) return;
  stop();
  if (preview.currentTime >= result.rows.at(-1).t) preview.currentTime = result.rows[0].t;
  if (preview.requestVideoFrameCallback) {
    const sync = (_, metadata) => {
      if (!result || preview.paused) return;
      followVideo(metadata.mediaTime);
      videoCallback = preview.requestVideoFrameCallback(sync);
    };
    videoCallback = preview.requestVideoFrameCallback(sync);
  }
});
preview.addEventListener('pause', () => {
  if (videoCallback !== null) preview.cancelVideoFrameCallback(videoCallback);
  videoCallback = null;
});
preview.addEventListener('seeked', () => {
  if (result && preview.paused && !playing) {
    const index = find(preview.currentTime);
    if (index !== active) cursor(index);
  }
});
$('time').oninput = () => {
  stop();
  cursor(+$('time').value, true);
};
$('trail').onclick = (e) => {
  if (!result) return;
  const b = e.target.getBoundingClientRect(),
    x = ((e.clientX - b.left) * result.w) / b.width,
    y = ((e.clientY - b.top) * result.h) / b.height;
  let best = Infinity,
    closest = active;
  result.rows.forEach((p, i) => {
    const d = (p.x - x) ** 2 + (p.y - y) ** 2;
    if (d < best) {
      best = d;
      closest = i;
    }
  });
  stop();
  cursor(closest, true);
};
$('playTrail').onclick = () => {
  if (playing) {
    stop();
    cursor(active, true);
    return;
  }
  if (!result) return;
  $('video').pause();
  playing = true;
  $('playTrail').textContent = 'Ⅱ Pause';
  const rows = result.rows,
    start = performance.now(),
    first = rows[0].t,
    last = rows.at(-1).t;
  const replay = (now) => {
    if (!playing || !result) return;
    const t = first + ((now - start) / 1000) * Math.min(1, (last - first) / 3);
    const next = find(t);
    if (next !== active) cursor(next, true);
    if (t >= last) stop();
    else frame = requestAnimationFrame(replay);
  };
  frame = requestAnimationFrame(replay);
};
function metric(label, key, unit, color) {
  const rows = result.rows,
    valid = rows.filter((p) => Number.isFinite(p[key]));
  const el = document.createElement('article');
  el.className = 'card metric';
  el.innerHTML =
    '<h3></h3><strong></strong><span class="unit"></span><p class="note limits"></p><canvas class="chart"></canvas><div class="note value"></div><button class="quiet" hidden>Clear range</button>';
  $('metrics').append(el);
  el.querySelector('h3').textContent = label;
  el.querySelector('.unit').textContent = unit + ' avg';
  const canvas = el.querySelector('canvas'),
    reset = el.querySelector('button');
  canvas.setAttribute('aria-label', label + ' over time');
  let start = null,
    end = null,
    drag = false;
  const display = key === 'swing' ? signed : (x) => fmt(x);
  const stats = summarize(valid.map((p) => p[key]));
  const min = Math.min(0, stats?.min ?? 0),
    max = Math.max(0.001, stats?.max ?? 0);
  const first = rows[0].t,
    last = rows.at(-1).t;
  function update() {
    const inRange = valid.filter(
      (p) =>
        (key !== 'speed' || !p.nearBounce) &&
        (start === null || (p.t >= Math.min(start, end) && p.t <= Math.max(start, end))),
    );
    const s = summarize(inRange.map((p) => p[key]));
    el.querySelector('strong').textContent = display(s?.avg);
    el.querySelector('.limits').textContent = s
      ? 'Min ' + display(s.min) + '  ·  Max ' + display(s.max) + '  ·  ' + s.n + ' samples'
      : stats
        ? 'No eligible samples in range'
        : 'More continuous detections needed';
    reset.hidden = start === null;
  }
  function draw() {
    const w = canvas.clientWidth,
      h = canvas.clientHeight,
      dpr = Math.min(devicePixelRatio, 3);
    if (!w || !h) return;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const c = canvas.getContext('2d');
    c.scale(dpr, dpr);
    const x = (t) => 3 + ((t - first) * (w - 6)) / (last - first),
      y = (v) => h - 24 - ((h - 36) * (v - min)) / (max - min);
    const line = (x1, y1, x2, y2, style) => {
      c.strokeStyle = style;
      c.beginPath();
      c.moveTo(x1, y1);
      c.lineTo(x2, y2);
      c.stroke();
    };
    if (start !== null) {
      c.fillStyle = '#e9f9bc';
      c.fillRect(x(start), 4, x(end) - x(start), h - 24);
    }
    for (let i = 0; i <= 4; i++)
      line(0, y(min + ((max - min) * i) / 4), w, y(min + ((max - min) * i) / 4), '#e6ecea');
    line(0, y(0), w, y(0), '#a4b7ae');
    c.fillStyle = '#4b6460';
    c.font = '11px Manrope, sans-serif';
    c.fillText(fmt(first, 2) + ' s', 0, h - 4);
    c.textAlign = 'right';
    c.fillText(fmt(last, 2) + ' s', w, h - 4);
    c.setLineDash([3, 4]);
    for (const b of result.bounces) line(x(b.t), 0, x(b.t), h - 20, '#c14b31');
    c.setLineDash([]);
    c.lineWidth = 2;
    c.strokeStyle = color;
    c.beginPath();
    let prev;
    for (const p of rows) {
      if (!Number.isFinite(p[key])) {
        prev = null;
        continue;
      }
      if (same(prev, p)) c.lineTo(x(p.t), y(p[key]));
      else c.moveTo(x(p.t), y(p[key]));
      prev = p;
    }
    c.stroke();
    const p = rows[active];
    c.lineWidth = 1;
    line(x(p.t), 0, x(p.t), h - 20, '#798d88');
    if (Number.isFinite(p[key])) {
      c.fillStyle = color;
      c.beginPath();
      c.arc(x(p.t), y(p[key]), 4, 0, Math.PI * 2);
      c.fill();
    }
    el.querySelector('.value').textContent =
      fmt(p.t, 3) + ' s   ·   ' + display(p[key]) + ' ' + unit;
  }
  const index = (e) =>
    find(
      first +
        (last - first) *
          clamp(
            (e.clientX - canvas.getBoundingClientRect().left - 3) / (canvas.clientWidth - 6),
            0,
            1,
          ),
    );
  canvas.onpointerdown = (e) => {
    stop();
    canvas.setPointerCapture(e.pointerId);
    drag = true;
    const i = index(e);
    start = end = rows[i].t;
    update();
    cursor(i, true);
  };
  canvas.onpointermove = (e) => {
    if (!result) return;
    const i = index(e);
    if (drag) {
      end = rows[i].t;
      update();
      cursor(i, true);
    } else if (e.pointerType === 'mouse' && !playing && $('video').paused) cursor(i);
  };
  canvas.onpointerup =
    canvas.onpointercancel =
    canvas.onlostpointercapture =
      () => {
        if (!drag) return;
        drag = false;
        if (start === end) {
          start = end = null;
          update();
          draw();
        }
      };
  reset.onclick = () => {
    start = end = null;
    update();
    draw();
  };
  update();
  plots.push(draw);
}
window.addEventListener('resize', () => {
  if (result) cursor(active);
});
export function resetReport() {
  stop();
  plots = [];
  result = null;
  $('pathCard').hidden = $('results').hidden = true;
  $('metrics').replaceChildren();
  $('events').replaceChildren();
}
export function renderReport(r, name) {
  resetReport();
  result = r;
  $('source').textContent = name + ' · ' + fmt(r.f, 1) + ' px';
  $('pathCard').hidden = $('results').hidden = false;
  $('time').max = r.rows.length - 1;
  const backend = r.gpuFrames === r.frames ? 'WebGPU' : r.gpuFrames ? 'WebGPU + CPU' : 'CPU';
  $('tracking').textContent =
    r.rows.length +
    ' / ' +
    r.frames +
    ' frames tracked · ' +
    backend +
    ' · ' +
    fmt(r.elapsed, 2) +
    ' s processing' +
    (r.neuralBackend
      ? ' · CNN ' + r.neuralBackend + ' · ' + r.refined + ' ONNX refinements'
      : ' · CV only') +
    (r.decoded ? '' : ' · Browser seek fallback') +
    '. Tap or hover to inspect. Drag a chart to summarize a time range.';
  const warnings = [];
  if (r.modelWarning || r.neuralBackend === 'CV only')
    warnings.push('Model unavailable. Continued with OpenCV.');
  if (r.gpuNote) warnings.push('WebGPU unavailable or interrupted. The CPU finished the analysis.');
  if (r.rows.length / r.frames < 0.55 || !r.rows.some((p) => p.speed != null && !p.nearBounce))
    warnings.push(
      'Limited reliable data. Check the path, ball color, exposure and timing before using these estimates.',
    );
  if (r.rows.some((p) => p.r < 4))
    warnings.push(
      'The ball is very small in some frames. A higher resolution can reduce depth error.',
    );
  $('warning').textContent = warnings.join(' ');
  $('warning').hidden = !warnings.length;
  metric('Speed', 'speed', 'km/h', '#006b5b');
  metric('Horizontal swing', 'swing', '°/s', '#365f9c');
  const events = $('events');
  $('bounceHelp').hidden = !r.bounces.length;
  if (!r.bounces.length) events.textContent = 'No clear bounce detected.';
  for (const [i, b] of r.bounces.entries()) {
    const event = $('bounce').content.cloneNode(true);
    const button = event.querySelector('button');
    button.textContent = 'Bounce ' + (i + 1) + ' · ' + fmt(b.t, 3) + ' s';
    button.onclick = () => {
      stop();
      cursor(b.index, true);
      $('pathCard').scrollIntoView({ block: 'center' });
    };
    event.querySelector('.vertical').textContent =
      'Vertical speed · ' +
      fmt(b.verticalBefore, 2) +
      ' m/s before → ' +
      fmt(b.verticalAfter, 2) +
      ' m/s after';
    event.querySelector('.lateral').textContent =
      b.lateralDeg === null ? '—' : signed(b.lateralDeg) + '°';
    event.querySelector('.restitution').textContent = fmt(b.e, 3);
    event.querySelector('.restitution-warning').hidden = !needsRestitutionWarning(b.e);
    event.querySelector('.drop').textContent = fmt(b.dropPct) + '%';
    events.append(event);
  }
  cursor(r.rows.length - 1, true);
}
$('csv').onclick = () => {
  if (!result) return;
  const rows = [
    'time_s,center_x_px,center_y_px,radius_px,speed_kmh,signed_swing_deg_s,near_bounce,track,' +
      'vertical_speed_before_mps,vertical_speed_after_mps,lateral_movement_deg,' +
      'coefficient_of_restitution,bounce_drop_pct',
  ];
  const impacts = new Map(result.bounces.map((b) => [b.index, b]));
  for (const [i, p] of result.rows.entries()) {
    const b = impacts.get(i);
    rows.push(
      [
        p.t,
        p.x,
        p.y,
        p.r,
        p.speed,
        p.swing,
        +p.nearBounce,
        p.track,
        b?.verticalBefore,
        b?.verticalAfter,
        b?.lateralDeg,
        b?.e,
        b?.dropPct,
      ].join(','),
    );
  }
  const a = document.createElement('a'),
    url = URL.createObjectURL(new Blob([rows.join('\r\n')], { type: 'text/csv' }));
  a.href = url;
  a.download = 'speedbowled-delivery.csv';
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
};
