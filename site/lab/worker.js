// Dedicated worker. The main thread can cancel even during native WASM work.
importScripts('./vendor/opencv.js');
const ready = Promise.all([self.cv, import('./engine.js'), import('./gpu.js')]);
const even = (x) => (x % 1 === 0.5 ? 2 * Math.round(x / 2) : Math.round(x));
const tolerances = (cam) => cam.tolerance.map((v, i) => even((v * (i ? 255 : 179)) / 100));
function pool() {
  const objects = [];
  return {
    own(x) {
      objects.push(x);
      return x;
    },
    free() {
      for (const x of objects.reverse()) x.delete();
    },
  };
}
function colorAt(hsv, x, y) {
  let a = 0,
    b = 0;
  const s = [],
    v = [],
    d = hsv.data;
  for (let j = Math.max(0, y - 4); j <= Math.min(y + 4, hsv.rows - 1); j++)
    for (let i = Math.max(0, x - 4); i <= Math.min(x + 4, hsv.cols - 1); i++) {
      const n = (j * hsv.cols + i) * 3,
        angle = (d[n] * Math.PI) / 90;
      a += Math.sin(angle);
      b += Math.cos(angle);
      s.push(d[n + 1]);
      v.push(d[n + 2]);
    }
  const middle = (arr) => {
    arr.sort((a, b) => a - b);
    return even((arr[(arr.length - 1) >> 1] + arr[arr.length >> 1]) / 2);
  };
  return [even((Math.atan2(a, b) * 90) / Math.PI + 180) % 180, middle(s), middle(v)];
}
function cpuMask(hsv, mask, [h, s, v], [dh, ds, dv]) {
  const src = hsv.data,
    out = mask.data;
  for (let i = 0, j = 0; i < out.length; i++, j += 3) {
    const diff = Math.abs(src[j] - h);
    out[i] =
      Math.min(diff, 180 - diff) <= dh &&
      Math.abs(src[j + 1] - s) <= ds &&
      Math.abs(src[j + 2] - v) <= dv
        ? 255
        : 0;
  }
}
function cleanMask(cv, p) {
  const open = p.own(cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(3, 3)));
  const close = p.own(cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(5, 5)));
  return (mask) => {
    cv.morphologyEx(mask, mask, cv.MORPH_OPEN, open);
    cv.morphologyEx(mask, mask, cv.MORPH_CLOSE, close);
  };
}
function calibration(cv, { image, x, y, diameter, tolerance, colorOnly }) {
  const p = pool(),
    { width: w, height: h } = image;
  try {
    const rgba = p.own(cv.matFromImageData(image)),
      rgb = p.own(new cv.Mat()),
      hsvMat = p.own(new cv.Mat());
    cv.cvtColor(rgba, rgb, cv.COLOR_RGBA2RGB);
    cv.cvtColor(rgb, hsvMat, cv.COLOR_RGB2HSV);
    const hsv = colorAt(hsvMat, x, y);
    if (colorOnly) return { hsv };
    const mask = p.own(new cv.Mat(h, w, cv.CV_8U));
    cpuMask(hsvMat, mask, hsv, tolerances({ tolerance }));
    cleanMask(cv, p)(mask);
    const labels = p.own(new cv.Mat()),
      stats = p.own(new cv.Mat()),
      centers = p.own(new cv.Mat());
    const count = cv.connectedComponentsWithStats(mask, labels, stats, centers, 8, cv.CV_32S);
    let id = labels.intAt(y, x);
    if (!id) {
      let nearest = Infinity;
      for (let i = 1; i < count; i++) {
        if (stats.intAt(i, cv.CC_STAT_AREA) < 6) continue;
        const dist = Math.hypot(centers.doubleAt(i, 0) - x, centers.doubleAt(i, 1) - y);
        if (dist < nearest) {
          nearest = dist;
          id = i;
        }
      }
    }
    if (!id) throw Error('No ball found. Tap inside the ball or adjust the color tolerance.');
    const ids = labels.data32S,
      d = mask.data;
    for (let i = 0; i < d.length; i++) d[i] = ids[i] === id ? 255 : 0;
    const contours = p.own(new cv.MatVector());
    cv.findContours(mask, contours, p.own(new cv.Mat()), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE);
    if (!contours.size()) throw Error('No contour. Try a clearer reference.');
    const contour = p.own(contours.get(0)),
      area = cv.contourArea(contour),
      per = cv.arcLength(contour, true);
    const { center, radius } = cv.minEnclosingCircle(contour);
    const r = 0.65 * radius + 0.35 * Math.sqrt(Math.max(1, area) / Math.PI) + 0.35;
    if (r <= 1 || area > w * h * 0.65)
      throw Error('The region is too small or covers most of the image. Check the ball color.');
    return {
      hsv,
      x: center.x,
      y: center.y,
      r,
      focalPx: (2 * r) / (diameter / 100),
      width: w,
      height: h,
      circularity: (4 * Math.PI * area) / (per * per),
    };
  } finally {
    p.free();
  }
}
function predict(cv, net, rgb) {
  const p = pool();
  try {
    const blob = p.own(
      cv.blobFromImage(rgb, 1 / 255, new cv.Size(64, 64), new cv.Scalar(), false, false),
    );
    net.setInput(blob);
    const out = p.own(net.forward()),
      values = Array.from(out.data32F);
    if (![3, 4].includes(values.length) || !values.every(Number.isFinite))
      throw Error('Expected three or four finite outputs.');
    return values;
  } finally {
    p.free();
  }
}
// A model may only score and refine existing CV candidates. Fail open to CV.
async function createNetwork(cv, job, p) {
  const { tensors, fit, project } = await import('./learning.js');
  const bytes = new Uint8Array(await job.model.arrayBuffer());
  const net = p.own(cv.readNetFromONNX1(bytes));
  const outputs = predict(cv, net, p.own(cv.Mat.zeros(64, 64, cv.CV_8UC3))).length;
  let gpu = null,
    w = null,
    verified = false,
    disabled = false,
    failed = false;
  try {
    w = tensors(bytes);
  } catch {}
  if (job.gpu && w)
    try {
      gpu = await (await import('./neural-gpu.js')).accelerator(w);
    } catch {
      failed = true;
    }
  function close() {
    gpu?.close();
    gpu = null;
  }
  async function run(rgb, hidden = false) {
    const local = pool();
    try {
      const blob = local.own(
        cv.blobFromImage(rgb, 1 / 255, new cv.Size(64, 64), new cv.Scalar(), false, false),
      );
      const cpu = () => {
        net.setInput(blob);
        return Array.from(local.own(net.forward()).data32F);
      };
      const same = (a, b) =>
        a.length === b.length &&
        a.every((x, i) => Number.isFinite(x) && Math.abs(x - b[i]) < 0.0006);
      if (gpu) {
        try {
          const x = await gpu.features(blob.data32F);
          const out = project(w, x);
          if (!verified && !same(cpu(), out)) throw Error('Different ONNX graph');
          verified = true;
          return hidden ? x : out;
        } catch {
          close();
          failed = true;
        }
      }
      if (!hidden) return cpu();
      net.setInput(blob);
      const x = Array.from(local.own(net.forward('onnx_node!/8/Relu')).data32F);
      if (x.length !== 64 || !same(cpu(), project(w, x)))
        throw Error('This output layer is not compatible with SpeedBowled training.');
      return x;
    } finally {
      local.free();
    }
  }
  async function refine(ctx, c, width, height) {
    if (disabled) return;
    const side = Math.max(16, Math.round(4 * c.r)),
      l = Math.round(c.x - side / 2),
      t = Math.round(c.y - side / 2);
    if (l < 0 || t < 0 || l + side > width || t + side > height) return;
    const local = pool();
    try {
      const rgba = local.own(cv.matFromImageData(ctx.getImageData(l, t, side, side))),
        rgb = local.own(new cv.Mat());
      cv.cvtColor(rgba, rgb, cv.COLOR_RGBA2RGB);
      const pred = await run(rgb);
      const [dx, dy, r, logit] = pred;
      if (
        !pred.every(Number.isFinite) ||
        Math.abs(dx) > 0.25 ||
        Math.abs(dy) > 0.25 ||
        r < 0.025 ||
        r > 0.49 ||
        r * side < c.r * 0.4 ||
        r * side > c.r * 1.6
      )
        return;
      const confidence = logit === undefined ? 1 : 1 / (1 + Math.exp(-logit));
      if (confidence < 0.65) return;
      // Bound changes and retain the measured CV circle in the estimate.
      const mix = 0.45 * confidence;
      return {
        bonus: outputs === 4 ? 1.25 * confidence : 0,
        circle: {
          x: c.x + mix * (l + (0.5 + dx) * side - c.x),
          y: c.y + mix * (t + (0.5 + dy) * side - c.y),
          r: c.r + mix * (r * side - c.r),
        },
      };
    } catch {
      disabled = true;
      close();
    } finally {
      local.free();
    }
  }
  async function train() {
    if (!w)
      throw Error(
        'To train, select the starter or an ONNX file exported by SpeedBowled’s trainer. This custom graph supports analysis only.',
      );
    const samples = [];
    for (const row of job.examples) {
      const image = await createImageBitmap(row.png);
      const local = pool();
      try {
        const canvas = new OffscreenCanvas(64, 64),
          ctx = canvas.getContext('2d');
        ctx.drawImage(image, 0, 0, 64, 64);
        const rgba = local.own(cv.matFromImageData(ctx.getImageData(0, 0, 64, 64))),
          rgb = local.own(new cv.Mat());
        cv.cvtColor(rgba, rgb, cv.COLOR_RGBA2RGB);
        samples.push({ x: await run(rgb, true), y: row.y, split: row.split });
        if (samples.length % 5 === 0)
          postMessage({ kind: 'training', done: samples.length, total: job.examples.length });
      } finally {
        local.free();
        image.close();
      }
    }
    const result = fit(bytes, w, samples);
    const check = p.own(cv.readNetFromONNX1(result.bytes));
    predict(cv, check, p.own(cv.Mat.zeros(64, 64, cv.CV_8UC3)));
    return { ...result, backend: gpu ? 'WebGPU' : 'CPU' };
  }
  return {
    outputs,
    refine,
    train,
    close,
    get backend() {
      return disabled ? 'CV only' : gpu ? 'WebGPU' : 'CPU';
    },
    get fallback() {
      return failed;
    },
  };
}
function tracker(cv, scope) {
  const clean = cleanMask(cv, scope);
  const kernel = scope.own(cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(3, 3)));
  let prior = null,
    miss = 0,
    vx = 0,
    vy = 0,
    track = 0;
  return async (mask, motion, t, net, canvas) => {
    const ranked = [];
    const p = pool();
    try {
      clean(mask);
      if (motion) cv.dilate(motion, motion, kernel);
      const contours = p.own(new cv.MatVector());
      cv.findContours(
        mask,
        contours,
        p.own(new cv.Mat()),
        cv.RETR_EXTERNAL,
        cv.CHAIN_APPROX_SIMPLE,
      );
      let best,
        highest = -Infinity;
      if (prior && t - prior.t > 0.25) {
        track++;
        prior = null;
        vx = vy = 0;
      }
      for (let i = 0; i < contours.size(); i++) {
        const contour = contours.get(i);
        try {
          const area = cv.contourArea(contour);
          if (area < 5) continue;
          const box = cv.boundingRect(contour),
            ratio = Math.min(box.width, box.height) / Math.max(box.width, box.height);
          if (ratio < 0.42) continue;
          const per = cv.arcLength(contour, true),
            circ = (4 * Math.PI * area) / (per * per);
          const {
            center: { x, y },
            radius: r,
          } = cv.minEnclosingCircle(contour);
          if (r < 1.5 || r > Math.min(mask.cols, mask.rows) * 0.32 || (r >= 4 && circ < 0.43))
            continue;
          let moving = 1;
          if (motion) {
            const region = motion.roi(box);
            try {
              moving = cv.countNonZero(region) / (box.width * box.height);
            } finally {
              region.delete();
            }
            if (moving < 0.01) continue;
          }
          let score = ratio + moving + circ + Math.min(1, area / 300);
          if (prior) {
            const dt = t - prior.t,
              dx = x - prior.x - vx * dt,
              dy = y - prior.y - vy * dt;
            const dist = Math.hypot(dx, dy),
              limit = Math.max(30, 10 * r, 4 * Math.hypot(vx, vy) * dt),
              size = r / prior.r;
            if (dist > limit || size < 0.35 || size > 2.8) continue;
            score +=
              4 * (1 - dist / limit) +
              2 * Math.max(0, 1 - Math.abs(Math.log(size)) / Math.log(2.8));
          }
          ranked.push({ score, circle: { x, y, r, track, t } });
          ranked.sort((a, b) => b.score - a.score);
          if (ranked.length > 3) ranked.pop();
        } finally {
          contour.delete();
        }
      }
      for (const { score, circle } of ranked) {
        if (best && (!net || net.outputs === 3 || score + 1.25 <= highest)) break;
        const ml = net && (await net.refine(canvas.getContext('2d'), circle, mask.cols, mask.rows));
        if (score + (ml?.bonus ?? 0) > highest) {
          highest = score + (ml?.bonus ?? 0);
          best = { ...circle, ...ml?.circle, assisted: !!ml };
        }
      }
      if (!best) {
        if (++miss > 8) {
          prior = null;
          track++;
          miss = vx = vy = 0;
        }
      } else {
        if (prior) {
          vx = 0.35 * vx + (0.65 * (best.x - prior.x)) / (t - prior.t);
          vy = 0.35 * vy + (0.65 * (best.y - prior.y)) / (t - prior.t);
        }
        prior = best;
        miss = 0;
      }
      return best;
    } finally {
      p.free();
    }
  };
}

// Fallback for browsers with a video element but without a WebCodecs decoder.
// Request frames at packet midpoints rather than assuming a frame rate.
async function* bySeeking(media, track, start, end, origin, w, h) {
  const times = [];
  const packets = new media.EncodedPacketSink(track);
  for await (const p of packets.packets(undefined, undefined, { metadataOnly: true })) {
    if (p.timestamp >= start - 1e-6 && p.timestamp < end - 1e-6)
      times.push([p.timestamp, p.duration]);
    if (p.timestamp > end + 3) break;
    if (times.length > 6000) throw Error('Trim the window to 6,000 frames or fewer.');
  }
  times.sort((a, b) => a[0] - b[0]);
  const canvas = new OffscreenCanvas(w, h),
    ctx = canvas.getContext('2d');
  for (const [timestamp, duration] of times) {
    const image = await new Promise((resolve, reject) => {
      self.onmessage = ({ data }) => (data.error ? reject(Error(data.error)) : resolve(data.image));
      postMessage({ kind: 'seek', time: timestamp - origin + Math.max(0, duration) * 0.45 });
    });
    try {
      ctx.drawImage(image, 0, 0, w, h);
    } finally {
      image.close();
    }
    yield { canvas, timestamp };
  }
}
async function analyze(cv, metrics, gpuMasks, job, net) {
  const media = await import('./vendor/media.js');
  const { file, start, end, cam } = job;
  const input = new media.Input({ formats: media.ALL_FORMATS, source: new media.BlobSource(file) });
  const p = pool();
  let gpu = null;
  try {
    const track = await input.getPrimaryVideoTrack();
    if (!track) throw Error('No video track in this file.');
    const w = await track.getDisplayWidth(),
      h = await track.getDisplayHeight();
    const origin = await track.getFirstTimestamp();
    metrics.focalAt(cam, w, h);
    if (w * h > 9000000) throw Error('Use a clip up to 4K or downscale it with the same crop.');
    const mask = p.own(new cv.Mat(h, w, cv.CV_8U)),
      motion = p.own(new cv.Mat(h, w, cv.CV_8U));
    const next = tracker(cv, p),
      points = [],
      tol = tolerances(cam);
    let gpuFrames = 0,
      frames = 0,
      refined = 0,
      cpu = null,
      lastTime = -Infinity,
      gpuNote = '';
    if (job.gpu) {
      try {
        gpu = await gpuMasks(w, h, cam.hsv, tol);
      } catch (e) {
        gpuNote = e.message;
        console.warn('CPU fallback', e);
      }
    }
    const decoded =
      typeof VideoDecoder !== 'undefined' && (await track.canDecode().catch(() => false));
    const stream = decoded
      ? new media.CanvasSink(track, { poolSize: 2 }).canvases(start + origin, end + origin)
      : bySeeking(media, track, start + origin, end + origin, origin, w, h);
    const began = performance.now();
    for await (const { canvas, timestamp } of stream) {
      const t = timestamp - origin;
      if (t < start - 1e-6 || t >= end - 1e-6 || t <= lastTime) continue;
      if (frames >= 6000) throw Error('Choose a shorter window of at most 6,000 frames.');
      if (w !== canvas.width || h !== canvas.height)
        throw Error('The video changes resolution. Use a fixed frame size.');
      lastTime = t;
      let hasPrevious = frames > 0;
      if (gpu) {
        try {
          await gpu.classify(canvas, mask.data, motion.data);
          gpuFrames++;
        } catch (e) {
          gpu.close();
          gpu = null;
          gpuNote = e.message;
          console.warn('CPU fallback', e);
        }
      }
      if (!gpu) {
        if (!cpu) {
          cpu = {
            rgba: p.own(new cv.Mat(h, w, cv.CV_8UC4)),
            rgb: p.own(new cv.Mat()),
            hsv: p.own(new cv.Mat()),
            gray: p.own(new cv.Mat()),
            prev: p.own(new cv.Mat()),
          };
          hasPrevious = false;
        }
        const { rgba, rgb, hsv, gray, prev } = cpu;
        const pixels = canvas.getContext('2d').getImageData(0, 0, w, h).data;
        rgba.data.set(pixels);
        cv.cvtColor(rgba, rgb, cv.COLOR_RGBA2RGB);
        cv.cvtColor(rgb, hsv, cv.COLOR_RGB2HSV);
        cpuMask(hsv, mask, cam.hsv, tol);
        cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY);
        if (hasPrevious) {
          cv.absdiff(gray, prev, motion);
          cv.threshold(motion, motion, 9, 255, cv.THRESH_BINARY);
        }
        cpu.gray = prev;
        cpu.prev = gray;
      }
      const c = await next(mask, hasPrevious ? motion : null, t, net, canvas);
      if (c) {
        if (c.assisted) refined++;
        points.push({ ...c, frame: frames });
      }
      if (++frames % 4 === 1) postMessage({ kind: 'progress', t, frames, gpu: !!gpu });
    }
    return {
      ...metrics.report(points, frames, w, h, cam),
      gpuFrames,
      gpuNote,
      neuralBackend: net?.backend,
      modelWarning: job.model && !net,
      decoded,
      refined,
      elapsed: (performance.now() - began) / 1000,
    };
  } finally {
    gpu?.close();
    p.free();
    input.dispose();
  }
}
self.onmessage = async ({ data: job }) => {
  const p = pool();
  let net;
  try {
    const [cv, metrics, { gpuMasks }] = await ready;
    if (job.model) {
      try {
        net = await createNetwork(cv, job, p);
      } catch (e) {
        if (job.kind !== 'analyze')
          throw Error('Model check failed. Use a trusted SpeedBowled ONNX file.');
      }
    }
    const result =
      job.kind === 'calibrate'
        ? calibration(cv, job)
        : job.kind === 'check'
          ? true
          : job.kind === 'train'
            ? await net.train()
            : await analyze(cv, metrics, gpuMasks, job, net);
    postMessage({ kind: 'done', result });
  } catch (e) {
    postMessage({
      kind: 'error',
      error:
        e?.message || 'Could not decode or track the clip. Try a constant-frame-rate MP4 or WebM.',
    });
  } finally {
    net?.close();
    p.free();
  }
};
