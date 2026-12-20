// All sample times are presentation timestamps in seconds. X points to screen right.
export const clamp = (x, low, high) => Math.max(low, Math.min(x, high));
const length = (v) => Math.hypot(v.x, v.y, v.z);
const change = (a, b, dt) => ({ x: (b.x - a.x) / dt, y: (b.y - a.y) / dt, z: (b.z - a.z) / dt });
const degrees = 180 / Math.PI;
export function median(values) {
  const sorted = [...values].sort((a, b) => a - b),
    n = sorted.length;
  return (sorted[(n - 1) >> 1] + sorted[n >> 1]) / 2;
}

// Compare the observed horizontal heading with a straight continuation of the
// incoming velocity. Use unsigned forward distance for both camera orientations.
export function swing(a, b, dt) {
  if (!(dt > 0) || !a || !b || Math.min(Math.hypot(a.x, a.z), Math.hypot(b.x, b.z)) <= 0.25)
    return null;
  return ((Math.atan2(b.x, Math.abs(b.z)) - Math.atan2(a.x, Math.abs(a.z))) * degrees) / dt;
}

export function profile(p) {
  const validList = (a, limits, ints) =>
    Array.isArray(a) &&
    a.length === 3 &&
    a.every(
      (v, i) => Number.isFinite(v) && (!ints || Number.isInteger(v)) && v >= 0 && v <= limits[i],
    );
  if (
    !p ||
    typeof p.id !== 'string' ||
    !p.id ||
    p.id.length > 80 ||
    typeof p.name !== 'string' ||
    !p.name.trim() ||
    p.name.length > 60 ||
    !Number.isFinite(p.focalPx) ||
    p.focalPx < 10 ||
    p.focalPx > 50000 ||
    !Number.isFinite(p.diameterCm) ||
    p.diameterCm < 1 ||
    p.diameterCm > 50 ||
    (!(p.width === null && p.height === null) &&
      ![p.width, p.height].every((n) => Number.isInteger(n) && n > 0 && n <= 32000)) ||
    !validList(p.hsv, [179, 255, 255], true) ||
    !validList(p.tolerance, [100, 100, 100], false)
  )
    throw Error('Check the camera name, focal length, diameter and HSV settings.');
  const { id, name, focalPx, diameterCm, width, height, hsv, tolerance } = p;
  return { id, name: name.trim(), focalPx, diameterCm, width, height, hsv, tolerance };
}
export function parseCameras(text) {
  const obj = JSON.parse(text);
  if (obj?.speedbowled !== 1 || !Array.isArray(obj.cameras) || obj.cameras.length > 1000)
    throw Error('Choose a SpeedBowled camera backup.');
  const cameras = obj.cameras.map(profile);
  if (new Set(cameras.map((p) => p.id)).size !== cameras.length)
    throw Error('Duplicate camera IDs.');
  return {
    speedbowled: 1,
    cameras,
    selected: cameras.find((p) => p.id === obj.selected)?.id ?? cameras[0]?.id ?? null,
  };
}
export function focalAt(p, w, h) {
  if (![w, h].every((n) => Number.isInteger(n) && n > 0))
    throw Error('The video has invalid frame dimensions.');
  // Rotation swaps the axes. Assume the same field of view along the long edge.
  if (p.width === null) return p.focalPx;
  return (p.focalPx * Math.max(w, h)) / Math.max(p.width, p.height);
}
export function summarize(samples) {
  const values = samples.filter(Number.isFinite);
  if (!values.length) return null;
  return {
    min: Math.min(...values),
    max: Math.max(...values),
    avg: values.reduce((a, b) => a + b, 0) / values.length,
    n: values.length,
  };
}
export function report(points, frames, w, h, cam) {
  const f = focalAt(cam, w, h),
    n = points.length;
  if (n < 7)
    throw Error(
      'Fewer than seven ball detections. Trim to the delivery, then sample the ball color in the video or adjust the HSV tolerances.',
    );
  const rows = points.map((p) => ({
    ...p,
    speed: null,
    accel: null,
    swing: null,
    nearBounce: false,
  }));
  const continuous = (a, b) => {
    if (a < 0 || b >= n || points[a].track !== points[b].track) return false;
    for (let k = a + 1; k <= b; k++) {
      const dt = points[k].t - points[k - 1].t;
      if (!(dt > 0 && dt <= 0.25)) return false;
    }
    return true;
  };
  const positions = points.map((p) => {
    if (p.r < 2.5) return null;
    const scale = cam.diameterCm / 200 / p.r;
    return { x: (p.x - w / 2) * scale, y: (p.y - h / 2) * scale, z: f * scale };
  });
  function derivative(v, d) {
    return v.map((x, i) =>
      x && continuous(i - d, i + d) && v[i - d] && v[i + d]
        ? change(v[i - d], v[i + d], points[i + d].t - points[i - d].t)
        : null,
    );
  }
  const v = derivative(positions, 3),
    acceleration = derivative(v, 3),
    fast = derivative(positions, 1);
  const changes = [],
    bounces = [];
  // Depth estimates magnify radius noise. A short, sharp reversal from down
  // to up in camera-space Y can survive when that noise obscures a 3D outlier.
  function verticalImpact(i) {
    if (!continuous(i - 2, i + 2)) return null;
    const [a, b, c] = [i - 2, i, i + 2].map((j) => positions[j]);
    if (!a || !b || !c) return null;
    const before = points[i].t - points[i - 2].t,
      after = points[i + 2].t - points[i].t;
    const incoming = (b.y - a.y) / before,
      outgoing = (c.y - b.y) / after;
    // A sudden depth jump alone (often a one-pixel change in radius) is
    // insufficient evidence of ground contact. Require a vertical reversal.
    if (incoming <= 0.25 || outgoing >= -0.25) return null;
    const sharp =
      incoming > 0.5 &&
      outgoing < -0.5 &&
      (2 * (incoming - outgoing)) / (before + after) > 30 &&
      points[i].y >= points[i - 1].y &&
      points[i].y >= points[i + 1].y;
    return { sharp };
  }
  rows.forEach((p, i) => {
    if (v[i]) p.speed = 3.6 * length(v[i]);
    if (acceleration[i]) p.accel = length(acceleration[i]);
    if (continuous(i - 3, i + 3))
      p.swing = swing(v[i - 3], v[i + 3], points[i + 3].t - points[i - 3].t);
    const a = fast[i - 1],
      b = fast[i];
    if (!a || !b || !continuous(i - 1, i) || Math.min(length(a), length(b)) <= 0.25) return;
    const angle =
      degrees *
      Math.acos(clamp((a.x * b.x + a.y * b.y + a.z * b.z) / (length(a) * length(b)), -1, 1));
    changes.push({
      t: p.t,
      impact: verticalImpact(i),
      rate: length(change(a, b, p.t - points[i - 1].t)),
      angle,
    });
  });
  if (changes.length > 1) {
    const mid = median(changes.map((c) => c.rate));
    const limit = Math.max(
      30,
      mid + 5 * 1.4826 * median(changes.map((c) => Math.abs(c.rate - mid))),
    );
    for (const c of changes) {
      if (!c.impact) continue;
      const outlier = c.rate >= limit && (c.angle >= 8 || c.rate >= 1.5 * limit);
      if (!c.impact.sharp && !outlier) continue;
      const last = bounces.at(-1);
      if (last && c.t - last.t <= 0.12) {
        if (c.rate > last.rate) bounces[bounces.length - 1] = c;
      } else bounces.push(c);
    }
    for (const p of rows) p.nearBounce = bounces.some((b) => Math.abs(p.t - b.t) <= 0.15);
  }
  return { rows, frames, w, h, f, bounces };
}
