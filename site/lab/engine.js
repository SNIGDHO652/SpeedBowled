// All sample times are presentation timestamps in seconds. X points to screen right.
export const clamp = (x, low, high) => Math.max(low, Math.min(x, high));
const length = (v) => Math.hypot(v.x, v.y, v.z);
const change = (a, b, dt) => ({ x: (b.x - a.x) / dt, y: (b.y - a.y) / dt, z: (b.z - a.z) / dt });
const degrees = 180 / Math.PI;
// Use unsigned forward distance for both camera orientations. A heading
// is unreliable when the motion is almost entirely vertical.
function headingChange(a, b) {
  if (!a || !b || Math.min(Math.hypot(a.x, a.z), Math.hypot(b.x, b.z)) <= 0.25)
    return null;
  return (Math.atan2(b.x, Math.abs(b.z)) - Math.atan2(a.x, Math.abs(a.z))) * degrees;
}

export function swing(a, b, dt) {
  const angle = headingChange(a, b);
  return dt > 0 && angle !== null ? angle / dt : null;
}

export const needsRestitutionWarning = (e) =>
  !Number.isFinite(e) || e < 0 || e > 1;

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
    swing: null,
    nearBounce: false,
  }));
  const continuous = (a, b) => {
    if (a < 0 || b >= n) return false;
    for (let k = a + 1; k <= b; k++) {
      const dt = points[k].t - points[k - 1].t;
      if (points[k].track !== points[a].track || !(dt > 0 && dt <= 0.25)) return false;
    }
    return true;
  };
  const positions = points.map((p) => {
    if (p.r < 2.5) return null;
    const scale = cam.diameterCm / 200 / p.r;
    return { x: (p.x - w / 2) * scale, y: (p.y - h / 2) * scale, z: f * scale };
  });
  const velocity = positions.map((p, i) =>
    p && continuous(i - 3, i + 3) && positions[i - 3] && positions[i + 3]
      ? change(positions[i - 3], positions[i + 3], points[i + 3].t - points[i - 3].t)
      : null,
  );
  const bounces = [];
  rows.forEach((p, i) => {
    if (velocity[i]) p.speed = 3.6 * length(velocity[i]);
    if (continuous(i - 3, i + 3))
      p.swing = swing(velocity[i - 3], velocity[i + 3], points[i + 3].t - points[i - 3].t);

    // Y increases down the image. Estimate each side separately so a velocity
    // spanning the contact cannot average away the reversal.
    if (!continuous(i - 2, i + 2)) return;
    const contact = positions[i];
    if (!contact || !positions[i - 2] || !positions[i - 1] || !positions[i + 1] || !positions[i + 2])
      return;
    if (contact.y < positions[i - 1].y || contact.y < positions[i + 1].y) return;
    const before = change(positions[i - 2], contact, p.t - points[i - 2].t),
      after = change(contact, positions[i + 2], points[i + 2].t - p.t);
    if (!(before.y > 0.25 && after.y < -0.25)) return;
    const e = -after.y / before.y;
    const bounce = {
      index: i,
      t: p.t,
      track: p.track,
      verticalBefore: before.y,
      verticalAfter: -after.y,
      lateralDeg: headingChange(before, after),
      e,
      dropPct: 100 * (1 - e * e),
    };
    // Keep the strongest vertical reversal when neighboring samples flag one impact.
    const last = bounces.at(-1);
    if (last && p.track === last.track && p.t - last.t <= 0.12) {
      if (before.y - after.y > last.verticalBefore + last.verticalAfter)
        bounces[bounces.length - 1] = bounce;
    } else bounces.push(bounce);
  });
  for (const p of rows)
    p.nearBounce = bounces.some((b) => b.track === p.track && Math.abs(p.t - b.t) <= 0.15);
  return { rows, frames, w, h, f, bounces };
}
