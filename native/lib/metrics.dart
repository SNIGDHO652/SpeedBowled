import 'dart:math';

typedef Vec = ({double x, double y, double z});
typedef Circle = ({double x, double y, double r});
typedef Sample = ({double t, double value});
typedef Detection = ({double t, Circle ball, int track});
typedef Bounce = ({double t, double rate, double angle});
double length(Vec v) => sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
Vec diff(Vec a, Vec b, double dt) =>
    (x: (b.x - a.x) / dt, y: (b.y - a.y) / dt, z: (b.z - a.z) / dt);
double angle(Vec a, Vec b) =>
    acos(
      ((a.x * b.x + a.y * b.y + a.z * b.z) / (length(a) * length(b))).clamp(
        -1,
        1,
      ),
    ) *
    180 /
    pi;
// Signed angle relative to a straight continuation in the X/depth plane.
double? swingRate(Vec a, Vec b, double dt) {
  if (dt <= 0 ||
      min(sqrt(a.x * a.x + a.z * a.z), sqrt(b.x * b.x + b.z * b.z)) <= .25)
    return null;
  return (atan2(b.x, b.z.abs()) - atan2(a.x, a.z.abs())) * 180 / pi / dt;
}

double median(Iterable<num> input) {
  final v = input.toList()..sort();
  return (v[v.length ~/ 2] + v[(v.length - 1) ~/ 2]) / 2;
}

double? average(Iterable<Sample> series) => series.isEmpty
    ? null
    : series.fold<double>(0, (a, p) => a + p.value) / series.length;

class Report {
  final List<Sample> speed, acceleration, turn;
  final List<Bounce> events;
  final int frames, detected, refined;
  final double focal;
  final List<Detection> path;
  final int width, height;
  const Report(
    this.speed,
    this.acceleration,
    this.turn,
    this.events,
    this.frames,
    this.detected,
    this.focal,
    this.refined,
    this.path,
    this.width,
    this.height,
  );
  bool nearBounce(double t) => events.any((b) => (t - b.t).abs() <= .15);
  List<Sample> get clean => speed.where((s) => !nearBounce(s.t)).toList();
}

Report summarize(
  List<Detection> obs,
  int frames,
  int width,
  int height,
  double focal,
  double diameter, {
  int refined = 0,
}) {
  final n = obs.length;
  if (n < 7)
    throw const FormatException(
      'Fewer than 7 ball positions. Check ball color, lighting and clip timing, then retry.',
    );
  final pos = obs.map<Vec?>((p) {
    final b = p.ball;
    if (b.r < 2.5) return null;
    final scale = diameter / 200 / b.r;
    return (
      x: (b.x - width / 2) * scale,
      y: (b.y - height / 2) * scale,
      z: focal * scale,
    );
  }).toList();
  // Differentiate over successful detections. Never bridge a reacquisition or long gap.
  bool continuous(int a, int b) {
    if (a < 0 || b >= n || obs[a].track != obs[b].track) return false;
    for (int k = a + 1; k <= b; k++) {
      final dt = obs[k].t - obs[k - 1].t;
      if (dt <= 0 || dt > .25) return false;
    }
    return true;
  }

  List<Vec?> derivative(List<Vec?> v, int span) => List.generate(n, (i) {
    final a = i - span, b = i + span;
    if (!continuous(a, b) || v[a] == null || v[i] == null || v[b] == null)
      return null;
    return diff(v[a]!, v[b]!, obs[b].t - obs[a].t);
  });
  final velocity = derivative(pos, 3),
      accel = derivative(velocity, 3),
      fast = derivative(pos, 1);
  final speeds = <Sample>[],
      accelerations = <Sample>[],
      swing = <Sample>[],
      changes = <Bounce>[];
  for (int i = 0; i < n; i++) {
    final t = obs[i].t;
    if (velocity[i] != null)
      speeds.add((t: t, value: length(velocity[i]!) * 3.6));
    if (accel[i] != null) accelerations.add((t: t, value: length(accel[i]!)));
    if (continuous(i - 3, i + 3)) {
      final p = velocity[i - 3], q = velocity[i + 3];
      if (p != null && q != null) {
        final rate = swingRate(p, q, obs[i + 3].t - obs[i - 3].t);
        if (rate != null) swing.add((t: t, value: rate));
      }
    }
    if (i < 1 ||
        fast[i] == null ||
        fast[i - 1] == null ||
        !continuous(i - 1, i))
      continue;
    final p = fast[i - 1]!, q = fast[i]!;
    if (min(length(p), length(q)) > .25)
      changes.add((
        t: t,
        rate: length(diff(p, q, t - obs[i - 1].t)),
        angle: angle(p, q),
      ));
  }
  if (speeds.isEmpty)
    throw const FormatException(
      'No continuous track with reliable radius. Move closer or select a clearer clip.',
    );
  final events = <Bounce>[];
  if (changes.length >= 2) {
    final middle = median(changes.map((c) => c.rate));
    final mad = median(changes.map((c) => (c.rate - middle).abs()));
    final limit = max(30.0, middle + 5 * 1.4826 * mad);
    for (final c in changes) {
      if (c.rate < limit || (c.angle < 8 && c.rate < 1.5 * limit)) continue;
      if (events.isNotEmpty && c.t - events.last.t <= .12) {
        if (c.rate > events.last.rate) events.last = c;
      } else {
        events.add(c);
      }
    }
  }
  return Report(
    speeds,
    accelerations,
    swing,
    events,
    frames,
    n,
    focal,
    refined,
    obs,
    width,
    height,
  );
}
