import 'dart:math';

typedef Vec = ({double x, double y, double z});
typedef Circle = ({double x, double y, double r});
typedef Sample = ({double t, double value});
typedef Detection = ({double t, Circle ball, int track});

class Bounce {
  final double t, verticalBefore, verticalAfter;
  final int track;
  final double? lateralDeg;

  Bounce(this.t, this.track, Vec incoming, Vec outgoing)
    : verticalBefore = incoming.y.abs(),
      verticalAfter = outgoing.y.abs(),
      lateralDeg = horizontalChange(incoming, outgoing);

  double get restitution => verticalAfter / verticalBefore;
  double get dropPercent => 100 * (1 - restitution * restitution);
  double get _reversal => verticalBefore + verticalAfter;
}

double length(Vec v) => sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
bool needsRestitutionWarning(double e) => !e.isFinite || e < 0 || e > 1;
Vec diff(Vec a, Vec b, double dt) =>
    (x: (b.x - a.x) / dt, y: (b.y - a.y) / dt, z: (b.z - a.z) / dt);

// Signed angle relative to a straight continuation in the X/depth plane.
double? horizontalChange(Vec a, Vec b) {
  if (min(sqrt(a.x * a.x + a.z * a.z), sqrt(b.x * b.x + b.z * b.z)) <= .25)
    return null;
  return (atan2(b.x, b.z.abs()) - atan2(a.x, a.z.abs())) * 180 / pi;
}

double? swingRate(Vec a, Vec b, double dt) {
  if (dt <= 0) return null;
  final degrees = horizontalChange(a, b);
  return degrees == null ? null : degrees / dt;
}

double median(Iterable<num> input) {
  final v = input.toList()..sort();
  return (v[v.length ~/ 2] + v[(v.length - 1) ~/ 2]) / 2;
}

double? average(Iterable<Sample> series) => series.isEmpty
    ? null
    : series.fold<double>(0, (a, p) => a + p.value) / series.length;

class Report {
  final List<Sample> speed, turn;
  final List<Bounce> events;
  final int frames, detected, refined;
  final double focal;
  final List<Detection> path;
  final int width, height;
  final String backend;
  const Report(
    this.speed,
    this.turn,
    this.events,
    this.frames,
    this.detected,
    this.focal,
    this.refined,
    this.path,
    this.width,
    this.height, [
    this.backend = 'OpenCV only',
  ]);
  bool nearBounce(double t) => events.any((b) => (t - b.t).abs() <= .15);
  List<Sample> get clean => speed.where((s) => !nearBounce(s.t)).toList();

  String toCsv() {
    final speeds = {for (final p in speed) p.t: p.value},
        turns = {for (final p in turn) p.t: p.value},
        impacts = {for (final event in events) event.t: event};
    final rows = <String>[
      'time_s,center_x_px,center_y_px,radius_px,speed_kmh,signed_swing_deg_s,near_bounce,track,'
          'vertical_speed_before_mps,vertical_speed_after_mps,lateral_movement_deg,'
          'coefficient_of_restitution,bounce_drop_pct',
    ];
    for (final point in path) {
      final impact = impacts[point.t];
      rows.add(
        [
          point.t,
          point.ball.x,
          point.ball.y,
          point.ball.r,
          speeds[point.t],
          turns[point.t],
          nearBounce(point.t) ? 1 : 0,
          point.track,
          impact?.verticalBefore,
          impact?.verticalAfter,
          impact?.lateralDeg,
          impact?.restitution,
          impact?.dropPercent,
        ].map((value) => value?.toString() ?? '').join(','),
      );
    }
    return rows.join('\r\n');
  }
}

Report summarize(
  List<Detection> obs,
  int frames,
  int width,
  int height,
  double focal,
  double diameter, {
  int refined = 0,
  String backend = 'OpenCV only',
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
    if (a < 0 || b >= n) return false;
    for (int k = a + 1; k <= b; k++) {
      final dt = obs[k].t - obs[k - 1].t;
      if (obs[k].track != obs[a].track || dt <= 0 || dt > .25) return false;
    }
    return true;
  }

  Bounce? bounceAt(int i) {
    if (!continuous(i - 2, i + 2)) return null;
    final a = pos[i - 2], b = pos[i], c = pos[i + 2];
    final prev = pos[i - 1], next = pos[i + 1];
    if (a == null || b == null || c == null || prev == null || next == null)
      return null;
    // Y increases downward. Estimate each side separately so the velocity
    // reversal isn't smoothed away by a centered difference through contact.
    if (b.y < prev.y || b.y < next.y) return null;
    final incoming = diff(a, b, obs[i].t - obs[i - 2].t);
    final outgoing = diff(b, c, obs[i + 2].t - obs[i].t);
    if (incoming.y <= .25 || outgoing.y >= -.25) return null;
    return Bounce(obs[i].t, obs[i].track, incoming, outgoing);
  }

  final velocity = List<Vec?>.generate(n, (i) {
    final a = i - 3, b = i + 3;
    if (!continuous(a, b) || pos[a] == null || pos[i] == null || pos[b] == null)
      return null;
    return diff(pos[a]!, pos[b]!, obs[b].t - obs[a].t);
  });
  final speeds = <Sample>[], swing = <Sample>[], events = <Bounce>[];
  for (int i = 0; i < n; i++) {
    final t = obs[i].t;
    if (velocity[i] != null)
      speeds.add((t: t, value: length(velocity[i]!) * 3.6));
    if (continuous(i - 3, i + 3)) {
      final p = velocity[i - 3], q = velocity[i + 3];
      if (p != null && q != null) {
        final rate = swingRate(p, q, obs[i + 3].t - obs[i - 3].t);
        if (rate != null) swing.add((t: t, value: rate));
      }
    }
    final event = bounceAt(i);
    if (event == null) continue;
    if (events.isNotEmpty &&
        events.last.track == event.track &&
        t - events.last.t <= .12) {
      if (event._reversal > events.last._reversal) events.last = event;
    } else {
      events.add(event);
    }
  }
  if (speeds.isEmpty)
    throw const FormatException(
      'No continuous track with reliable radius. Move closer or select a clearer clip.',
    );
  return Report(
    speeds,
    swing,
    events,
    frames,
    n,
    focal,
    refined,
    obs,
    width,
    height,
    backend,
  );
}
