// Native OpenCV port of app.py. All frames and tensors remain in this process.
import 'dart:io';
import 'dart:isolate';
import 'dart:math';
import 'dart:typed_data';

import 'package:dartcv4/dartcv.dart' as cv;

import 'profiles.dart';
import 'metrics.dart';

typedef Photo = ({Uint8List bytes, int width, int height});
typedef Measured = ({
  Circle circle,
  double focal,
  ColorRule rule,
  double circularity,
});
typedef Movie = ({Photo preview, double fps, int count});

// Own the large native buffers explicitly, including exceptional exits.
class _Scope {
  final _items = <void Function()>[];
  T keep<T>(T item) {
    _items.add((item as dynamic).dispose);
    return item;
  }

  void free() {
    for (final release in _items.reversed) {
      release();
    }
  }
}

Photo photoOf(cv.Mat bgr) {
  if (bgr.isEmpty) throw const FormatException('Cannot decode the image.');
  return (
    bytes: cv.imencode('.png', bgr).$2,
    width: bgr.cols,
    height: bgr.rows,
  );
}

Photo readPhoto(Uint8List bytes) {
  final m = cv.imdecode(bytes, cv.IMREAD_COLOR);
  try {
    return photoOf(m);
  } finally {
    m.dispose();
  }
}

List<int> sampleColor(Photo photo, int x, int y) {
  final bgr = cv.imdecode(photo.bytes, cv.IMREAD_COLOR);
  try {
    if (x < 0 || y < 0 || x >= bgr.cols || y >= bgr.rows)
      throw const FormatException('Tap inside the video frame.');
    final hsv = cv.cvtColor(bgr, cv.COLOR_BGR2HSV);
    try {
      return sample(hsv, x, y);
    } finally {
      hsv.dispose();
    }
  } finally {
    bgr.dispose();
  }
}

int _even(double x) {
  final n = x.floor();
  return x - n == .5 && n.isEven ? n : x.round();
}

List<int> sample(cv.Mat hsv, int x, int y) {
  final data = hsv.data, s = <int>[], v = <int>[];
  double a = 0, b = 0;
  for (int j = max(0, y - 4); j <= min(hsv.rows - 1, y + 4); j++) {
    for (int i = max(0, x - 4); i <= min(hsv.cols - 1, x + 4); i++) {
      final offset = (j * hsv.cols + i) * 3, angle = data[offset] * pi / 90;
      a += sin(angle);
      b += cos(angle);
      s.add(data[offset + 1]);
      v.add(data[offset + 2]);
    }
  }
  return [
    _even(atan2(a, b) * 90 / pi + 180) % 180,
    _even(median(s)),
    _even(median(v)),
  ];
}

cv.Mat maskOf(cv.Mat hsv, ColorRule rule, _Scope pool) {
  final [h, s, v] = rule.hsv;
  final [th, ts, tv] = rule.tolerance;
  final dh = _even(179 * th / 100),
      ds = _even(255 * ts / 100),
      dv = _even(255 * tv / 100);
  cv.Mat range(int lo, int hi) => pool.keep(
    cv.inRangebyScalar(
      hsv,
      cv.Scalar(
        lo.toDouble(),
        max(0, s - ds).toDouble(),
        max(0, v - dv).toDouble(),
      ),
      cv.Scalar(
        hi.toDouble(),
        min(255, s + ds).toDouble(),
        min(255, v + dv).toDouble(),
      ),
    ),
  );
  var m = range(max(0, h - dh), min(179, h + dh));
  if (dh >= 90) {
    m = range(0, 179);
  } else if (h < dh) {
    cv.bitwiseOR(m, range(180 + h - dh, 179), dst: m);
  } else if (h + dh >= 180) {
    cv.bitwiseOR(m, range(0, h + dh - 180), dst: m);
  }
  for (final (op, n) in [(cv.MORPH_OPEN, 3), (cv.MORPH_CLOSE, 5)]) {
    final k = pool.keep(cv.getStructuringElement(cv.MORPH_ELLIPSE, (n, n)));
    // OpenCV Python uses morphologyDefaultBorderValue() for the constant border.
    cv.morphologyEx(
      m,
      op,
      k,
      dst: m,
      borderType: cv.BORDER_CONSTANT,
      borderValue: pool.keep(cv.Scalar.all(double.maxFinite)),
    );
  }
  return m;
}

Measured calibrate(
  Photo photo,
  int x,
  int y,
  double diameter,
  List<double> tolerance,
) {
  final p = _Scope();
  try {
    final bgr = p.keep(cv.imdecode(photo.bytes, cv.IMREAD_COLOR));
    if (x < 0 ||
        y < 0 ||
        x >= bgr.cols ||
        y >= bgr.rows ||
        !(diameter >= 1 && diameter <= 50))
      throw const FormatException(
        'Check the selected pixel and ball diameter.',
      );
    final hsv = p.keep(cv.cvtColor(bgr, cv.COLOR_BGR2HSV));
    final rule = (hsv: sample(hsv, x, y), tolerance: tolerance);
    final mask = maskOf(hsv, rule, p),
        labels = p.keep(cv.Mat.empty()),
        stats = p.keep(cv.Mat.empty()),
        centers = p.keep(cv.Mat.empty());
    final count = cv.connectedComponentsWithStats(
      mask,
      labels,
      stats,
      centers,
      8,
      cv.MatType.CV_32S,
      cv.CCL_DEFAULT,
    );
    var label = labels.atNum(y, x).toInt();
    if (label == 0) {
      double best = double.infinity;
      for (int i = 1; i < count; i++) {
        if (stats.atNum(i, cv.CC_STAT_AREA) < 6) continue;
        final d =
            pow(centers.atNum(i, 0) - x, 2) + pow(centers.atNum(i, 1) - y, 2);
        if (d < best) {
          label = i;
          best = d.toDouble();
        }
      }
    }
    if (label == 0)
      throw const FormatException('No ball found. Tap nearer the center.');
    final bytes = mask.data, ids = labels.data.buffer.asInt32List();
    for (int i = 0; i < bytes.length; i++) {
      bytes[i] = ids[i] == label ? 255 : 0;
    }
    final (contours, hierarchy) = cv.findContours(
      mask,
      cv.RETR_EXTERNAL,
      cv.CHAIN_APPROX_NONE,
    );
    p.keep(contours);
    p.keep(hierarchy);
    if (contours.isEmpty)
      throw const FormatException('No contour found. Choose a clearer image.');
    final contour = contours.reduce(
      (a, b) => cv.contourArea(a) >= cv.contourArea(b) ? a : b,
    );
    final area = cv.contourArea(contour),
        perimeter = cv.arcLength(contour, true);
    final (center, enclosing) = cv.minEnclosingCircle(contour);
    p.keep(center);
    // Original one-metre reference, contour area, and sub-pixel correction.
    final r = .65 * enclosing + .35 * sqrt(max(area, 1) / pi) + .35;
    if (r <= 1)
      throw const FormatException('Ball is too small for calibration.');
    return (
      circle: (x: center.x, y: center.y, r: r),
      focal: 2 * r * 1.0 / (diameter / 100),
      rule: rule,
      circularity: 4 * pi * area / max(1e-12, perimeter * perimeter),
    );
  } finally {
    p.free();
  }
}

Movie inspect(String path) {
  final cap = cv.VideoCapture.fromFile(path);
  try {
    final fps = cap.get(cv.CAP_PROP_FPS),
        total = cap.get(cv.CAP_PROP_FRAME_COUNT);
    if (!cap.isOpened ||
        !(fps > 0 && fps <= 1000) ||
        !total.isFinite ||
        total < 1)
      throw const FormatException(
        'Cannot read frame count or FPS. Try a constant-frame-rate H.264 MP4.',
      );
    final (ok, frame) = cap.read();
    try {
      if (!ok)
        throw const FormatException('Cannot decode this clip. Try H.264 MP4.');
      return (preview: photoOf(frame), fps: fps, count: total.round());
    } finally {
      frame.dispose();
    }
  } finally {
    cap.dispose();
  }
}

Photo frameAt(String path, double seconds) {
  final cap = cv.VideoCapture.fromFile(path);
  try {
    final fps = cap.get(cv.CAP_PROP_FPS),
        total = cap.get(cv.CAP_PROP_FRAME_COUNT);
    if (!cap.isOpened ||
        !(fps > 0 && fps <= 1000) ||
        !total.isFinite ||
        total < 1 ||
        !seconds.isFinite ||
        seconds < 0)
      throw const FormatException('Cannot seek to this video frame.');
    final index = min((seconds * fps).round(), total.round() - 1);
    if (index > 0) cap.set(cv.CAP_PROP_POS_FRAMES, index.toDouble());
    int pos = cap.get(cv.CAP_PROP_POS_FRAMES).round();
    if (pos > index || pos < 0)
      throw const FormatException('Cannot seek to this frame.');
    while (pos < index) {
      final (success, skip) = cap.read();
      skip.dispose();
      if (!success) throw const FormatException('Cannot reach this frame.');
      pos++;
    }
    final (ok, frame) = cap.read();
    try {
      if (!ok) throw const FormatException('Cannot decode this video frame.');
      return photoOf(frame);
    } finally {
      frame.dispose();
    }
  } finally {
    cap.dispose();
  }
}

// The fourth output of the bundled network is a candidate logit. Legacy
// regressors with three outputs can refine a CV winner without reranking.
typedef Assisted = ({Circle circle, double bonus});

class Refiner {
  late cv.Net net;
  final Uint8List bytes;
  String backend = 'CPU';
  bool disabled = false;
  int outputs = 0;
  Refiner(String path) : this.bytes(File(path).readAsBytesSync());
  Refiner.bytes(this.bytes) {
    net = cv.Net.fromOnnxBytes(bytes);
    try {
      // Avoid querying all backends. SDK builds with a missing Vulkan
      // loader can abort inside OpenCV during global backend registration.
      if (cv.haveOpenCL()) {
        cv.setUseOpenCL(true);
        if (cv.useOpenCL()) {
          net.setPreferableBackend(cv.DNN_BACKEND_OPENCV);
          net.setPreferableTarget(cv.DNN_TARGET_OPENCL);
          backend = 'OpenCL';
        }
      }
    } catch (_) {
      _cpu();
    }
  }
  void _cpu() {
    net.dispose();
    net = cv.Net.fromOnnxBytes(bytes);
    net.setPreferableBackend(cv.DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv.DNN_TARGET_CPU);
    backend = 'CPU';
  }

  void close() => net.dispose();
  List<double> predict(cv.Mat roi, {bool features = false}) {
    final blob = cv.blobFromImage(
      roi,
      size: (64, 64),
      swapRB: true,
      scalefactor: 1 / 255,
    );
    List<double> run() {
      net.setInput(blob);
      final out = net.forward(outputName: features ? 'onnx_node!/8/Relu' : '');
      try {
        final n = out.total;
        if ((features ? n != 64 : (n != 3 && n != 4)) ||
            out.channels != 1 ||
            out.data.length != 4 * n)
          throw const FormatException('Unexpected output shape.');
        final raw = out.data,
            values = List<double>.of(
              raw.buffer.asFloat32List(raw.offsetInBytes, n),
            );
        if (!values.every((a) => a.isFinite))
          throw const FormatException('Non-finite prediction.');
        if (!features) outputs = n;
        return values;
      } finally {
        out.dispose();
      }
    }

    try {
      try {
        return run();
      } catch (_) {
        if (backend == 'CPU') rethrow;
        _cpu();
        return run();
      }
    } finally {
      blob.dispose();
    }
  }

  Assisted? refine(cv.Mat bgr, Circle c) {
    if (disabled) return null;
    final side = max(16, (4 * c.r).round()),
        l = (c.x - side / 2).round(),
        t = (c.y - side / 2).round();
    if (l < 0 || t < 0 || l + side > bgr.cols || t + side > bgr.rows)
      return null;
    final roi = bgr.region(cv.Rect(l, t, side, side));
    try {
      final v = predict(roi), dx = v[0], dy = v[1], r = v[2];
      if (dx.abs() > .25 ||
          dy.abs() > .25 ||
          r < .025 ||
          r > .49 ||
          r * side < c.r * .4 ||
          r * side > c.r * 1.6)
        return null;
      final confidence = v.length == 4 ? 1.0 / (1 + exp(-v[3])) : 1.0;
      if (confidence < .65) return null;
      final mix = .45 * confidence;
      return (
        bonus: v.length == 4 ? 1.25 * confidence : 0.0,
        circle: (
          x: c.x + mix * (l + (.5 + dx) * side - c.x),
          y: c.y + mix * (t + (.5 + dy) * side - c.y),
          r: c.r + mix * (r * side - c.r),
        ),
      );
    } catch (_) {
      disabled = true;
      return null;
    } finally {
      roi.dispose();
    }
  }
}

void testModel(String path) {
  final model = Refiner(path), input = cv.Mat.zeros(64, 64, cv.MatType.CV_8UC3);
  try {
    model.predict(input);
  } finally {
    model.close();
    input.dispose();
  }
}

class _Tracker {
  final ColorRule rule;
  final bool stabilize;
  final sift = cv.SIFT.create(nfeatures: 900, contrastThreshold: .02),
      matcher = cv.BFMatcher.create();
  cv.Mat? gray, desc;
  cv.VecKeyPoint? points;
  Circle? last;
  int missed = 0, track = 0;
  double vx = 0, vy = 0;
  _Tracker(this.rule, this.stabilize);
  void close() {
    gray?.dispose();
    desc?.dispose();
    points?.dispose();
    sift.dispose();
    matcher.dispose();
  }

  // Adjacent-frame matches provide both motion compensation and local support.
  cv.Mat _align(
    _Scope p,
    List<(double, double)> supported,
    cv.VecKeyPoint now,
    cv.Mat features,
  ) {
    final prev = gray!;
    if (desc == null || desc!.rows < 2 || features.rows < 2) return prev;
    final matches = p.keep(matcher.knnMatch(desc!, features, 2));
    final a = <cv.Point2f>[], b = <cv.Point2f>[];
    for (final pair in matches) {
      if (pair.length < 2) continue;
      final m = pair[0];
      if (m.distance >= .75 * pair[1].distance) continue;
      final u = points![m.queryIdx], v = now[m.trainIdx];
      a.add(cv.Point2f(u.x, u.y));
      b.add(cv.Point2f(v.x, v.y));
      if (last case final c?) {
        if (pow(u.x - c.x, 2) + pow(u.y - c.y, 2) <= pow(max(6, 2 * c.r), 2))
          supported.add((v.x, v.y));
      }
    }
    if (a.length < 6) return prev;
    final (matrix, inliers) = cv.estimateAffinePartial2D(
      p.keep(cv.VecPoint2f.fromList(a)),
      p.keep(cv.VecPoint2f.fromList(b)),
    );
    p.keep(matrix);
    p.keep(inliers);
    if (matrix.isEmpty) return prev;
    return p.keep(
      cv.warpAffine(prev, matrix, (
        prev.cols,
        prev.rows,
      ), borderMode: cv.BORDER_REPLICATE),
    );
  }

  bool assisted = false;
  Circle? next(cv.Mat frame, Refiner? net) {
    assisted = false;
    final ranked = <({Circle c, double score})>[];
    final p = _Scope(), current = cv.cvtColor(frame, cv.COLOR_BGR2GRAY);
    cv.VecKeyPoint? kp;
    cv.Mat? features;
    try {
      final support = <(double, double)>[];
      if (stabilize) {
        (kp, features) = sift.detectAndCompute(current, p.keep(cv.Mat.empty()));
      }
      cv.Mat? motion;
      if (gray != null) {
        final previous = stabilize ? _align(p, support, kp!, features!) : gray!;
        final d = p.keep(cv.absDiff(current, previous));
        cv.gaussianBlur(d, (3, 3), 0, dst: d);
        final threshold = p.keep(cv.threshold(d, 9, 255, cv.THRESH_BINARY).$2);
        motion = p.keep(
          cv.dilate(
            threshold,
            p.keep(cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))),
          ),
        );
      }
      final mask = maskOf(
        p.keep(cv.cvtColor(frame, cv.COLOR_BGR2HSV)),
        rule,
        p,
      );
      final (contours, hierarchy) = cv.findContours(
        mask,
        cv.RETR_EXTERNAL,
        cv.CHAIN_APPROX_SIMPLE,
      );
      p.keep(contours);
      p.keep(hierarchy);
      Circle? best;
      var highest = double.negativeInfinity;
      final prior = last;
      for (int i = 0; i < contours.length; i++) {
        final contour = contours[i], area = cv.contourArea(contour);
        if (area < 2) continue;
        final perimeter = cv.arcLength(contour, true),
            box = p.keep(cv.boundingRect(contour));
        final ratio = min(box.width, box.height) / max(box.width, box.height);
        if (ratio < .42 || perimeter <= 0) continue;
        final (center, r) = cv.minEnclosingCircle(contour);
        p.keep(center);
        final x = center.x,
            y = center.y,
            circ = 4 * pi * area / (perimeter * perimeter);
        if (r < .8 || r > 260 || (r >= 4 && circ < .45)) continue;
        double moving = 1;
        if (motion != null) {
          final filled = cv.Mat.zeros(
            box.height,
            box.width,
            cv.MatType.CV_8UC1,
          );
          final roi = motion.region(box);
          try {
            cv.drawContours(
              filled,
              contours,
              i,
              cv.Scalar.all(255),
              thickness: -1,
              offset: cv.Point(-box.x, -box.y),
            );
            final pixels = cv.countNonZero(filled);
            cv.bitwiseAND(roi, filled, dst: filled);
            moving = cv.countNonZero(filled) / max(1, pixels);
          } finally {
            roi.dispose();
            filled.dispose();
          }
          if (moving < .01) continue;
        }
        double score = ratio + moving + circ + min(1, area / 300);
        if (prior != null) {
          final dx = x - prior.x - vx * (missed + 1),
              dy = y - prior.y - vy * (missed + 1);
          final distance = sqrt(dx * dx + dy * dy),
              limit = max(30.0, max(10 * r, 4 * sqrt(vx * vx + vy * vy))),
              scale = r / prior.r;
          if (distance > limit || scale < .35 || scale > 2.8) continue;
          final count = support
              .where(
                (q) =>
                    pow(q.$1 - x, 2) + pow(q.$2 - y, 2) <=
                    pow(max(6, 2 * r), 2),
              )
              .length;
          score =
              4 * (1 - distance / limit) +
              2 * max(0, 1 - log(scale).abs() / log(2.8)) +
              1.5 * min(1, count / 5) +
              ratio +
              moving;
        }
        ranked.add((c: (x: x, y: y, r: r), score: score));
        ranked.sort((a, b) => b.score.compareTo(a.score));
        if (ranked.length > 3) ranked.removeLast();
      }
      for (final candidate in ranked) {
        if (best != null &&
            (net == null ||
                net.outputs == 3 ||
                candidate.score + 1.25 <= highest))
          break;
        final ml = net?.refine(frame, candidate.c);
        final score = candidate.score + (ml?.bonus ?? 0);
        if (score > highest) {
          highest = score;
          best = ml?.circle ?? candidate.c;
          assisted = ml != null;
        }
      }
      if (best == null) {
        if (++missed > 8) {
          last = null;
          missed = 0;
          vx = vy = 0;
          track++;
        }
      } else {
        if (prior != null) {
          vx = .35 * vx + .65 * (best.x - prior.x) / (missed + 1);
          vy = .35 * vy + .65 * (best.y - prior.y) / (missed + 1);
        }
        last = best;
        missed = 0;
      }
      return best;
    } finally {
      p.free();
      gray?.dispose();
      desc?.dispose();
      points?.dispose();
      gray = current;
      desc = features;
      points = kp;
    }
  }
}

typedef Job = ({
  String path,
  Profile profile,
  double start,
  double end,
  bool stabilize,
  String? model,
});
Report analyze(
  Job j, {
  void Function(double)? progress,
  bool Function()? cancelled,
}) {
  final cap = cv.VideoCapture.fromFile(j.path),
      tracker = _Tracker(j.profile.rule, j.stabilize);
  Refiner? net;
  try {
    if (!cap.isOpened)
      throw const FormatException('Cannot open the selected video.');
    if (j.model != null) {
      try {
        net = Refiner(j.model!);
      } catch (_) {
        net = null;
      }
    }
    final fps = cap.get(cv.CAP_PROP_FPS),
        count = cap.get(cv.CAP_PROP_FRAME_COUNT).round();
    final start = (j.start * fps).floor(),
        end = min(count, (j.end * fps).ceil());
    if (start < 0 || end - start < 7)
      throw const FormatException('Select at least 7 frames.');
    // Decode forward when the backend cannot seek accurately.
    int index = 0;
    if (start > 0) {
      cap.set(cv.CAP_PROP_POS_FRAMES, start.toDouble());
      index = cap.get(cv.CAP_PROP_POS_FRAMES).round();
      if (index > start || index < 0)
        throw const FormatException('Video seek failed. Try starting at zero.');
    }
    final obs = <Detection>[];
    int frames = 0, refined = 0, w = 0, h = 0;
    double f = 0;
    for (; index < end; index++) {
      if (cancelled?.call() == true)
        throw const FormatException('Analysis cancelled.');
      final (ok, m) = cap.read();
      try {
        if (!ok) break;
        if (index < start) continue;
        if (frames == 0) {
          w = m.cols;
          h = m.rows;
          f = j.profile.forFrame(w, h);
        }
        frames++;
        final c = tracker.next(m, net);
        if (c != null) {
          if (tracker.assisted) refined++;
          obs.add((t: index / fps, ball: c, track: tracker.track));
        }
        if (frames % 4 == 0) progress?.call(frames / (end - start));
      } finally {
        m.dispose();
      }
    }
    return summarize(
      obs,
      frames,
      w,
      h,
      f,
      j.profile.diameter,
      refined: refined,
      backend: j.model == null
          ? 'OpenCV only'
          : (net == null || net.disabled)
          ? 'Model unavailable · OpenCV only'
          : 'OpenCV + CNN · ${net.backend} target',
    );
  } finally {
    cap.dispose();
    tracker.close();
    net?.close();
  }
}

Future<Report> runWorker(Job job, SendPort tx, String signal) => Isolate.run(
  () => analyze(job, progress: tx.send, cancelled: File(signal).existsSync),
);
