// Offline labels, portable ONNX output-layer training and dataset export.
import 'dart:convert';
import 'dart:io';
import 'dart:math';
import 'dart:typed_data';

import 'package:archive/archive.dart';
import 'package:dartcv4/dartcv.dart' as cv;

import 'metrics.dart';
import 'vision.dart';

typedef Item = Map<String, dynamic>;
typedef Result = ({
  Uint8List bytes,
  List<double> before,
  List<double> after,
  bool validation,
  String backend,
  int count,
});
typedef Feature = ({List<double> x, List<double> y, bool validation});
typedef Field = ({int id, int start, int end});

List<Item> readLabels(String path) {
  final f = File(path);
  if (!f.existsSync()) return [];
  return (jsonDecode(f.readAsStringSync()) as List).cast<Item>().toList();
}

List<Item> labelViews(Photo photo, Circle c) {
  if (c.r < 1 || c.r > min(photo.width, photo.height) * .45)
    throw const FormatException('Mark a visible ball at least 1 px in radius.');
  final raw = cv.imdecode(photo.bytes, cv.IMREAD_COLOR);
  try {
    final views = <Item>[];
    for (final (s, a, b) in const [
      (4.0, 0.0, 0.0),
      (4.65, .25, -.18),
      (3.65, -.18, .16),
      (4.35, .2, .18),
      (3.8, -.22, -.22),
    ]) {
      final side = max(16, (s * c.r).round()),
          l = (c.x + a * c.r - side / 2).round(),
          t = (c.y + b * c.r - side / 2).round();
      final x = max(0, l),
          y = max(0, t),
          w = min(photo.width, l + side) - x,
          h = min(photo.height, t + side) - y;
      final roi = raw.region(cv.Rect(x, y, w, h));
      try {
        final padded = cv.copyMakeBorder(
          roi,
          y - t,
          side - h - y + t,
          x - l,
          side - w - x + l,
          cv.BORDER_CONSTANT | cv.BORDER_ISOLATED,
        );
        try {
          final crop = cv.resize(padded, (64, 64));
          try {
            views.add({
              'png': base64Encode(cv.imencode('.png', crop).$2),
              'y': [(c.x - l) / side - .5, (c.y - t) / side - .5, c.r / side],
            });
          } finally {
            crop.dispose();
          }
        } finally {
          padded.dispose();
        }
      } finally {
        roi.dispose();
      }
    }
    return views;
  } finally {
    raw.dispose();
  }
}

Uint8List trainingZip(List<Item> data) {
  final a = Archive();
  final lines = StringBuffer('image,dx,dy,radius,split\r\n');
  int i = 0;
  for (final row in data) {
    for (final c in row['crops'] as List) {
      final name = 'crops/ball_${(++i).toString().padLeft(6, '0')}.png';
      final bytes = base64Decode(c['png']);
      a.addFile(ArchiveFile(name, bytes.length, bytes));
      lines.write('$name,${(c['y'] as List).join(',')},${row['split']}\r\n');
    }
  }
  final csv = utf8.encode(lines.toString());
  a.addFile(ArchiveFile('labels.csv', csv.length, csv));
  return Uint8List.fromList(ZipEncoder().encode(a)!);
}

const unsupported = FormatException(
  'Use the starter or an ONNX file from the SpeedBowled trainer for local training. This model can be used for analysis only.',
);
// Restrict writes to the final Gemm layer of the known sequential export.
// Field offsets allow preserving all nodes, metadata and unmodified weights.
List<Field> _fields(Uint8List b, int start, int end) {
  var i = start;
  int uint() {
    int value = 0;
    for (int k = 0; k < 5 && i < end; k++) {
      final v = b[i++];
      value |= (v & 127) << (7 * k);
      if (v < 128) return value;
    }
    throw unsupported;
  }

  final a = <Field>[];
  while (i < end) {
    final tag = uint(), wire = tag & 7;
    if (wire == 0) {
      uint();
      continue;
    }
    final len = switch (wire) {
      2 => uint(),
      1 => 8,
      5 => 4,
      _ => throw unsupported,
    };
    if (i + len > end || a.length > 5000) throw unsupported;
    a.add((id: tag >> 3, start: i, end: i + len));
    i += len;
  }
  return a;
}

(int, int, int) _locate(Uint8List b) {
  List<Field> sub(Field v) => _fields(b, v.start, v.end);
  String str(Field v) => utf8.decode(Uint8List.sublistView(b, v.start, v.end));
  final graph = sub(_fields(b, 0, b.length).singleWhere((f) => f.id == 7));
  final nodes = graph
      .where((f) => f.id == 1)
      .map((n) => str(sub(n).singleWhere((f) => f.id == 4)));
  if (nodes.join(',') != 'Conv,Relu,Conv,Relu,Conv,Relu,Flatten,Gemm,Relu,Gemm')
    throw unsupported;
  final map = <String, Field>{};
  for (final f in graph.where((f) => f.id == 5)) {
    final t = sub(f);
    map[str(t.singleWhere((p) => p.id == 8))] = t.singleWhere((p) => p.id == 9);
  }
  final w = map['9.weight']!, bias = map['9.bias']!;
  final count = (bias.end - bias.start) ~/ 4;
  if ((count != 3 && count != 4) ||
      bias.end - bias.start != count * 4 ||
      w.end - w.start != count * 256)
    throw unsupported;
  return (w.start, bias.start, count);
}

/// Ridge regression on the residuals keeps the convolutional backbone and
/// fourth output (candidate classifier) frozen. Validation never enters A.
Result trainCopy(String path, List<Item> labels) {
  final bytes = File(path).readAsBytesSync();
  late final (int, int, int) params;
  try {
    params = _locate(bytes);
  } catch (_) {
    throw unsupported;
  }
  final (w, bias, count) = params;
  final buf = ByteData.sublistView(bytes);
  double value(int p) => buf.getFloat32(p, Endian.little);
  void set(int p, double d) => buf.setFloat32(p, d, Endian.little);
  List<double> project(List<double> x) => List.generate(count, (j) {
    var sum = value(bias + j * 4);
    for (int i = 0; i < 64; i++) {
      sum += value(w + 4 * (64 * j + i)) * x[i];
    }
    return sum;
  });
  final net = Refiner.bytes(bytes), rows = <Feature>[];
  late final String backend;
  try {
    for (final row in labels) {
      for (final c in row['crops'] as List) {
        final rgb = cv.imdecode(base64Decode(c['png']), cv.IMREAD_COLOR);
        try {
          final x = net.predict(rgb, features: true);
          if (rows.isEmpty) {
            final pred = net.predict(rgb), compare = project(x);
            if (pred.length != count ||
                List.generate(
                  count,
                  (j) => (pred[j] - compare[j]).abs(),
                ).any((d) => d > .001))
              throw unsupported;
          }
          rows.add((
            x: x,
            y: (c['y'] as List).cast<num>().map((v) => v.toDouble()).toList(),
            validation: row['split'] == 'val',
          ));
        } finally {
          rgb.dispose();
        }
      }
    }
    backend = net.backend;
  } finally {
    net.close();
  }
  final train = rows.where((p) => !p.validation).toList(),
      valid = rows.where((p) => p.validation).toList();
  if (train.isEmpty)
    throw const FormatException('Save a training frame first.');
  const n = 65;
  final A = List.generate(n, (_) => Float64List(n + 3));
  for (int i = 0; i < n; i++) {
    A[i][i] = .08 * train.length;
  }
  for (final row in train) {
    final h = [...row.x, 1.0], pred = project(row.x);
    for (int i = 0; i < n; i++) {
      for (int j = 0; j < n; j++) {
        A[i][j] += h[i] * h[j];
      }
      for (int k = 0; k < 3; k++) {
        A[i][n + k] += h[i] * (row.y[k] - pred[k]);
      }
    }
  }
  for (int i = 0; i < n; i++) {
    final d = A[i][i];
    for (int j = i; j < n + 3; j++) {
      A[i][j] /= d;
    }
    for (int k = 0; k < n; k++) {
      if (k == i) continue;
      final c = A[k][i];
      for (int j = i; j < n + 3; j++) {
        A[k][j] -= c * A[i][j];
      }
    }
  }
  final check = valid.isEmpty ? train : valid;
  List<double> score() {
    double center = 0, radius = 0;
    for (final r in check) {
      final pred = project(r.x);
      center += sqrt(pow(pred[0] - r.y[0], 2) + pow(pred[1] - r.y[1], 2));
      radius += (pred[2] - r.y[2]).abs();
    }
    return [center * 64 / check.length, radius * 64 / check.length];
  }

  final before = score();
  for (int j = 0; j < 3; j++) {
    for (int i = 0; i < 64; i++) {
      final pos = w + 4 * (64 * j + i);
      set(pos, value(pos) + A[i][n + j]);
    }
    set(bias + 4 * j, value(bias + 4 * j) + A[64][n + j]);
  }
  final after = score();
  if ([...before, ...after].any((n) => !n.isFinite))
    throw const FormatException('The training result is invalid.');
  final trial = Refiner.bytes(bytes),
      dummy = cv.Mat.zeros(64, 64, cv.MatType.CV_8UC3);
  try {
    trial.predict(dummy);
  } finally {
    trial.close();
    dummy.dispose();
  }
  return (
    bytes: bytes,
    before: before,
    after: after,
    validation: valid.isNotEmpty,
    backend: backend,
    count: train.length,
  );
}
