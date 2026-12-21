import 'dart:convert';
import 'dart:io';
import 'dart:isolate';

import '../lib/learning.dart';
import '../lib/profiles.dart';
import '../lib/vision.dart';

import 'package:archive/archive.dart';

Future<void> main() async {
  const path = 'assets/example.webm', starter = 'assets/starter.onnx';
  final movie = inspect(path);
  final frame = frameAt(path, 0);
  if (movie.count != 72 || frame.width != 960)
    throw StateError('Incorrect sample');
  final data = <Item>[
    {
      'crops': await Isolate.run(
        () => labelViews(frame, (x: 172.0, y: 119.0, r: 7.2)),
      ),
      'split': 'train',
    },
    {
      'crops': labelViews(frameAt(path, 51 / movie.fps), (
        x: 345.2,
        y: 364.55,
        r: 16.23,
      )),
      'split': 'val',
    },
  ];
  final result = await Isolate.run(() => trainCopy(starter, data));
  if (result.count != 5 ||
      !result.validation ||
      result.before[0] == result.after[0])
    throw StateError('Training failed');
  print('Training with ${result.backend} · ${result.before} → ${result.after}');
  final out = Directory.systemTemp.createTempSync('sb-test');
  try {
    final copy = File('${out.path}/trained.onnx')
      ..writeAsBytesSync(result.bytes);
    for (final m in <String?>[null, starter, copy.path]) {
      final r = analyze((
        path: path,
        profile: const Profile('demo', 'demo', 1450, 7.25, 960, 540, (
          hsv: [2, 211, 222],
          tolerance: [8, 46, 47],
        )),
        start: 0.0,
        end: 1.2,
        stabilize: false,
        model: m,
      ));
      print('${r.backend}: ${r.detected} tracked, ${r.refined} refined');
      if (r.detected < 65 ||
          m == null && r.refined != 0 ||
          m != null && r.refined == 0)
        throw StateError('Missing native tracking results');
    }
    final file = File('${out.path}/labels.json')
      ..writeAsStringSync(jsonEncode(data));
    final restored = readLabels(file.path);
    if (restored.length != 2 || restored.last['split'] != 'val')
      throw StateError('Lost validation labels');
    final zip = ZipDecoder().decodeBytes(trainingZip(restored), verify: true);
    if (zip.length != 11 || zip.findFile('labels.csv') == null)
      throw StateError('Invalid dataset');
  } finally {
    out.deleteSync(recursive: true);
  }
}
