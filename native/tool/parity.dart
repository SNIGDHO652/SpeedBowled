import 'dart:io';
import 'dart:isolate';
import 'dart:convert';
import '../lib/vision.dart';
import '../lib/profiles.dart';
import '../lib/metrics.dart';

Future<void> main() async {
  final ref = jsonDecode(File('build/fixtures/ref.json').readAsStringSync());
  for (int i = 0; i < ref.length; i++) {
    final row = ref[i];
    final photo = readPhoto(File('build/fixtures/a$i.png').readAsBytesSync());
    final c = calibrate(photo, row[0], row[1], 7.25, [10, 40, 40]);
    print(c);
    if ((c.focal - row[2]).abs() > .001 ||
        c.rule.hsv.toString() != row[3].toString())
      throw StateError('calibration mismatch');
  }
  const path = 'build/fixtures/clip.avi', model = 'build/fixtures/test.onnx';
  final movie = inspect(path);
  print(movie.count);
  testModel(model);
  for (final s in [false, true]) {
    final job = (
      path: path,
      profile: const Profile('1', 'Main', 673, 7.25, 320, 180, (
        hsv: [0, 230, 195],
        tolerance: [10, 40, 40],
      )),
      start: 0.0,
      end: 1.0,
      stabilize: s,
      model: s ? model : null,
    );
    final rx = ReceivePort();
    final updates = rx.cast<double>().toList();
    final stop = File('build/fixtures/cancel');
    if (stop.existsSync()) stop.deleteSync();
    final r = await runWorker(job, rx.sendPort, stop.path);
    rx.close();
    if ((await updates).isEmpty) throw StateError('No progress received.');
    if (s) {
      final abortPort = ReceivePort();
      try {
        stop.writeAsStringSync('cancel');
        await runWorker(job, abortPort.sendPort, stop.path);
        throw StateError('Cancellation failed');
      } on FormatException catch (e) {
        if (!e.message.contains('cancelled')) rethrow;
      } finally {
        abortPort.close();
        stop.deleteSync();
      }
    }
    print([r.detected, average(r.speed), r.refined]);
    if (r.detected < 25 || s && r.refined < 25)
      throw StateError('tracking failed');
  }
}
