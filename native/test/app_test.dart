import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:speedbowled/main.dart';
import 'package:speedbowled/metrics.dart';
import 'package:speedbowled/profiles.dart';

const p = Profile('id', 'Back', 1000, 7.25, 1280, 720, (
  hsv: [0, 220, 190],
  tolerance: [10, 40, 40],
));
void main() {
  test(
    'signed X swing ignores vertical changes and straight-line speed changes',
    () {
      const p = (x: 0.0, y: 1.0, z: -10.0);
      expect(swingRate(p, (x: 0.0, y: -5.0, z: -9.0), .5), 0);
      expect(
        swingRate(p, (x: 10.0, y: 100.0, z: -10.0), .5),
        closeTo(90, 1e-8),
      );
      expect(
        swingRate(p, (x: -10.0, y: 100.0, z: -10.0), .5),
        closeTo(-90, 1e-8),
      );
      expect(
        swingRate((x: 2.0, y: 0.0, z: 5.0), (x: 4.0, y: 9.0, z: 10.0), .2),
        closeTo(0, 1e-8),
      );
      expect(swingRate((x: 0.0, y: 20.0, z: 0.0), p, .1), isNull);
    },
  );
  test('profile CRUD, restart, backup and invalid data', () async {
    final temp = Directory.systemTemp.createTempSync();
    addTearDown(() => temp.deleteSync(recursive: true));
    final file = File('${temp.path}/cameras.json');
    var c = const Cameras().save(p);
    await c.write(file);
    c = await Cameras.read(file);
    expect(c.active!.focal, 1000);
    final edited = Profile.from({...p.toJson(), 'focalPx': 1456});
    c = c.save(edited);
    expect(c.list.length, 1);
    expect(c.active!.forFrame(640, 360), 728);
    expect(p.forFrame(800, 600), 625);
    expect(p.forFrame(720, 1280), 1000);
    expect(() => p.forFrame(0, 600), throwsFormatException);
    final manual = Profile.from({...p.toJson(), 'width': null, 'height': null});
    expect(manual.forFrame(1920, 1080), 1000);
    expect(
      () => Profile.from({...p.toJson(), 'width': null}),
      throwsFormatException,
    );
    final backup = c.encode();
    await c.remove(p.id).write(file);
    expect((await Cameras.read(file)).active, isNull);
    expect(const Cameras().merge(Cameras.decode(backup)).active!.focal, 1456);
    expect(
      () => Profile.from({...p.toJson(), 'focalPx': 0}),
      throwsFormatException,
    );
  });
  test(
    '3D speed depends on selected lens and ignores track discontinuities',
    () {
      List<Detection> track(bool split) => List.generate(
        30,
        (i) => (
          t: i / 30,
          ball: (x: 320.0, y: 180.0, r: 36.25 / (2 + i / 30)),
          track: split ? i : 1,
        ),
      );
      for (final f in [1000.0, 2000.0]) {
        final r = summarize(track(false), 30, 640, 360, f, 7.25);
        expect(average(r.clean), closeTo(3.6 * f / 1000, 1e-6));
        expect(r.events, isEmpty);
      }
      expect(
        () => summarize(track(true), 30, 640, 360, 1000, 7.25),
        throwsFormatException,
      );
    },
  );
  for (final size in [
    const Size(320, 680),
    const Size(360, 780),
    const Size(1280, 720),
  ]) {
    testWidgets('navigation and local editing at $size', (tester) async {
      tester.view.physicalSize = size;
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.reset);
      final dir = Directory.systemTemp.createTempSync();
      addTearDown(() => dir.deleteSync(recursive: true));
      await tester.pumpWidget(SpeedBowled(dir, const Cameras()));
      await tester.pumpAndSettle();
      expect(find.text('Delivery lab'), findsOneWidget);
      await tester.tap(find.text('Add camera'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Enter pixels'));
      await tester.pumpAndSettle();
      expect(find.text('Lens settings'), findsOneWidget);
      expect(find.text('Width'), findsNothing);
      expect(find.text('Height'), findsNothing);
      await tester.pageBack();
      await tester.pumpAndSettle();
      await tester.tap(find.text('Cameras'));
      await tester.pumpAndSettle();
      expect(find.text(warning), findsOneWidget);
      await tester.tap(find.text('Model'));
      await tester.pumpAndSettle();
      expect(find.text('Import ONNX'), findsOneWidget);
      await tester.pumpWidget(const SizedBox());
      await tester.pumpWidget(SpeedBowled(dir, const Cameras([p])));
      await tester.pumpAndSettle();
      expect(find.text('Open video'), findsOneWidget);
    });
  }
}
